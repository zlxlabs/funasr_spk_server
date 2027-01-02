"""ort_cuda 说话人分离加速单测 (Card C1).

覆盖三条行为契约:
1. CUDA provider 默认附带 cudnn_conv_algo_search=HEURISTIC (避免 cuDNN 1D Conv
   Fallback / 逐长度 EXHAUSTIVE 搜索拖慢 2–5×), 保留调用方显式 options, 缓存 key 可哈希。
2. CUDA TitaNet 仅允许精确同长度 (tol=0) 批量推理 (严禁零填充混批, 真机零填充 8 帧即掉
   cos=0.899), 输出顺序、数值与 NaN 过滤语义与单段提取完全一致, 且单批 <= 32。
3. ort_cuda 路径的 cluster_merge 复用 ORT CUDA TitaNet 提取器而非回落 CPU sherpa。
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import src.core.qwen3.diarize_ort as diarize_ort


def _make_batch_cuda_titanet_session():
    """Fake CUDA TitaNet session recording batch shapes and sampling post-z-score mel points."""
    sess = MagicMock()
    sess.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    in_audio = MagicMock()
    in_audio.name = "audio_signal"
    in_len = MagicMock()
    in_len.name = "length"
    sess.get_inputs.return_value = [in_audio, in_len]
    out_embs = MagicMock()
    out_embs.name = "embs"
    sess.get_outputs.return_value = [out_embs]

    seen_calls: list[tuple[tuple[int, ...], list[int]]] = []

    def fake_run(output_names, feed):
        assert output_names == ["embs"]
        arr = feed["audio_signal"]
        lens = feed["length"]
        seen_calls.append((tuple(arr.shape), lens.tolist()))
        bsz = arr.shape[0]
        # 每个样本输出与其真实 mel 内容绑定 (不同段/不同长度互异), 且长度必须完全等于张量尾维
        assert all(int(x) == arr.shape[-1] for x in lens), (
            f"禁止零填充混批: lengths={lens.tolist()} vs shape={arr.shape}"
        )
        embs = np.zeros((bsz, 192), dtype=np.float32)
        for i in range(bsz):
            m = arr[i]
            if float(np.isnan(m).any()):
                embs[i, :] = np.nan
            else:
                # Sample point features that remain distinct after per-band z-score normalization.
                embs[i, 0] = float(m[0, 0]) + 1.0
                embs[i, 1] = float(m[10, m.shape[-1] // 2]) + 0.5
                embs[i, 2] = float(m.shape[-1]) / 1000.0
        return [embs]

    sess.run.side_effect = fake_run
    sess.seen_calls = seen_calls
    return sess


class TestCudaProviderHeuristicAndCache:
    """CUDA provider 自动附带 HEURISTIC 选项且 session 缓存可复用."""

    def test_default_and_bare_cuda_provider_injects_heuristic_and_caches(self, monkeypatch):
        import onnxruntime

        diarize_ort.reset_session_cache()
        created: list[dict] = []

        def fake_session(model_path, sess_options=None, providers=None):
            created.append({"providers": list(providers or []), "opts": sess_options})
            return MagicMock()

        monkeypatch.setattr(onnxruntime, "InferenceSession", fake_session)

        expected_cuda = (
            "CUDAExecutionProvider",
            {
                "cudnn_conv_algo_search": "HEURISTIC",
                "arena_extend_strategy": "kSameAsRequested",
            },
        )

        # 1. 默认 providers → CUDAExecutionProvider 附带 HEURISTIC + kSameAsRequested + 关 mem_pattern
        s1 = diarize_ort._get_titanet_session("/fake/emb.onnx")
        s2 = diarize_ort._get_titanet_session("/fake/emb.onnx")
        assert s1 is s2, "相同参数必须命中缓存"
        assert len(created) == 1
        assert created[0]["providers"][0] == expected_cuda
        assert created[0]["opts"] is not None and created[0]["opts"].enable_mem_pattern is False

        # 2. 显式传入裸 "CUDAExecutionProvider" 同样归一化
        s3 = diarize_ort._get_titanet_session(
            "/fake/emb2.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        assert s3 is not None
        assert created[1]["providers"][0] == expected_cuda
        assert created[1]["opts"] is not None and created[1]["opts"].enable_mem_pattern is False

        # 3. 调用方显式传自定义 CUDA options 时原样保留, 不覆盖
        custom = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "EXHAUSTIVE", "device_id": 1})
        diarize_ort._get_titanet_session("/fake/emb3.onnx", providers=[custom, "CPUExecutionProvider"])
        assert created[2]["providers"][0] == custom

        # 4. 纯 CPU provider 不受影响
        diarize_ort._get_titanet_session(
            "/fake/emb4.onnx", providers=["CPUExecutionProvider"], intra_threads=1, inter_threads=1
        )
        assert created[3]["providers"] == ["CPUExecutionProvider"]
        diarize_ort.reset_session_cache()


class TestExactLengthCudaTitaNetBatching:
    """精确同长 (tol=0) CUDA 批处理: 零填充禁令 + 顺序/数值等价 + NaN 过滤 + 上界 32."""

    @pytest.mark.parametrize("num_samples", [4800, 8000, 16000, 53280, 159840, 160000, 300])
    def test_predict_titanet_mel_frames_matches_actual_mel_width(self, num_samples):
        rng = np.random.default_rng(42)
        wav = rng.standard_normal(num_samples).astype(np.float32) * 0.1
        actual_frames = diarize_ort.compute_titanet_log_mel(wav).shape[1]
        assert diarize_ort._predict_titanet_mel_frames(num_samples) == actual_frames

    def test_cuda_exact_length_batching_matches_serial_order_values_and_caps_batch_size(self):
        rng = np.random.default_rng(7)
        audio = rng.standard_normal(16000 * 30).astype(np.float32) * 0.2

        # 构造 40 个 10s 等长段 (>32 触发拆批) + 3 个 5s 等长段 + 2 个互异长度段 + 1 个过短段
        pairs: list[tuple[int, int]] = []
        ranges: list[list[tuple[int, int]]] = []
        idx = 0
        # 穿插不同长度以验证输出顺序与输入 candidates 严格一致
        for k in range(40):
            start = (k * 3000) % (16000 * 15)
            pairs.append((idx, 0))
            ranges.append([(start, start + 160000)])  # 10.0s -> 1001 frames
            idx += 1
            if k in (1, 10, 25):
                pairs.append((idx, 1))
                ranges.append([(start, start + 80000)])  # 5.0s -> 501 frames
                idx += 1
        # 两个互异长度段
        pairs.append((idx, 0))
        ranges.append([(0, 48000)])  # 3.0s
        idx += 1
        pairs.append((idx, 1))
        ranges.append([(1000, 1000 + 64160)])  # 4.01s
        idx += 1
        # 过短段 (<0.3s) 应被剔除
        pairs.append((idx, 2))
        ranges.append([(0, 1000)])

        min_samples = int(0.3 * 16000)
        cuda_sess = _make_batch_cuda_titanet_session()

        # 1. 新路径: CUDA 精确同长批处理
        embs_batched, pairs_batched = diarize_ort._extract_titanet_embeddings_ordered(
            audio, pairs, ranges, cuda_sess, min_samples, len(audio), max_workers=1,
        )

        # 2. 对照: 强制串行单段 (通过不含 CUDAExecutionProvider 的同逻辑 session)
        serial_sess = _make_batch_cuda_titanet_session()
        serial_sess.get_providers.return_value = ["CPUExecutionProvider"]
        embs_serial, pairs_serial = diarize_ort._extract_titanet_embeddings_ordered(
            audio, pairs, ranges, serial_sess, min_samples, len(audio), max_workers=1,
        )

        assert pairs_batched == pairs[:-1]
        assert pairs_batched == pairs_serial
        assert len(embs_batched) == 45  # 40 + 3 + 2 (过短段剔除)
        # Ensure every segment embedding is uniquely distinguishable so swapping any pair fails.
        emb_matrix = np.stack(embs_batched)
        pairwise_max_abs = np.max(np.abs(emb_matrix[:, None, :] - emb_matrix[None, :, :]), axis=-1)
        off_diag = pairwise_max_abs[np.triu_indices(len(embs_batched), k=1)]
        assert float(off_diag.min()) > 1e-3
        for eb, es in zip(embs_batched, embs_serial):
            np.testing.assert_allclose(eb, es, atol=1e-6)

        # 确认确实发生批处理 (40 个 10s 同长按 B=4 拆成 10 批, 3 个 5s 合并为 1 批, 2 个独长各 1 批 = 13 次调用)
        batch_sizes = sorted(shape[0] for shape, _ in cuda_sess.seen_calls)
        assert max(batch_sizes) == diarize_ort.TITANET_CUDA_EXACT_BATCH_SIZE == 4
        assert batch_sizes == [1, 1, 3] + [4] * 10

    def test_cuda_exact_length_batching_filters_nan_embeddings(self):
        rng = np.random.default_rng(11)
        audio = rng.standard_normal(16000 * 15).astype(np.float32) * 0.2
        # 中间一段注入 NaN 音频, 触发模型输出 NaN embedding
        audio[16000 * 5 : 16000 * 10] = np.nan

        pairs = [(0, 0), (1, 0), (2, 0)]
        ranges = [
            [(0, 16000 * 5)],
            [(16000 * 5, 16000 * 10)],
            [(16000 * 10, 16000 * 15)],
        ]
        cuda_sess = _make_batch_cuda_titanet_session()
        embs, valid_pairs = diarize_ort._extract_titanet_embeddings_ordered(
            audio, pairs, ranges, cuda_sess, int(0.3 * 16000), len(audio), max_workers=1,
        )
        assert valid_pairs == [(0, 0), (2, 0)]
        assert len(embs) == 2
        assert all(not np.isnan(e).any() for e in embs)


class TestOrtCudaClusterMergeExtractor:
    """The CUDA recipe shares its TitaNet session with cluster merge."""

    def test_transcriber_routes_ort_cuda_to_ort_cuda_extractor(self):
        from src.core.qwen3_transcriber import Qwen3DiarizeTranscriber

        tr = Qwen3DiarizeTranscriber(
            asr_model_dir="/fake/asr",
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
        )
        fake_rt = MagicMock()
        fake_rt.recommend_diarize_backend.return_value = "ort_cuda"
        sentinel_fn = MagicMock()

        with patch("src.core.runtime.detect_runtime", return_value=fake_rt), patch(
            "src.core.qwen3.diarize_ort.build_ort_cuda_embedding_extractor_fn",
            return_value=sentinel_fn,
        ) as cuda_builder, patch(
            "src.core.qwen3.diarize_ort.build_ort_cpu_embedding_extractor_fn"
        ) as cpu_builder:
            fn = tr._ensure_embedding_extractor_fn()

        assert fn is sentinel_fn
        cuda_builder.assert_called_once_with("/fake/emb.onnx")
        cpu_builder.assert_not_called()

    def test_build_ort_cuda_extractor_contract_short_long_and_nan(self):
        rng = np.random.default_rng(99)
        audio = rng.standard_normal(16000 * 10).astype(np.float32) * 0.2
        cuda_sess = _make_batch_cuda_titanet_session()

        with patch.object(diarize_ort, "_get_titanet_session", return_value=cuda_sess) as get_sess:
            fn = diarize_ort.build_ort_cuda_embedding_extractor_fn(
                "/fake/emb.onnx", max_segment_sec=4.0
            )
            get_sess.assert_called_once_with("/fake/emb.onnx", providers=None)
            # <0.3s -> None
            assert fn(audio, 0.0, 0.2) is None
            # >max_segment_sec (9s / 4s -> 3 windows averaged, L2 normalized)
            emb = fn(audio, 0.0, 9.0)
            assert emb is not None and emb.shape == (192,)
            np.testing.assert_allclose(np.linalg.norm(emb), 1.0, atol=1e-5)
            assert len(cuda_sess.seen_calls) == 3
            # 全 NaN 段 -> None
            bad = np.full(16000 * 2, np.nan, dtype=np.float32)
            assert fn(bad, 0.0, 2.0) is None

    def test_build_ort_cuda_extractor_default_caps_long_segments_to_10s(self):
        """默认 max_segment_sec=10.0：35s 长段拆 4 窗 <=10s，避免 TitaNet CUDA 巨张量 OOM。"""
        rng = np.random.default_rng(7)
        audio = rng.standard_normal(16000 * 35).astype(np.float32) * 0.1
        cuda_sess = _make_batch_cuda_titanet_session()

        with patch.object(diarize_ort, "_get_titanet_session", return_value=cuda_sess):
            fn = diarize_ort.build_ort_cuda_embedding_extractor_fn("/fake/emb.onnx")
            emb = fn(audio, 0.0, 35.0)
            assert emb is not None and emb.shape == (192,)
            # 35s / 10s -> ceil = 4 等宽窗 (~8.75s <= 10s, 每窗 <= 999 帧)
            assert len(cuda_sess.seen_calls) == 4
            assert all(shape[2] <= 1000 for shape, _lens in cuda_sess.seen_calls)
