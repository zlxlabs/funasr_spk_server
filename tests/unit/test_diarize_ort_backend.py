"""ort_cuda diarize backend (sherpa pipeline 忠实移植) 单测.

覆盖 (对照 sherpa-onnx offline-speaker-diarization-pyannote-impl.h):
1. run_segmentation_chunks: per-chunk 独立 argmax multilabel (不跨 chunk 平均 logits)
2. compute_speakers_per_frame: 全局 frame 网格 per-frame 说话人数 (count/weight 四舍五入)
3. exclude_overlap: 同帧 ≥2 speaker 活跃整帧清零
4. get_chunk_speaker_sample_indexes: per-(chunk,speaker) 采样区间, <10 活跃帧跳过
5. relabel_chunks / finalize_labels: cluster 重标 + per-frame top-k
6. labels_to_turns: 帧→秒映射 (receptive field scale/offset), gap 合并, min_duration_on 过滤
7. run_diarization_ort_cuda 端到端: 静音 / 单说话人(单 chunk 特例) / slot 置换根因回归
8. run_diarization_dispatched: backend 路由

ORT session 全 mock, 不真实加载. Integration parity 测试在 tests/integration/.

根因背景 (2026-06-10): 旧实现跨 chunk 平均 powerset logits — pyannote 的 speaker
slot 是 chunk 局部的, 跨 chunk 平均会把不同说话人混进同一 slot, 提出来的 turn 含
混合语音, per-turn embedding 全是"混合脸"→ 短音频聚成 1 簇 (under-detect).
sherpa 的正确做法: 每 chunk 独立 argmax, embedding 按 (chunk, local_speaker) 提取.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.core.qwen3.diarize_ort import (
    PYANNOTE_CHUNK_SAMPLES,
    PYANNOTE_RECEPTIVE_FIELD_SHIFT,
    PYANNOTE_RECEPTIVE_FIELD_SIZE,
    PYANNOTE_STEP_SAMPLES,
)

# 帧→秒映射常量 (sherpa ComputeResult)
_SCALE = PYANNOTE_RECEPTIVE_FIELD_SHIFT / 16000.0  # 0.016875 s/frame
_OFFSET = 0.5 * PYANNOTE_RECEPTIVE_FIELD_SIZE / 16000.0  # ~0.031 s


# ==================== compute_speakers_per_frame ====================


def test_speakers_per_frame_two_chunks_single_speaker_each():
    """chunk0 slot0 全活跃 + chunk1 slot1 全活跃 → 重叠区平均后仍是 1 人/帧."""
    from src.core.qwen3.diarize_ort import compute_speakers_per_frame

    c0 = np.zeros((589, 3), dtype=np.int8)
    c0[:, 0] = 1
    c1 = np.zeros((589, 3), dtype=np.int8)
    c1[:, 1] = 1
    spf = compute_speakers_per_frame([c0, c1])
    # num_frames = (160000 + 16000) // 270 + 1 = 652
    assert spf.shape[0] == (PYANNOTE_CHUNK_SAMPLES + PYANNOTE_STEP_SAMPLES) // PYANNOTE_RECEPTIVE_FIELD_SHIFT + 1
    assert spf[0] == 1
    assert spf[300] == 1  # 两 chunk 重叠区: count=2/weight=2 → 1
    assert spf[-1] == 0  # 尾部无 chunk 覆盖


def test_speakers_per_frame_all_silence_returns_zeros():
    from src.core.qwen3.diarize_ort import compute_speakers_per_frame

    chunks = [np.zeros((589, 3), dtype=np.int8) for _ in range(3)]
    spf = compute_speakers_per_frame(chunks)
    assert int(spf.max()) == 0


# ==================== exclude_overlap ====================


def test_exclude_overlap_zeroes_multi_speaker_frames():
    from src.core.qwen3.diarize_ort import exclude_overlap

    label = np.zeros((10, 3), dtype=np.int8)
    label[2, 1] = 1  # 单 speaker 帧 — 保留
    label[5, 0] = 1
    label[5, 1] = 1  # 双 speaker 帧 — 清零
    out = exclude_overlap(label)
    assert out[2, 1] == 1
    assert out[5].sum() == 0
    # 原 label 不被原地修改
    assert label[5].sum() == 2


# ==================== get_chunk_speaker_sample_indexes ====================


def test_sample_indexes_maps_frames_to_samples_with_chunk_offset():
    """chunk1 的 slot0 全程活跃 → 采样区间带 chunk offset (sherpa 帧→样点映射)."""
    from src.core.qwen3.diarize_ort import get_chunk_speaker_sample_indexes

    c0 = np.zeros((589, 3), dtype=np.int8)
    c0[0:100, 1] = 1  # chunk0 slot1: 100 帧 ≥ 10 → 保留
    c0[200:205, 2] = 1  # chunk0 slot2: 5 帧 < 10 → 跳过
    c1 = np.zeros((589, 3), dtype=np.int8)
    c1[:, 0] = 1  # chunk1 slot0: 全程活跃 (末尾 is_active 收尾分支)
    pairs, ranges = get_chunk_speaker_sample_indexes([c0, c1])

    assert pairs == [(0, 1), (1, 0)]
    # chunk0 slot1: [0, 100) 帧 → [0, int(100/589*160000)) 样点
    assert ranges[0] == [(0, int(100 / 589 * PYANNOTE_CHUNK_SAMPLES))]
    # chunk1 slot0: 活跃到末尾 → end 用 (num_frames-1)/num_frames 映射 + offset 16000
    expect_end = int((589 - 1) / 589 * PYANNOTE_CHUNK_SAMPLES) + PYANNOTE_STEP_SAMPLES
    assert ranges[1] == [(PYANNOTE_STEP_SAMPLES, expect_end)]


def test_sample_indexes_excludes_overlap_frames():
    """重叠帧先剔除再提取: slot0 与 slot1 同帧活跃的区间不进任何 speaker 的采样段."""
    from src.core.qwen3.diarize_ort import get_chunk_speaker_sample_indexes

    c0 = np.zeros((589, 3), dtype=np.int8)
    c0[0:100, 0] = 1
    c0[50:100, 1] = 1  # [50,100) 双人重叠 → 剔除后 slot0 只剩 [0,50), slot1 全没
    pairs, ranges = get_chunk_speaker_sample_indexes([c0])
    assert pairs == [(0, 0)]
    assert ranges[0] == [(0, int(50 / 589 * PYANNOTE_CHUNK_SAMPLES))]


# ==================== relabel_chunks / finalize_labels ====================


def test_relabel_chunks_maps_local_slots_to_cluster_columns():
    from src.core.qwen3.diarize_ort import relabel_chunks

    label = np.zeros((10, 3), dtype=np.int8)
    label[0:4, 0] = 1  # slot0 → cluster 1
    label[6:9, 2] = 1  # slot2 → cluster 0
    label[5, 1] = 1  # slot1 不在映射里 (embedding 被跳过) → 丢弃
    out = relabel_chunks([label], {(0, 0): 1, (0, 2): 0}, num_clusters=2)
    assert len(out) == 1
    assert out[0].shape == (10, 2)
    assert out[0][2, 1] == 1 and out[0][2, 0] == 0
    assert out[0][7, 0] == 1 and out[0][7, 1] == 0
    assert out[0][5].sum() == 0


def test_finalize_labels_picks_topk_clusters_per_frame():
    from src.core.qwen3.diarize_ort import finalize_labels

    count = np.array([[5, 3], [0, 0], [2, 4]], dtype=np.int32)
    spf = np.array([1, 0, 2], dtype=np.int32)
    out = finalize_labels(count, spf)
    assert out[0].tolist() == [1, 0]  # top-1 → cluster0
    assert out[1].tolist() == [0, 0]  # 0 人帧
    assert out[2].tolist() == [1, 1]  # top-2 → 全选


# ==================== labels_to_turns ====================


def test_labels_to_turns_frame_to_seconds_mapping():
    """活跃帧 [10, 100) → [10*scale+offset, 100*scale+offset] 秒."""
    from src.core.qwen3.diarize_ort import labels_to_turns

    final = np.zeros((600, 1), dtype=np.int8)
    final[10:100, 0] = 1
    turns = labels_to_turns(final, min_duration_on=0.3, min_duration_off=0.5)
    assert len(turns) == 1
    np.testing.assert_allclose(turns[0]["start"], 10 * _SCALE + _OFFSET, atol=1e-6)
    np.testing.assert_allclose(turns[0]["end"], 100 * _SCALE + _OFFSET, atol=1e-6)
    assert turns[0]["speaker"] == 0


def test_labels_to_turns_merges_gap_below_min_duration_off():
    """同 speaker 两段 gap 0.169s < min_duration_off=0.5 → 合并为一段."""
    from src.core.qwen3.diarize_ort import labels_to_turns

    final = np.zeros((600, 1), dtype=np.int8)
    final[10:100, 0] = 1
    final[110:200, 0] = 1  # gap = 10 帧 ≈ 0.169s
    turns = labels_to_turns(final, min_duration_on=0.3, min_duration_off=0.5)
    assert len(turns) == 1
    np.testing.assert_allclose(turns[0]["end"], 200 * _SCALE + _OFFSET, atol=1e-6)


def test_labels_to_turns_keeps_gap_above_min_duration_off():
    from src.core.qwen3.diarize_ort import labels_to_turns

    final = np.zeros((600, 1), dtype=np.int8)
    final[10:100, 0] = 1
    final[110:200, 0] = 1
    turns = labels_to_turns(final, min_duration_on=0.3, min_duration_off=0.1)
    assert len(turns) == 2


def test_labels_to_turns_drops_segment_below_min_duration_on():
    """0.17s 段 ≤ min_duration_on=0.3 → 丢弃."""
    from src.core.qwen3.diarize_ort import labels_to_turns

    final = np.zeros((600, 2), dtype=np.int8)
    final[10:20, 0] = 1  # 10 帧 ≈ 0.169s — 丢
    final[100:300, 1] = 1  # 200 帧 ≈ 3.4s — 留
    turns = labels_to_turns(final, min_duration_on=0.3, min_duration_off=0.5)
    assert len(turns) == 1
    assert turns[0]["speaker"] == 1


# ==================== mock sessions ====================


def _make_fake_pyannote_session(class_idx: int):
    """batch-aware fake pyannote session: 按 feed 的 B 返回 (B, 589, 7), 累计 fed_rows."""
    sess = MagicMock()
    fake_in = MagicMock()
    fake_in.name = "x"
    sess.get_inputs.return_value = [fake_in]
    sess.fed_rows = 0

    def fake_run(_, feed):
        batch = feed["x"].shape[0]
        sess.fed_rows += batch
        out = np.zeros((batch, 589, 7), dtype=np.float32)
        out[..., class_idx] = 1.0
        return [out]

    sess.run.side_effect = fake_run
    return sess


def _make_fake_titanet_session(embedding_vec: np.ndarray):
    sess = MagicMock()
    in_audio = MagicMock()
    in_audio.name = "audio_signal"
    in_len = MagicMock()
    in_len.name = "length"
    sess.get_inputs.return_value = [in_audio, in_len]
    out_embs = MagicMock()
    out_embs.name = "embs"
    sess.get_outputs.return_value = [out_embs]

    def fake_run(_, feed):
        return [embedding_vec.reshape(1, -1).astype(np.float32)]

    sess.run.side_effect = fake_run
    return sess


def test_compute_titanet_embedding_selects_embs_output_not_logits():
    """NeMo TitaNet ONNX 输出 [logits (B,16681), embs (B,192)] — 必须取 embs.

    回归: 旧实现取 outputs[0] (训练集分类 logits) 当 embedding 聚类, logits
    离散度大, 60min 长音频上主说话人被劈出 ~4% 卫星簇 (2026-06-10 评测).
    """
    from src.core.qwen3.diarize_ort import compute_titanet_embedding

    sess = MagicMock()
    in_audio = MagicMock()
    in_audio.name = "audio_signal"
    in_len = MagicMock()
    in_len.name = "length"
    sess.get_inputs.return_value = [in_audio, in_len]
    out_logits = MagicMock()
    out_logits.name = "logits"
    out_embs = MagicMock()
    out_embs.name = "embs"
    sess.get_outputs.return_value = [out_logits, out_embs]

    embs = np.zeros((1, 192), dtype=np.float32)
    embs[0, 0] = 1.0

    def fake_run(output_names, feed):
        if output_names == ["embs"]:
            return [embs]
        # 旧行为: run(None, feed) 返回全部输出, [0] 是 logits
        return [np.ones((1, 16681), dtype=np.float32), embs]

    sess.run.side_effect = fake_run

    with patch(
        "src.core.qwen3.diarize_ort.compute_titanet_log_mel",
        return_value=np.zeros((80, 10), dtype=np.float32),
    ):
        emb = compute_titanet_embedding(np.zeros(8000, dtype=np.float32), sess)
    assert emb.shape == (192,), f"应取 192 维 embs 输出, got {emb.shape}"


# ==================== run_diarization_ort_cuda 端到端 ====================


def test_run_diarization_ort_cuda_returns_empty_for_silent_audio(tmp_path):
    """全 silence 音频 → pyannote 全 class 0 → 空 list."""
    import soundfile as sf

    from src.core.qwen3.diarize_ort import run_diarization_ort_cuda

    audio_path = tmp_path / "silence.wav"
    sf.write(str(audio_path), np.zeros(16000 * 5, dtype=np.float32), 16000)

    with patch(
        "src.core.qwen3.diarize_ort._get_pyannote_session",
        return_value=_make_fake_pyannote_session(class_idx=0),
    ), patch(
        "src.core.qwen3.diarize_ort._get_titanet_session",
        return_value=_make_fake_titanet_session(np.ones(192, dtype=np.float32)),
    ):
        turns = run_diarization_ort_cuda(
            str(audio_path),
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
        )
    assert turns == []


def test_run_diarization_ort_cuda_single_chunk_special_case(tmp_path):
    """5s 音频 (< 10s 窗) = 单 chunk: 不聚类, 直接用 chunk 局部 slot 输出 (sherpa 特例)."""
    import soundfile as sf

    from src.core.qwen3.diarize_ort import run_diarization_ort_cuda

    audio_path = tmp_path / "voice.wav"
    rng = np.random.RandomState(0)
    sf.write(str(audio_path), (rng.randn(16000 * 5) * 0.1).astype(np.float32), 16000)

    titanet = _make_fake_titanet_session(np.ones(192, dtype=np.float32))
    with patch(
        "src.core.qwen3.diarize_ort._get_pyannote_session",
        return_value=_make_fake_pyannote_session(class_idx=1),
    ), patch(
        "src.core.qwen3.diarize_ort._get_titanet_session",
        return_value=titanet,
    ):
        turns = run_diarization_ort_cuda(
            str(audio_path),
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
        )
    assert len(turns) >= 1
    for t in turns:
        assert t["speaker"] == 0
        assert t["end"] > t["start"]
    # 单 chunk 特例不应跑 embedding
    titanet.run.assert_not_called()


def test_run_diarization_ort_cuda_survives_slot_permutation_across_chunks(tmp_path):
    """根因回归: pyannote 的 speaker slot 跨 chunk 置换时, 两个说话人不得被合并.

    场景: 20s 音频, 前 10s 说话人 A (DC +0.5), 后 10s 说话人 B (DC -0.5).
    fake pyannote 每个 chunk 用不同的 slot 编号标注 A/B (slot = chunk_idx 轮转),
    模拟真实 pyannote 'slot 是 chunk 局部' 的行为. 旧实现跨 chunk 平均 logits 会
    把 A/B 混进同一 activity → 1 簇; sherpa 式 per-(chunk,slot) embedding 必须出 2 簇.
    """
    import soundfile as sf

    from src.core.qwen3.diarize_ort import run_diarization_ort_cuda

    n = 16000 * 20
    boundary = 16000 * 10
    audio = np.concatenate(
        [np.full(boundary, 0.5, dtype=np.float32), np.full(n - boundary, -0.5, dtype=np.float32)]
    )
    audio_path = tmp_path / "two_spk.wav"
    sf.write(str(audio_path), audio, 16000)

    # fake pyannote: 第 i 个 chunk 把 A 标到 slot i%3, B 标到 slot (i+1)%3
    # (batch-aware: 按 feed 的 B 逐行产出, 行序 = 全局 chunk 序)
    call_idx = {"i": 0}
    sess = MagicMock()
    fake_in = MagicMock()
    fake_in.name = "x"
    sess.get_inputs.return_value = [fake_in]

    def fake_seg_run(_, feed):
        rows = []
        for _ in range(feed["x"].shape[0]):
            i = call_idx["i"]
            call_idx["i"] += 1
            start_sample = i * PYANNOTE_STEP_SAMPLES
            f_b = int(np.clip(round((boundary - start_sample) / PYANNOTE_CHUNK_SAMPLES * 589), 0, 589))
            row = np.zeros((589, 7), dtype=np.float32)
            row[:f_b, 1 + i % 3] = 1.0  # A → 单人 class (slot i%3)
            row[f_b:, 1 + (i + 1) % 3] = 1.0  # B → 单人 class (slot (i+1)%3)
            rows.append(row)
        return [np.stack(rows)]

    sess.run.side_effect = fake_seg_run

    # fake embedding: 按音频 DC 符号区分说话人 (A→e1, B→e2, 正交)
    e1 = np.zeros(192, dtype=np.float32)
    e1[0] = 1.0
    e2 = np.zeros(192, dtype=np.float32)
    e2[1] = 1.0

    def fake_embedding(seg_audio, _sess, **kwargs):
        return e1 if float(np.mean(seg_audio)) > 0 else e2

    with patch(
        "src.core.qwen3.diarize_ort._get_pyannote_session", return_value=sess
    ), patch(
        "src.core.qwen3.diarize_ort._get_titanet_session", return_value=MagicMock()
    ), patch(
        "src.core.qwen3.diarize_ort.compute_titanet_embedding", side_effect=fake_embedding
    ):
        turns = run_diarization_ort_cuda(
            str(audio_path),
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
            cluster_threshold=0.9,
        )

    speakers = {t["speaker"] for t in turns}
    assert len(speakers) == 2, f"slot 置换下应保住 2 speakers, got {turns}"
    # 时间结构: 5s 处与 15s 处属于不同说话人
    def speaker_at(ts: float) -> int:
        for t in turns:
            if t["start"] <= ts <= t["end"]:
                return t["speaker"]
        raise AssertionError(f"{ts}s 没有 turn 覆盖: {turns}")

    assert speaker_at(5.0) != speaker_at(15.0)


# ==================== run_diarization_dispatched ====================


def test_dispatch_routes_to_ort_cpu_on_mac(monkeypatch):
    """The real Mac runtime uses the CPU route when no backend is supplied."""
    import sys

    from src.core.config import config
    from src.core.qwen3 import diarize as diarize_mod

    monkeypatch.setattr(config, "runtime", "")
    monkeypatch.setattr(config.qwen3, "diarize_backend", "auto")

    with patch.object(sys, "platform", "darwin"), patch(
        "src.core.qwen3.diarize_ort.run_diarization_ort_cpu",
        return_value=[{"start": 0.0, "end": 1.0, "speaker": 0}],
    ) as cpu_mock, patch(
        "src.core.qwen3.diarize_ort.run_diarization_ort_cuda",
        return_value=[],
    ) as cuda_mock:
        result = diarize_mod.run_diarization_dispatched(
            "/fake.wav",
            segmentation_model="/seg.onnx",
            embedding_model="/emb.onnx",
        )
    cpu_mock.assert_called_once()
    cuda_mock.assert_not_called()
    assert result[0]["speaker"] == 0


def test_dispatch_config_override_forces_ort_cuda(monkeypatch):
    """The configured ort_cuda backend bypasses the runtime's auto recommendation."""
    from src.core.config import config
    from src.core.qwen3 import diarize as diarize_mod

    monkeypatch.setattr(config.qwen3, "diarize_backend", "ort_cuda")

    with patch("src.core.qwen3.diarize_ort.run_diarization_ort_cpu") as cpu_mock, patch(
        "src.core.qwen3.diarize_ort.run_diarization_ort_cuda",
        return_value=[{"start": 0.0, "end": 1.0, "speaker": 0}],
    ) as ort_mock:
        result = diarize_mod.run_diarization_dispatched(
            "/fake.wav",
            segmentation_model="/seg.onnx",
            embedding_model="/emb.onnx",
        )
    cpu_mock.assert_not_called()
    ort_mock.assert_called_once()
    assert result[0]["speaker"] == 0


def test_dispatch_explicit_backend_param_overrides_runtime(monkeypatch):
    from src.core.config import config
    from src.core.qwen3 import diarize as diarize_mod

    monkeypatch.setattr(config.qwen3, "diarize_backend", "ort_cuda")
    with patch("src.core.qwen3.diarize_ort.run_diarization_ort_cpu", return_value=[]) as cpu_mock, patch(
        "src.core.qwen3.diarize_ort.run_diarization_ort_cuda"
    ) as cuda_mock:
        diarize_mod.run_diarization_dispatched(
            "/fake.wav",
            segmentation_model="/seg.onnx",
            embedding_model="/emb.onnx",
            backend="ort_cpu",
            min_duration_on=0.8,
            min_duration_off=0.1,
        )
    cpu_mock.assert_called_once()
    assert cpu_mock.call_args.kwargs["min_duration_on"] == 0.8
    assert cpu_mock.call_args.kwargs["min_duration_off"] == 0.1
    cuda_mock.assert_not_called()


# ==================== step_samples 全链路透传 (Card A1) ====================


def _write_20s_two_tone_wav(tmp_path):
    """20s 音频: 前 10s +0.5 DC, 后 10s -0.5 DC — 保证 pipeline 走到 embedding/聚类各阶段."""
    import soundfile as sf

    n = 16000 * 20
    audio = np.concatenate(
        [
            np.full(16000 * 10, 0.5, dtype=np.float32),
            np.full(n - 16000 * 10, -0.5, dtype=np.float32),
        ]
    )
    audio_path = tmp_path / "twenty.wav"
    sf.write(str(audio_path), audio, 16000)
    return str(audio_path)


def _spy_grid_functions(captured: dict):
    """包装 diarize_ort 三个网格函数, 记录 window_shift 实参后委托真实现."""
    import src.core.qwen3.diarize_ort as diarize_ort

    real_spf = diarize_ort.compute_speakers_per_frame
    real_pairs = diarize_ort.get_chunk_speaker_sample_indexes
    real_grid = diarize_ort.compute_speaker_count_grid

    def spy_spf(chunk_labels, **kwargs):
        captured["spf"] = kwargs.get("window_shift")
        return real_spf(chunk_labels, **kwargs)

    def spy_pairs(chunk_labels, **kwargs):
        captured["pairs"] = kwargs.get("window_shift")
        return real_pairs(chunk_labels, **kwargs)

    def spy_grid(relabeled, num_samples, **kwargs):
        captured["grid"] = kwargs.get("window_shift")
        return real_grid(relabeled, num_samples, **kwargs)

    return (
        patch.object(diarize_ort, "compute_speakers_per_frame", side_effect=spy_spf),
        patch.object(
            diarize_ort, "get_chunk_speaker_sample_indexes", side_effect=spy_pairs
        ),
        patch.object(
            diarize_ort, "compute_speaker_count_grid", side_effect=spy_grid
        ),
    )


def test_run_diarization_ort_cuda_threads_custom_step_samples_through_pipeline(tmp_path):
    """自定义 step_samples=80000 全链路穿透: chunk 数按 0.5s 步进, 三个网格函数
    收到的 window_shift 均为 80000 (Card A1 验收 1)."""
    from src.core.qwen3.diarize_ort import run_diarization_ort_cuda

    audio_path = _write_20s_two_tone_wav(tmp_path)
    seg_sess = _make_fake_pyannote_session(class_idx=1)
    captured: dict = {}
    p_spf, p_pairs, p_grid = _spy_grid_functions(captured)

    with patch(
        "src.core.qwen3.diarize_ort._get_pyannote_session", return_value=seg_sess
    ), patch(
        "src.core.qwen3.diarize_ort._get_titanet_session",
        return_value=_make_fake_titanet_session(np.ones(192, dtype=np.float32)),
    ), patch(
        "src.core.qwen3.diarize_ort.compute_titanet_log_mel",
        return_value=np.zeros((80, 10), dtype=np.float32),
    ), p_spf, p_pairs, p_grid:
        turns = run_diarization_ort_cuda(
            audio_path,
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
            step_samples=80000,
        )

    assert len(turns) >= 1
    # 20s @ step 80000 → (20-10)/5 + 1 = 3 chunks (批量送入后行总数不变)
    assert seg_sess.fed_rows == 3
    assert captured["spf"] == 80000
    assert captured["pairs"] == 80000
    assert captured["grid"] == 80000


def test_run_diarization_ort_cuda_default_step_samples_stays_16000(tmp_path):
    """不传 step_samples → 默认 16000 (1s): 20s 音频 11 chunks, 网格函数 window_shift=16000.
    默认行为回归守卫 (Card A1 锁定决策)."""
    from src.core.qwen3.diarize_ort import (
        PYANNOTE_STEP_SAMPLES,
        run_diarization_ort_cuda,
    )

    audio_path = _write_20s_two_tone_wav(tmp_path)
    seg_sess = _make_fake_pyannote_session(class_idx=1)
    captured: dict = {}
    p_spf, p_pairs, p_grid = _spy_grid_functions(captured)

    with patch(
        "src.core.qwen3.diarize_ort._get_pyannote_session", return_value=seg_sess
    ), patch(
        "src.core.qwen3.diarize_ort._get_titanet_session",
        return_value=_make_fake_titanet_session(np.ones(192, dtype=np.float32)),
    ), patch(
        "src.core.qwen3.diarize_ort.compute_titanet_log_mel",
        return_value=np.zeros((80, 10), dtype=np.float32),
    ), p_spf, p_pairs, p_grid:
        turns = run_diarization_ort_cuda(
            audio_path,
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
        )

    assert len(turns) >= 1
    assert seg_sess.fed_rows == 11  # (20-10)/1 + 1
    assert captured["spf"] == PYANNOTE_STEP_SAMPLES == 16000
    assert captured["pairs"] == 16000
    assert captured["grid"] == 16000


# ==================== TitaNet log-mel 预处理缓存 (Card A1) ====================


def test_compute_titanet_log_mel_caches_hann_and_mel_filterbank(monkeypatch):
    """hann_window / librosa mel filterbank 按参数缓存: 第二次调用不重复构造,
    输出 bitwise 一致 (Card A1 验收 2: 缓存命中不重复构造)."""
    import librosa
    from scipy.signal import windows as scipy_windows

    import src.core.qwen3.diarize_ort as diarize_ort

    diarize_ort.reset_session_cache()
    audio = (np.random.RandomState(0).randn(16000) * 0.1).astype(np.float32)

    calls = {"mel": 0, "hann": 0}
    real_mel = librosa.filters.mel
    real_hann = scipy_windows.hann

    def counting_mel(*args, **kwargs):
        calls["mel"] += 1
        return real_mel(*args, **kwargs)

    def counting_hann(*args, **kwargs):
        calls["hann"] += 1
        return real_hann(*args, **kwargs)

    monkeypatch.setattr(librosa.filters, "mel", counting_mel)
    monkeypatch.setattr(scipy_windows, "hann", counting_hann)

    out1 = diarize_ort.compute_titanet_log_mel(audio)
    first_mel, first_hann = calls["mel"], calls["hann"]
    assert first_mel >= 1 and first_hann >= 1

    out2 = diarize_ort.compute_titanet_log_mel(audio)
    assert calls["mel"] == first_mel, "mel filterbank 应命中缓存不再构造"
    assert calls["hann"] == first_hann, "hann window 应命中缓存不再构造"
    np.testing.assert_array_equal(out1, out2)  # 缓存不改变输出 (bitwise)


def test_compute_titanet_log_mel_filterbank_cache_keyed_by_params(monkeypatch):
    """不同 (sr, n_fft, n_mels, fmin, fmax) 各建一份 filterbank, 同参数复用不串味."""
    import librosa

    import src.core.qwen3.diarize_ort as diarize_ort

    diarize_ort.reset_session_cache()
    audio = (np.random.RandomState(1).randn(8000) * 0.1).astype(np.float32)

    mel_calls = []
    real_mel = librosa.filters.mel

    def recording_mel(*args, **kwargs):
        mel_calls.append((kwargs.get("n_mels"), kwargs.get("n_fft")))
        return real_mel(*args, **kwargs)

    monkeypatch.setattr(librosa.filters, "mel", recording_mel)

    diarize_ort.compute_titanet_log_mel(audio, n_mels=80, n_fft=512)
    diarize_ort.compute_titanet_log_mel(audio, n_mels=64, n_fft=512)
    diarize_ort.compute_titanet_log_mel(audio, n_mels=80, n_fft=512)  # 命中缓存

    assert mel_calls == [(80, 512), (64, 512)], (
        f"同参数不应重复构造 filterbank, 实际构造序列 {mel_calls}"
    )


# ==================== ort_cpu backend / session cache key (Card A1) ====================


def test_extract_titanet_embeddings_ordered_with_threadpool_keeps_order():
    """max_workers>1: ThreadPoolExecutor 并发提取后结果顺序与 candidates 严格一致,
    NaN 段剔除语义不变 (Card A1 验收 2: 严格保持原 pairs 顺序且跳过 NaN/短段)."""
    import src.core.qwen3.diarize_ort as diarize_ort

    audio = np.arange(1000, dtype=np.float32)
    pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    sample_ranges = [
        [(0, 400)],
        [(0, 300)],
        [(0, 200)],  # < min_samples=250 → 跳过
        [(0, 500)],
    ]

    def fake_embedding(seg_audio, _sess, **_kwargs):
        emb = np.full(192, float(seg_audio.shape[0]), dtype=np.float32)
        if seg_audio.shape[0] == 500:
            emb[0] = np.nan  # 模拟 NaN embedding 段
        return emb

    with patch.object(diarize_ort, "compute_titanet_embedding", side_effect=fake_embedding):
        embeddings, valid_pairs = diarize_ort._extract_titanet_embeddings_ordered(
            audio, pairs, sample_ranges, MagicMock(), min_samples=250,
            num_audio_samples=1000, max_workers=4,
        )

    # 顺序: (0,0)=400, (0,1)=300, (1,1)=500-NaN 被剔 → 只剩前两个
    assert valid_pairs == [(0, 0), (0, 1)]
    assert [int(e[0]) for e in embeddings] == [400, 300]


class TestOrtSessionCacheKey:
    """session cache key = (model_path, providers_tuple, intra, inter) (Card A1 验收)."""

    def setup_method(self):
        from src.core.qwen3.diarize_ort import reset_session_cache

        reset_session_cache()

    def test_same_key_reuses_session_different_key_rebuilds(self, monkeypatch):
        import onnxruntime

        import src.core.qwen3.diarize_ort as diarize_ort

        constructed = []
        fake_sess = MagicMock()

        def fake_init(model_path, sess_options=None, providers=None):
            constructed.append((model_path, tuple(providers), sess_options))
            return fake_sess

        monkeypatch.setattr(onnxruntime, "InferenceSession", fake_init)

        s1 = diarize_ort._get_pyannote_session(
            "/m.onnx", providers=["CPUExecutionProvider"], intra_threads=4
        )
        s2 = diarize_ort._get_pyannote_session(
            "/m.onnx", providers=["CPUExecutionProvider"], intra_threads=4
        )
        s3 = diarize_ort._get_pyannote_session(
            "/m.onnx", providers=["CPUExecutionProvider"], intra_threads=1
        )
        s4 = diarize_ort._get_titanet_session(
            "/m.onnx", providers=["CPUExecutionProvider"], intra_threads=1, inter_threads=1
        )
        assert s1 is s2, "同 key session 应复用不重建"
        assert len(constructed) == 3, f"异 key 应重建, 实际构造 {constructed}"
        assert s3 is not None and s4 is not None
        # key 含 providers / intra / inter
        assert constructed[0][1] == ("CPUExecutionProvider",)
        assert constructed[0][2].intra_op_num_threads == 4

    def test_default_threads_leave_session_options_unset(self, monkeypatch):
        """intra=inter=0 (ort_cuda 默认路径) → 不设 SessionOptions, ORT 默认线程行为不变."""
        import onnxruntime

        import src.core.qwen3.diarize_ort as diarize_ort

        captured = {}

        def fake_init(model_path, sess_options=None, providers=None):
            captured["opts"] = sess_options
            return MagicMock()

        monkeypatch.setattr(onnxruntime, "InferenceSession", fake_init)
        diarize_ort._get_pyannote_session("/m.onnx")
        assert captured["opts"] is None


def _install_fake_ort_factory(monkeypatch, seg_mock_box: dict, emb_mock_box: dict):
    """替身 onnxruntime.InferenceSession: 按 model_path 返回 pyannote / TitaNet mock,
    并记录构造实参 (providers / sess_options)."""
    import onnxruntime

    constructed = []
    emb_vec = np.ones(192, dtype=np.float32)

    def fake_init(model_path, sess_options=None, providers=None):
        constructed.append(
            {"model": model_path, "providers": list(providers or []), "opts": sess_options}
        )
        if model_path.endswith("seg.onnx"):
            sess = _make_fake_pyannote_session(class_idx=1)
            seg_mock_box["sess"] = sess
        else:
            sess = _make_fake_titanet_session(emb_vec)
            emb_mock_box["sess"] = sess
        return sess

    monkeypatch.setattr(onnxruntime, "InferenceSession", fake_init)
    return constructed


class TestRunDiarizationOrtCpu:
    """run_diarization_ort_cpu: 显式 CPU provider + pyannote intra=num_threads +
    TitaNet intra=1/inter=1 线程池并发 (Card A1 验收 2)."""

    def test_cpu_backend_config_and_two_speaker_result(self, tmp_path, monkeypatch):
        audio_path = _write_20s_two_tone_wav(tmp_path)
        seg_box: dict = {}
        emb_box: dict = {}
        constructed = _install_fake_ort_factory(monkeypatch, seg_box, emb_box)

        e1 = np.zeros(192, dtype=np.float32)
        e1[0] = 1.0
        e2 = np.zeros(192, dtype=np.float32)
        e2[1] = 1.0

        def sign_based_embedding(seg_audio, _sess, **_kwargs):
            # 按音频 DC 符号区分说话人 (与槽位置换回归测试同一套 fake 语义)
            return e1 if float(np.mean(seg_audio)) > 0 else e2

        executor_kwargs = []

        def recording_executor(*args, **kwargs):
            executor_kwargs.append(kwargs.get("max_workers", args[0] if args else None))
            return ThreadPoolExecutor(*args, **kwargs)

        import src.core.qwen3.diarize_ort as diarize_ort

        diarize_ort.reset_session_cache()
        with patch.object(
            diarize_ort, "ThreadPoolExecutor", side_effect=recording_executor
        ), patch.object(
            diarize_ort, "compute_titanet_embedding", side_effect=sign_based_embedding
        ):
            turns = diarize_ort.run_diarization_ort_cpu(
                audio_path,
                segmentation_model="/fake/seg.onnx",
                embedding_model="/fake/emb.onnx",
                num_threads=3,
            )

        assert len(turns) >= 1
        assert len({t["speaker"] for t in turns}) == 2, "双说话人语义不得因并发丢失"
        # 构造实参: 显式 CPU provider; pyannote intra=3; TitaNet intra=1/inter=1
        assert all(c["providers"] == ["CPUExecutionProvider"] for c in constructed)
        seg_opts = next(c["opts"] for c in constructed if c["model"].endswith("seg.onnx"))
        emb_opts = next(c["opts"] for c in constructed if c["model"].endswith("emb.onnx"))
        assert seg_opts.intra_op_num_threads == 3
        assert emb_opts.intra_op_num_threads == 1
        assert emb_opts.inter_op_num_threads == 1
        # TitaNet 走 ThreadPoolExecutor(max_workers=3)
        assert executor_kwargs and executor_kwargs[0] == 3

    @pytest.mark.parametrize("cpu_count,expected", [(64, 8), (2, 2)])
    def test_num_threads_fallback_caps_at_8(self, tmp_path, monkeypatch, cpu_count, expected):
        """num_threads<=0 → 回落 min(os.cpu_count() or 4, 8) (Card A1 假设)."""
        seg_box: dict = {}
        emb_box: dict = {}
        constructed = _install_fake_ort_factory(monkeypatch, seg_box, emb_box)
        monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)

        import src.core.qwen3.diarize_ort as diarize_ort

        diarize_ort.reset_session_cache()
        audio_path = tmp_path / "tiny.wav"
        sf_write_tiny_16k(str(audio_path))

        diarize_ort.run_diarization_ort_cpu(
            str(audio_path),
            segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
            num_threads=0,
        )
        seg_opts = next(c["opts"] for c in constructed if c["model"].endswith("seg.onnx"))
        assert seg_opts.intra_op_num_threads == expected


def sf_write_tiny_16k(path: str) -> None:
    """写 5s 16k 测试 wav (单 chunk 特例路径, 不触发 embedding)."""
    import soundfile as sf

    sf.write(path, np.zeros(16000 * 5, dtype=np.float32), 16000)


# ==================== dispatch ort_cpu 路由 (Card A1) ====================


def test_dispatch_explicit_backend_ort_cpu_routes_to_ort_cpu():
    from src.core.qwen3 import diarize as diarize_mod

    with patch(
        "src.core.qwen3.diarize_ort.run_diarization_ort_cpu",
        return_value=[{"start": 0.0, "end": 1.0, "speaker": 0}],
    ) as cpu_mock, patch("src.core.qwen3.diarize_ort.run_diarization_ort_cuda") as cuda_mock:
        result = diarize_mod.run_diarization_dispatched(
            "/fake.wav",
            segmentation_model="/seg.onnx",
            embedding_model="/emb.onnx",
            backend="ort_cpu",
            num_threads=4,
        )
    cuda_mock.assert_not_called()
    cpu_mock.assert_called_once()
    assert result[0]["speaker"] == 0


def test_dispatch_config_override_ort_cpu_routes_to_ort_cpu(monkeypatch):
    """The configured ort_cpu backend bypasses the runtime's auto recommendation."""
    from src.core.config import config
    from src.core.qwen3 import diarize as diarize_mod

    monkeypatch.setattr(config.qwen3, "diarize_backend", "ort_cpu")

    with patch("src.core.qwen3.diarize_ort.run_diarization_ort_cuda") as cuda_mock, patch(
        "src.core.qwen3.diarize_ort.run_diarization_ort_cpu",
        return_value=[{"start": 0.0, "end": 1.0, "speaker": 0}],
    ) as cpu_mock:
        result = diarize_mod.run_diarization_dispatched(
            "/fake.wav",
            segmentation_model="/seg.onnx",
            embedding_model="/emb.onnx",
        )
    cuda_mock.assert_not_called()
    cpu_mock.assert_called_once()
    assert result[0]["speaker"] == 0


# ==================== 旧 run_diarization 入口兼容 (离线脚本仍在 import) ====================


def test_run_diarization_dispatched_delegates_to_run_diarization():
    """run_diarization_dispatched 必须调用模块级 run_diarization 符号.

    spikes/qwen3_mac_hw_accel/timing_hooks.py 通过 patch
    ``src.core.qwen3.diarize.run_diarization`` 采集 diarize 阶段耗时; 转调方向
    反了就会采集到零耗时。这里锁定 monkeypatch 能拦截 dispatched 调用。
    """
    from src.core.qwen3 import diarize as diarize_mod

    expected = [{"start": 0.0, "end": 1.5, "speaker": 0}]
    with patch.object(diarize_mod, "run_diarization", return_value=expected) as core:
        turns = diarize_mod.run_diarization_dispatched(
            "/fake.wav",
            segmentation_model="/seg.onnx",
            embedding_model="/emb.onnx",
            num_speakers=2,
            cluster_threshold=0.7,
            num_threads=4,
            provider="coreml",
            min_duration_on=0.2,
            min_duration_off=0.4,
            backend="ort_cpu",
            step_samples=32000,
            audio=None,
        )

    assert turns == expected
    core.assert_called_once_with(
        "/fake.wav",
        segmentation_model="/seg.onnx",
        embedding_model="/emb.onnx",
        num_speakers=2,
        cluster_threshold=0.7,
        num_threads=4,
        provider="coreml",
        min_duration_on=0.2,
        min_duration_off=0.4,
        audio=None,
        backend="ort_cpu",
        step_samples=32000,
    )


def test_diarize_module_imports_without_sherpa_onnx(tmp_path):
    """干净解释器里 import diarize 仍能拿到 run_diarization，且不拉起 sherpa_onnx."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from src.core.qwen3.diarize import run_diarization\n"
            "assert callable(run_diarization)\n"
            "loaded = [name for name in sys.modules if name.split('.')[0] == 'sherpa_onnx']\n"
            "assert not loaded, loaded\n",
        ],
        cwd=tmp_path,
        env={
            **{key: value for key, value in os.environ.items() if not key.startswith("FUNASR_")},
            "PYTHONPATH": str(project_root),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
