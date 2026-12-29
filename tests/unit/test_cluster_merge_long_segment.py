"""
cluster_merge embedding extractor 122.88s 段长崩溃修复 (2026-06-10).

TitaNet ONNX 导出图的 Where mask 维硬编码 12288 帧 (x10ms hop = 122.88s),
>=123s 的单段输入直接 RuntimeError (sherpa wrapper 与 ORT 直跑同边界).
两层修复:
- A: The ORT extractor windows long turns before inference, averages their
  embeddings, and L2-normalizes the result.
- B (兜底): build_centroids per-段容错 — 单段 embedding 失败跳过该段,
  不再让整层 cluster_merge 因一段阵亡

交接文档: docs/开发/2026-06-10-cluster_merge-extractor-122s崩溃-新session-prompt.md
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.qwen3 import diarize_ort

SR = 16000
MAX_EXTRACTOR_SEGMENT_SEC = 120.0


def _build_cpu_extractor(monkeypatch, compute):
    """Leave windowing intact; stub session loading and model inference only."""
    monkeypatch.setattr(diarize_ort, "_get_titanet_session", lambda *args, **kwargs: object())
    monkeypatch.setattr(diarize_ort, "compute_titanet_embedding", compute)
    return diarize_ort.build_ort_cpu_embedding_extractor_fn("/fake/titanet.onnx")


def _make_waveform_recorder():
    """Record the absolute bounds of slices from an audio sample-index ramp."""
    calls = []

    def compute(samples, _session):
        calls.append((samples[0] / SR, (samples[0] + len(samples)) / SR))
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    return compute, calls


class TestCapExtractorFn:
    """Exercise segment bounds through the actual ORT extractor."""

    def test_cap_constant_below_model_limit(self) -> None:
        defaults = inspect.signature(diarize_ort.build_ort_cpu_embedding_extractor_fn).parameters
        assert defaults["max_segment_sec"].default < 122.88

    def test_short_segment_passthrough(self, monkeypatch) -> None:
        """<= 上限的段原样透传 raw, 只调一次, span 不变。"""
        compute, calls = _make_waveform_recorder()
        audio = np.arange(SR * 130, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, compute)
        out = fn(audio, 3.0, 100.0)
        assert calls == [(3.0, 100.0)]
        assert out is not None

    def test_long_segment_every_raw_call_below_cap(self, monkeypatch) -> None:
        """>上限的段切窗后, 底层每次调用跨度 <= 上限。"""
        compute, calls = _make_waveform_recorder()
        audio = np.arange(SR * 400, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, compute)
        fn(audio, 10.0, 370.0)  # 360s 段
        assert len(calls) >= 3
        for start, end in calls:
            assert end - start <= MAX_EXTRACTOR_SEGMENT_SEC + 1e-6, (
                f"底层调用 [{start:.2f},{end:.2f}] 超过上限 {MAX_EXTRACTOR_SEGMENT_SEC}s"
            )

    def test_long_segment_windows_cover_full_span(self, monkeypatch) -> None:
        """切出的窗连续覆盖整段 (无缝隙无重叠), 不丢音频信息."""
        compute, calls = _make_waveform_recorder()
        audio = np.arange(SR * 300, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, compute)
        fn(audio, 0.0, 250.0)
        calls_sorted = sorted(calls)
        assert calls_sorted[0][0] == pytest.approx(0.0)
        assert calls_sorted[-1][1] == pytest.approx(250.0)
        for (_, prev_end), (next_start, _) in zip(calls_sorted, calls_sorted[1:]):
            assert next_start == pytest.approx(prev_end)

    def test_long_segment_result_is_l2_normalized_mean(self, monkeypatch) -> None:
        """多窗 embedding 平均后 L2 归一化."""
        embs = iter([
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        ])

        audio = np.zeros(SR * 250, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, lambda *_: next(embs))
        out = fn(audio, 0.0, 240.0)  # 240s → 正好 2 窗
        expected = np.array([0.5, 0.5]) / np.linalg.norm([0.5, 0.5])
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_invalid_window_is_skipped(self, monkeypatch) -> None:
        """Ignore an invalid model output and average only usable windows."""
        results = iter([np.array([1.0, 0.0], dtype=np.float32), np.full(2, np.nan)])
        audio = np.zeros(SR * 250, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, lambda *_: next(results))
        out = fn(audio, 0.0, 240.0)
        np.testing.assert_allclose(out, np.array([1.0, 0.0]), rtol=1e-6)

    def test_all_invalid_windows_return_none(self, monkeypatch) -> None:
        audio = np.zeros(SR * 250, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, lambda *_: np.full(2, np.nan))
        assert fn(audio, 0.0, 240.0) is None

    def test_end_clamped_to_audio_length_before_windowing(self, monkeypatch) -> None:
        """end 超过音频实际长度先 clamp 再判窗。"""
        compute, calls = _make_waveform_recorder()
        audio = np.arange(SR * 100, dtype=np.float32)
        fn = _build_cpu_extractor(monkeypatch, compute)
        fn(audio, 0.0, 300.0)
        assert calls == [(0.0, 100.0)]


class TestBuildEmbeddingExtractorFnWiring:
    """方案 A 接线: build_embedding_extractor_fn 返回的 callable 已带段长上限."""

    def test_long_request_never_reaches_ort_above_cap(self, monkeypatch) -> None:
        from src.core.qwen3_transcriber import build_embedding_extractor_fn
        from src.core.runtime import CpuRuntime

        waveform_lens = []

        def compute(samples, _session):
            waveform_lens.append(len(samples))
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

        monkeypatch.setattr("src.core.runtime.detect_runtime", lambda: CpuRuntime())
        monkeypatch.setattr(diarize_ort, "_get_titanet_session", lambda *args, **kwargs: object())
        monkeypatch.setattr(diarize_ort, "compute_titanet_embedding", compute)
        fn = build_embedding_extractor_fn(SimpleNamespace(embedding_model="/fake/titanet.onnx"))
        audio = np.zeros(SR * 400, dtype=np.float32)
        out = fn(audio, 0.0, 360.0)
        assert out is not None
        assert len(waveform_lens) >= 3
        max_samples = int(MAX_EXTRACTOR_SEGMENT_SEC * SR)
        for n in waveform_lens:
            assert n <= max_samples, f"TitaNet received {n} samples (> {max_samples})"


class TestBuildCentroidsFaultTolerance:
    """方案 B: build_centroids 单段 embedding 失败跳过该段, 不炸整层."""

    def test_single_segment_failure_skipped(self) -> None:
        """3 段中 1 段抛 RuntimeError → centroid 用剩余 2 段算, 不抛."""
        from src.core.qwen3.cluster_merge import build_centroids

        def raw_fn(audio_16k, start, end):
            if start == 10.0:
                raise RuntimeError("BroadcastIterator::Init 12288 by 23313")
            return np.array([1.0, 0.0], dtype=np.float32)

        segs = {
            "0": [
                {"start": 0.0, "end": 5.0},
                {"start": 10.0, "end": 200.0},  # 这段崩
                {"start": 300.0, "end": 305.0},
            ],
        }
        audio = np.zeros(SR * 400, dtype=np.float32)
        centroids = build_centroids(raw_fn, audio, segs)
        assert "0" in centroids
        np.testing.assert_allclose(centroids["0"], np.array([1.0, 0.0]), rtol=1e-6)

    def test_all_segments_fail_speaker_skipped_without_raise(self) -> None:
        """某 speaker 所有段都失败 → 该 speaker 无 centroid, 其他 speaker 正常."""
        from src.core.qwen3.cluster_merge import build_centroids

        def raw_fn(audio_16k, start, end):
            if end - start > 100.0:
                raise RuntimeError("boom")
            return np.array([0.0, 1.0], dtype=np.float32)

        segs = {
            "0": [{"start": 0.0, "end": 150.0}],  # 全崩
            "1": [{"start": 200.0, "end": 210.0}],
        }
        audio = np.zeros(SR * 300, dtype=np.float32)
        centroids = build_centroids(raw_fn, audio, segs)
        assert "0" not in centroids
        assert "1" in centroids
