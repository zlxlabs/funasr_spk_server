"""TitaNet window cap and per-segment cluster merge fault tolerance."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.core.qwen3 import diarize_ort
from src.core.qwen3_transcriber import build_embedding_extractor_fn

SR = 16000


@pytest.fixture
def cpu_extractor(monkeypatch):
    """Record the actual sample spans handed to TitaNet by the production extractor."""
    from src.core.runtime import CpuRuntime

    monkeypatch.setattr("src.core.runtime.detect_runtime", CpuRuntime)
    session = object()
    monkeypatch.setattr(diarize_ort, "_get_titanet_session", lambda *a, **k: session)

    def build(embeddings=None):
        audio = np.zeros(SR * 400, dtype=np.float32)
        spans = []

        def compute(samples, actual_session):
            assert actual_session is session
            start = (samples.ctypes.data - audio.ctypes.data) // audio.itemsize
            spans.append((start, start + len(samples)))
            return np.array([1.0, 0.0]) if embeddings is None else next(embeddings)

        monkeypatch.setattr(diarize_ort, "compute_titanet_embedding", compute)
        extractor = build_embedding_extractor_fn(SimpleNamespace(embedding_model="titanet.onnx"))
        return extractor, audio, spans

    return build


class TestCapExtractorFn:
    def test_model_never_receives_its_hard_frame_limit(self, cpu_extractor):
        fn, audio, spans = cpu_extractor()
        assert fn(audio, 0.0, 122.88) is not None
        assert len(spans) == 2
        assert all(end - start < 122.88 * SR for start, end in spans)

    def test_short_segment_passthrough(self, cpu_extractor):
        fn, audio, spans = cpu_extractor()
        assert fn(audio, 3.0, 100.0) is not None
        assert spans == [(3 * SR, 100 * SR)]

    def test_long_segment_every_raw_call_below_cap(self, cpu_extractor):
        fn, audio, spans = cpu_extractor()
        fn(audio, 10.0, 370.0)
        assert len(spans) >= 3
        assert all(end - start <= 120 * SR for start, end in spans)

    def test_long_segment_windows_cover_full_span(self, cpu_extractor):
        fn, audio, spans = cpu_extractor()
        fn(audio, 0.0, 250.0)
        assert spans[0][0] == 0
        assert spans[-1][1] == 250 * SR
        for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
            assert next_start == prev_end

    def test_long_segment_result_is_l2_normalized_mean(self, cpu_extractor):
        fn, audio, _ = cpu_extractor(iter([np.array([1.0, 0.0]), np.array([0.0, 1.0])]))
        out = fn(audio, 0.0, 240.0)
        expected = np.array([0.5, 0.5]) / np.linalg.norm([0.5, 0.5])
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_invalid_window_skipped(self, cpu_extractor):
        fn, audio, _ = cpu_extractor(iter([np.array([1.0, 0.0]), np.array([np.nan, np.nan])]))
        np.testing.assert_allclose(fn(audio, 0.0, 240.0), np.array([1.0, 0.0]), rtol=1e-6)

    def test_all_invalid_windows_return_none(self, cpu_extractor):
        fn, audio, _ = cpu_extractor(iter([np.array([np.nan, np.nan])] * 2))
        assert fn(audio, 0.0, 240.0) is None

    def test_end_clamped_to_audio_length_before_windowing(self, cpu_extractor):
        fn, audio, spans = cpu_extractor()
        fn(audio[:SR * 100], 0.0, 300.0)
        assert spans == [(0, 100 * SR)]


class TestBuildEmbeddingExtractorFnWiring:
    def test_long_request_never_reaches_titanet_above_cap(self, cpu_extractor):
        fn, audio, spans = cpu_extractor()
        assert fn(audio, 0.0, 360.0) is not None
        assert spans == [(0, 120 * SR), (120 * SR, 240 * SR), (240 * SR, 360 * SR)]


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
