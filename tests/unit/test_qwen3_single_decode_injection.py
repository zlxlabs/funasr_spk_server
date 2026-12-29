"""单次解码注入、TitaNet session 去重与 cluster_merge 并发边界。"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.core.qwen3.asr import ASRResult
from src.core.qwen3.audio_io import DecodedAudio
from src.core.qwen3.diarize import run_diarization_dispatched
from src.core.qwen3.diarize_ort import (
    _get_cached_ort_session,
    build_ort_cpu_embedding_extractor_fn,
    build_ort_cuda_embedding_extractor_fn,
    reset_session_cache,
    run_diarization_ort_cpu,
    run_diarization_ort_cuda,
)
from src.core.qwen3_transcriber import (
    Qwen3DiarizeTranscriber,
    apply_cluster_centroid_merge_to_turns,
)
from src.models.schemas import TranscribeOptions


@pytest.fixture(autouse=True)
def _clean_session_cache():
    reset_session_cache()
    yield
    reset_session_cache()


def _asr_result(backend: str) -> ASRResult:
    return ASRResult(
        text="hello", items=[], chunks=[], duration=1.0, elapsed=0.1,
        rtf=0.1, peak_rss_mb=1.0, rss_delta_mb=0.0, backend=backend,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["mlx", "vllm"])
async def test_full_pipeline_decodes_once_and_reuses_same_samples(backend, monkeypatch):
    """ASR + diarize + cluster_merge + 进程内 word_align 共享同一数组。"""
    import src.core.qwen3_transcriber as tx_mod

    samples = np.linspace(-0.2, 0.2, 16000, dtype=np.float32)
    legacy_samples = np.zeros(16000, dtype=np.float32)
    calls = {"decode": 0, "legacy": 0}
    seen = {}

    def fake_decode(path):
        calls["decode"] += 1
        return DecodedAudio(samples=samples, source_path=path)

    def forbidden_legacy_load(path):
        calls["legacy"] += 1
        return legacy_samples, 16000

    def fake_asr(_path, _engine, **kwargs):
        seen["asr"] = kwargs.get("audio")
        return _asr_result(backend)

    def fake_diarize(_path, **kwargs):
        seen["diarize"] = kwargs.get("audio")
        return [{"start": 0.0, "end": 1.0, "speaker": 0}]

    def fake_cluster(turns, _extractor, audio_16k, **_kwargs):
        seen["cluster"] = audio_16k
        return list(turns), []

    aligner = MagicMock(is_cuda=False, effective_provider="cpu")

    def fake_align(audio, _chunks, language):
        seen["word_align"] = audio
        return [], {"total_windows": 0, "failed_windows": 0, "total_words": 0}

    aligner.align_chunks.side_effect = fake_align
    monkeypatch.setattr(tx_mod, "decode_audio_16k", fake_decode)
    monkeypatch.setattr(tx_mod, "_load_audio_mono_16k", forbidden_legacy_load)
    monkeypatch.setattr(tx_mod, f"run_asr_{backend}", fake_asr)
    monkeypatch.setattr(tx_mod, "run_diarization_dispatched", fake_diarize)
    monkeypatch.setattr(tx_mod, "apply_cluster_centroid_merge", fake_cluster)
    monkeypatch.setattr(tx_mod, "calculate_file_hash", AsyncMock(return_value="hash"))
    monkeypatch.setattr(
        "src.core.runtime.detect_runtime",
        lambda: SimpleNamespace(recommend_diarize_backend=lambda: "ort_cpu"),
    )

    tx = Qwen3DiarizeTranscriber(
        asr_model_dir="/fake/asr", segmentation_model="/fake/seg",
        embedding_model="/fake/emb", asr_backend=backend,
        cluster_merge_enabled=True, silence_align_enabled=False,
        short_segment_guard_enabled=False, word_align_provider="cpu",
        word_align_sidecar_enabled=False, word_align_preflight_enabled=False,
    )
    monkeypatch.setattr(tx, "_ensure_engine", lambda: object())
    extractor = lambda *args: None
    extractor._qwen3_ort_extractor = True
    monkeypatch.setattr(tx, "_ensure_embedding_extractor_fn", lambda: extractor)
    monkeypatch.setattr(tx, "_ensure_word_aligner", lambda: aligner)
    try:
        await tx.transcribe(
            "/fake/audio.wav", "single-decode",
            options=TranscribeOptions(diarize=True, word_align=True),
        )
    finally:
        if tx._mlx_exec is not None:
            tx._mlx_exec.run_and_close(None)

    assert calls == {"decode": 1, "legacy": 0}
    assert set(seen) == {"asr", "diarize", "cluster", "word_align"}
    assert all(audio is samples for audio in seen.values())


def test_run_asr_mlx_injected_audio_skips_loader(monkeypatch):
    import src.core.qwen3.asr_mlx as asr_mod

    samples = np.zeros(16000, dtype=np.float32)
    seen = []
    engine = SimpleNamespace(
        chunk_sec=30.0, batch_size=1, model_id="fake", model_revision="rev", tokenizer=None,
    )
    monkeypatch.setattr(
        asr_mod, "load_audio_mono_16k",
        lambda _path: (_ for _ in ()).throw(AssertionError("unexpected reload")),
    )
    monkeypatch.setattr(
        asr_mod, "_build_prompt_embeddings",
        lambda _engine, wave, _language, _context: seen.append(wave) or np.zeros((1, 1)),
    )
    monkeypatch.setattr(asr_mod, "_decode_one_batch", lambda *_args: [([1], "eos")])
    monkeypatch.setattr(asr_mod, "_parse_chunk_output", lambda *_args: ("ok", "Chinese"))

    result = asr_mod.run_asr_mlx("/fake/audio.wav", engine, audio=samples)
    assert result.duration == 1.0
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], samples)


def test_run_asr_vllm_injected_audio_skips_loader(monkeypatch):
    import src.core.qwen3.asr_vllm as asr_mod

    samples = np.zeros(16000, dtype=np.float32)

    class Engine:
        chunk_sec = 30.0
        endpoint = "chat"
        model_id = "fake"
        max_concurrency = 1

        async def transcribe_chunks_async(self, chunks, **_kwargs):
            assert len(chunks) == 1
            np.testing.assert_array_equal(chunks[0][0], samples)
            return ["ok"]

    monkeypatch.setattr(
        asr_mod, "load_audio_mono_16k",
        lambda _path: (_ for _ in ()).throw(AssertionError("unexpected reload")),
    )
    result = asr_mod.run_asr_vllm("/fake/audio.wav", Engine(), audio=samples)
    assert result.text == "ok"
    assert result.duration == 1.0


def test_ort_cpu_dispatched_injected_audio_skips_loader(monkeypatch):
    import src.core.qwen3.diarize as diarize_mod
    import src.core.qwen3.diarize_ort as ort_mod

    samples = np.zeros(16000, dtype=np.float32)
    seen = []
    monkeypatch.setattr(ort_mod, "_get_pyannote_session", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(ort_mod, "_get_titanet_session", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        ort_mod, "run_segmentation_chunks",
        lambda audio, *_args, **_kwargs: seen.append(audio) or ([], []),
    )
    monkeypatch.setattr(
        diarize_mod, "_load_audio_mono_16k",
        lambda _path: (_ for _ in ()).throw(AssertionError("unexpected reload")),
    )
    assert run_diarization_dispatched("/fake/audio.wav", "seg", "emb", backend="ort_cpu", audio=samples) == []
    assert len(seen) == 1 and seen[0] is samples


def test_ort_diarize_injected_audio_skips_loader(monkeypatch):
    import src.core.qwen3.diarize as diarize_mod
    import src.core.qwen3.diarize_ort as ort_mod

    samples = np.zeros(16000, dtype=np.float32)
    seen = []
    monkeypatch.setattr(ort_mod, "_get_pyannote_session", lambda *_args, **_kwargs: MagicMock())
    monkeypatch.setattr(ort_mod, "_get_titanet_session", lambda *_args, **_kwargs: MagicMock())
    monkeypatch.setattr(
        ort_mod, "run_segmentation_chunks",
        lambda audio, *_args, **_kwargs: seen.append(audio) or ([], []),
    )
    monkeypatch.setattr(
        diarize_mod, "_load_audio_mono_16k",
        lambda _path: (_ for _ in ()).throw(AssertionError("unexpected reload")),
    )
    assert run_diarization_ort_cuda("/fake/audio.wav", "seg", "emb", audio=samples) == []
    assert seen == [samples]


@pytest.mark.parametrize("backend,num_threads", [("ort_cpu", 1), ("ort_cpu", 4), ("ort_cuda", None)])
def test_diarize_and_cluster_extractor_share_titanet_session(monkeypatch, backend, num_threads):
    import onnxruntime
    import src.core.qwen3.diarize_ort as ort_mod

    constructed = []
    session = MagicMock(name="shared-titanet")

    def fake_init(*args, **kwargs):
        constructed.append((args, kwargs))
        return session

    extractor_sessions = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", fake_init)
    monkeypatch.setattr(
        ort_mod, "_build_ort_embedding_extractor_fn_from_session",
        lambda sess, max_segment_sec: extractor_sessions.append(sess) or (lambda *_args: None),
    )
    diarize_sessions = []
    monkeypatch.setattr(ort_mod, "_get_pyannote_session", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        ort_mod, "run_segmentation_chunks",
        lambda *_args, **_kwargs: ([], [np.ones((2, 1), dtype=np.int8)] * 2),
    )

    def capture_embed(_audio, _pairs, _ranges, emb_sess, *_args, **_kwargs):
        diarize_sessions.append(emb_sess)
        return [], []

    monkeypatch.setattr(ort_mod, "_extract_titanet_embeddings_ordered", capture_embed)
    kwargs = {"audio": np.zeros(16000, dtype=np.float32)}
    if backend == "ort_cpu":
        run_diarization_ort_cpu("/fake.wav", "seg.onnx", "/fake/emb.onnx", num_threads=num_threads, **kwargs)
        build_ort_cpu_embedding_extractor_fn("/fake/emb.onnx")
    else:
        run_diarization_ort_cuda("/fake.wav", "seg.onnx", "/fake/emb.onnx", **kwargs)
        build_ort_cuda_embedding_extractor_fn("/fake/emb.onnx")
    assert len(constructed) == 1
    assert diarize_sessions == [session]
    assert extractor_sessions == [session]


def test_cached_ort_session_concurrent_miss_builds_once(monkeypatch):
    import onnxruntime

    constructed = []
    construct_lock = threading.Lock()
    start = threading.Barrier(8)

    def fake_init(*_args, **_kwargs):
        with construct_lock:
            constructed.append(1)
        time.sleep(0.02)  # 放大 check-then-act 竞争窗口
        return object()

    monkeypatch.setattr(onnxruntime, "InferenceSession", fake_init)
    cache = {}

    def build():
        start.wait()
        return _get_cached_ort_session(
            cache, "/fake/emb.onnx", ["CPUExecutionProvider"], 1, 1, False,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        sessions = list(pool.map(lambda _i: build(), range(8)))
    assert len(constructed) == 1
    assert all(sess is sessions[0] for sess in sessions)


def _merge_cfg():
    return SimpleNamespace(
        cluster_merge_enabled=True, num_threads=2,
        cluster_merge_min_main_share=0.03, cluster_merge_relabel_threshold=0.55,
        cluster_merge_main_threshold=0.78, cluster_merge_dominant_share=0.6,
        cluster_merge_dominant_threshold=0.6,
    )


def test_cluster_merge_rejects_parallel_non_ort_extractor():
    turns = [{"speaker": 0, "start": 0.0, "end": 1.0}]
    with pytest.raises(ValueError, match="ORT"):
        apply_cluster_centroid_merge_to_turns(
            turns, "/fake/audio.wav", _merge_cfg(),
            extractor_fn=lambda *_args: None, max_workers=2,
            audio_16k=np.zeros(16000, dtype=np.float32),
        )


def test_cluster_merge_allows_marked_ort_extractor_in_parallel(monkeypatch):
    import src.core.qwen3_transcriber as tx_mod

    extractor = lambda *_args: None
    extractor._qwen3_ort_extractor = True
    seen = []
    monkeypatch.setattr(
        tx_mod, "apply_cluster_centroid_merge",
        lambda turns, _extractor, _audio, **kwargs: seen.append(kwargs["max_workers"]) or (turns, []),
    )
    turns = [{"speaker": 0, "start": 0.0, "end": 1.0}]
    out, _ = apply_cluster_centroid_merge_to_turns(
        turns, "/fake/audio.wav", _merge_cfg(), extractor_fn=extractor,
        max_workers=2, audio_16k=np.zeros(16000, dtype=np.float32),
    )
    assert out == turns
    assert seen == [2]
