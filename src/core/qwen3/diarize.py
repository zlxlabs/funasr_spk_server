"""Route offline speaker diarization through ONNX Runtime."""
from __future__ import annotations

from typing import Optional

import numpy as np

# Keep the audio loader alias used by the offline tooling and diarization pipeline.
from src.core.qwen3.audio_io import load_audio_mono_16k as _load_audio_mono_16k
from src.core.runtime import detect_runtime, normalize_diarize_backend


def run_diarization(
    audio_path: str,
    segmentation_model: str,
    embedding_model: str,
    num_speakers: Optional[int] = None,
    cluster_threshold: float = 0.9,
    num_threads: int = 8,
    provider: str = "cpu",
    min_duration_on: float = 0.3,
    min_duration_off: float = 0.5,
    audio: Optional[np.ndarray] = None,
    backend: Optional[str] = None,
    step_samples: Optional[int] = None,
) -> list[dict]:
    """Return turns as {start: float, end: float, speaker: int} dictionaries.

    A concrete backend overrides process config/runtime selection. ``provider``
    remains in the signature for compatibility; the backend selects the ORT provider.
    This is the single diarization implementation: legacy offline callers import
    :func:`run_diarization`, while :func:`run_diarization_dispatched` delegates here
    so tooling that monkeypatches ``diarize.run_diarization`` (timing hooks) sees
    the real work.
    """
    backend = normalize_diarize_backend(backend) or detect_runtime().recommend_diarize_backend()
    from src.core.qwen3.diarize_ort import run_diarization_ort_cpu, run_diarization_ort_cuda

    kwargs = {
        "segmentation_model": segmentation_model,
        "embedding_model": embedding_model,
        "num_speakers": num_speakers,
        "cluster_threshold": cluster_threshold,
        "min_duration_on": min_duration_on,
        "min_duration_off": min_duration_off,
    }
    if step_samples is not None:
        kwargs["step_samples"] = step_samples
    if audio is not None:
        kwargs["audio"] = audio

    if backend == "ort_cpu":
        return run_diarization_ort_cpu(audio_path, num_threads=num_threads, **kwargs)
    if backend == "ort_cuda":
        return run_diarization_ort_cuda(audio_path, **kwargs)
    raise ValueError(f"Unsupported resolved diarization backend: {backend!r}")


def run_diarization_dispatched(
    audio_path: str,
    segmentation_model: str,
    embedding_model: str,
    num_speakers: Optional[int] = None,
    cluster_threshold: float = 0.9,
    num_threads: int = 8,
    provider: str = "cpu",
    min_duration_on: float = 0.3,
    min_duration_off: float = 0.5,
    backend: Optional[str] = None,
    step_samples: Optional[int] = None,
    audio: Optional[np.ndarray] = None,
) -> list[dict]:
    """Compatibility wrapper that delegates to :func:`run_diarization`.

    Looks up the module-level ``run_diarization`` symbol at call time so hooks that
    monkeypatch it intercept dispatched calls from the transcriber.
    """
    return run_diarization(
        audio_path,
        segmentation_model=segmentation_model,
        embedding_model=embedding_model,
        num_speakers=num_speakers,
        cluster_threshold=cluster_threshold,
        num_threads=num_threads,
        provider=provider,
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
        audio=audio,
        backend=backend,
        step_samples=step_samples,
    )
