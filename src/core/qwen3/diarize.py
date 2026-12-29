"""Public Qwen3 speaker diarization entry points."""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.core.qwen3.audio_io import load_audio_mono_16k
from src.core.runtime import detect_runtime, normalize_diarize_backend

_load_audio_mono_16k = load_audio_mono_16k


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
    *,
    backend: Optional[str] = None,
    step_samples: Optional[int] = None,
) -> list[dict]:
    """Return sorted speaker turns using the explicit backend or the runtime choice.

    ``provider`` is retained for callers of the old API; ``backend`` now selects
    the execution recipe. ``audio`` optionally supplies decoded mono 16 kHz samples.
    """
    backend = normalize_diarize_backend(backend) or detect_runtime().recommend_diarize_backend()
    from src.core.qwen3.diarize_ort import run_diarization_ort_cpu, run_diarization_ort_cuda

    kwargs = dict(
        segmentation_model=segmentation_model,
        embedding_model=embedding_model,
        num_speakers=num_speakers,
        cluster_threshold=cluster_threshold,
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
    )
    if step_samples is not None:
        kwargs["step_samples"] = step_samples
    if audio is not None:
        kwargs["audio"] = audio
    if backend == "ort_cuda":
        return run_diarization_ort_cuda(audio_path, **kwargs)
    return run_diarization_ort_cpu(audio_path, num_threads=num_threads, **kwargs)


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
    """Delegate through the public hook used by offline and profiling callers."""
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
        **({"backend": backend} if backend is not None else {}),
        **({"step_samples": step_samples} if step_samples is not None else {}),
        **({"audio": audio} if audio is not None else {}),
    )
