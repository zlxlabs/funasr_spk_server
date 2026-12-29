"""Compare ORT CPU and CUDA against independently labeled podcast turns.

Run with the pyannote and TitaNet models installed:
``FUNASR_RUN_INTEGRATION=1 pytest -q -rs tests/integration/test_diarize_ort_parity.py``.
Select ``-k 'independent_golden and ort_cpu'`` to check just the CPU baseline.
"""
from __future__ import annotations

import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest


RUN_INTEGRATION = os.getenv("FUNASR_RUN_INTEGRATION") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="设置 FUNASR_RUN_INTEGRATION=1 启用 (依赖真模型 + ORT runtime, 慢)",
)


@pytest.fixture(scope="module")
def audio_path() -> Path:
    """Use the same 60-second audio for both recipes and the golden evaluation."""
    path = Path("tests/fixtures/audio/podcast_2speakers_60s.wav")
    if not path.exists():
        pytest.skip(f"audio fixture 缺失: {path}")
    return path


@pytest.fixture(scope="module")
def model_options() -> dict:
    from src.core.config import config

    qwen3 = config.qwen3
    if not all(Path(p).is_file() for p in (qwen3.segmentation_model, qwen3.embedding_model)):
        pytest.skip("diarize 模型未落地，见 scripts/download_qwen3_models.sh")
    return dict(
        segmentation_model=qwen3.segmentation_model,
        embedding_model=qwen3.embedding_model,
        cluster_threshold=qwen3.cluster_threshold,
    )


@pytest.fixture(scope="module")
def cpu_turns(audio_path, model_options):
    from src.core.config import config
    from src.core.qwen3.diarize_ort import run_diarization_ort_cpu

    return run_diarization_ort_cpu(str(audio_path), num_threads=config.qwen3.num_threads, **model_options)


@pytest.fixture(scope="module")
def require_cuda():
    """Skip CUDA cases only when this ORT build does not offer a CUDA provider."""
    import onnxruntime

    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        pytest.skip("CUDAExecutionProvider unavailable on this host")


@pytest.fixture(scope="module")
def cuda_turns(require_cuda, audio_path, model_options):
    from src.core.qwen3 import diarize_ort

    turns = diarize_ort.run_diarization_ort_cuda(str(audio_path), **model_options)
    for get_session, model_key in [
        (diarize_ort._get_pyannote_session, "segmentation_model"),
        (diarize_ort._get_titanet_session, "embedding_model"),
    ]:
        providers = get_session(model_options[model_key]).get_providers()
        assert providers[0] == "CUDAExecutionProvider", f"{model_key} did not run on CUDA: {providers}"
    return turns


@pytest.fixture(scope="module")
def golden_turns():
    path = Path("tests/fixtures/golden/podcast_2speakers_60s.golden.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        {"start": segment["start_time"], "end": segment["end_time"], "speaker": segment["speaker"]}
        for segment in data["segments"]
    ]


def _build_speaker_masks(turns: list[dict]) -> dict[int | str, np.ndarray]:
    """Project turns onto a 100 Hz grid for the 60-second fixture."""
    frames = 6001
    masks = {}
    for turn in turns:
        speaker = turn["speaker"]
        if speaker not in masks:
            masks[speaker] = np.zeros(frames, dtype=bool)
        start = max(0, int(turn["start"] * 100))
        end = min(frames, int(turn["end"] * 100))
        masks[speaker][start:end] = True
    return masks


def _aligned_mean_iou(reference, candidate):
    """Choose the best bijective mapping of the two speaker labels by mean IoU."""
    ref_masks = _build_speaker_masks(reference)
    pred_masks = _build_speaker_masks(candidate)
    assert len(ref_masks) == len(pred_masks) == 2, (list(ref_masks), list(pred_masks))
    assert all(mask.any() for mask in (*ref_masks.values(), *pred_masks.values()))
    return max(
        float(np.mean([(a & b).sum() / (a | b).sum() for a, b in zip(ref_masks.values(), aligned)]))
        for aligned in permutations(pred_masks.values())
    )


def test_ort_cuda_returns_nonempty_turn_list(cuda_turns):
    assert len(cuda_turns) > 0, "ort_cuda diarize 应该至少出几个 turn"


def test_ort_turn_schema_matches_on_both_devices(cpu_turns, cuda_turns):
    for recipe, turns in [("ort_cpu", cpu_turns), ("ort_cuda", cuda_turns)]:
        for turn in turns:
            assert {"start", "end", "speaker"} <= turn.keys(), recipe
            assert turn["end"] > turn["start"], f"{recipe} bad turn {turn}"
            assert isinstance(turn["speaker"], int), recipe


def test_speaker_count_parity(cpu_turns, cuda_turns):
    assert len({t["speaker"] for t in cpu_turns}) == len({t["speaker"] for t in cuda_turns}) == 2


def test_total_speech_time_within_15pct(cpu_turns, cuda_turns):
    cpu_total = sum(t["end"] - t["start"] for t in cpu_turns)
    cuda_total = sum(t["end"] - t["start"] for t in cuda_turns)
    assert cpu_total > 0, "ort_cpu baseline is silent"
    rel_diff = abs(cpu_total - cuda_total) / cpu_total
    assert rel_diff < 0.15, f"total speech time differs by {rel_diff:.1%}: {cpu_total=:.1f}s {cuda_total=:.1f}s"


def test_per_speaker_iou_above_threshold(cpu_turns, cuda_turns):
    mean_iou = _aligned_mean_iou(cpu_turns, cuda_turns)
    assert mean_iou >= 0.95, f"device parity {mean_iou=:.3f}"


@pytest.mark.parametrize("turns_fixture", ["cpu_turns", "cuda_turns"], ids=["ort_cpu", "ort_cuda"])
def test_independent_golden_mean_iou(request, golden_turns, turns_fixture):
    mean_iou = _aligned_mean_iou(golden_turns, request.getfixturevalue(turns_fixture))
    assert mean_iou >= 0.65, f"independent baseline {turns_fixture}: {mean_iou=:.3f}"


@pytest.mark.parametrize("backend", ["ort_cpu", "ort_cuda"])
def test_diarize_dispatched_routes_consistently(request, audio_path, model_options, backend):
    from src.core.config import config
    from src.core.qwen3.diarize import run_diarization_dispatched

    if backend == "ort_cuda":
        request.getfixturevalue("require_cuda")
    out = run_diarization_dispatched(
        str(audio_path), backend=backend, num_threads=config.qwen3.num_threads, **model_options,
    )
    assert isinstance(out, list) and out
    for turn in out:
        assert {"start", "end", "speaker"} <= turn.keys()
