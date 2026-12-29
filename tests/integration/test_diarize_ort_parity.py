"""Compare ORT CPU and CUDA diarization on the same podcast fixture.

Run with FUNASR_RUN_INTEGRATION=1 and the downloaded diarization models.
On a CUDA host the test also checks that both ORT sessions loaded the CUDA EP;
on other hosts it exercises the CUDA dispatch route with its existing ORT provider fallback.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest


RUN_INTEGRATION = os.getenv("FUNASR_RUN_INTEGRATION") == "1"

pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="设置 FUNASR_RUN_INTEGRATION=1 启用 (依赖真模型 + ORT runtime, 慢)",
)


def _diarize_models_ready() -> bool:
    """Check that the Pyannote and TitaNet artifacts are installed."""
    from src.core.config import config

    return Path(config.qwen3.segmentation_model).exists() and Path(
        config.qwen3.embedding_model
    ).exists()


def _build_speaker_masks(
    turns: list[dict], total_seconds: float, frame_rate_hz: float = 100.0
) -> dict[int, np.ndarray]:
    """Convert turns to one boolean mask per speaker on a common time grid."""
    T = int(total_seconds * frame_rate_hz) + 1
    masks: dict[int, np.ndarray] = {}
    for t in turns:
        spk = int(t["speaker"])
        if spk not in masks:
            masks[spk] = np.zeros(T, dtype=bool)
        s = max(0, int(t["start"] * frame_rate_hz))
        e = min(T, int(t["end"] * frame_rate_hz))
        masks[spk][s:e] = True
    return masks


def _best_speaker_alignment(
    cpu_masks: dict[int, np.ndarray], cuda_masks: dict[int, np.ndarray]
) -> dict[int, int]:
    """Greedily match CPU speaker IDs to CUDA IDs by maximum IoU."""
    pairs: dict[int, int] = {}
    used_cuda: set[int] = set()
    for cpu_id, cpu_mask in cpu_masks.items():
        best_iou = -1.0
        best_cuda_id = None
        for cuda_id, cuda_mask in cuda_masks.items():
            if cuda_id in used_cuda:
                continue
            inter = (cpu_mask & cuda_mask).sum()
            union = (cpu_mask | cuda_mask).sum()
            if union == 0:
                continue
            iou = inter / union
            if iou > best_iou:
                best_iou = iou
                best_cuda_id = cuda_id
        if best_cuda_id is not None:
            pairs[cpu_id] = best_cuda_id
            used_cuda.add(best_cuda_id)
    return pairs


@pytest.fixture(scope="module")
def audio_path() -> Path:
    """60-second, two-speaker podcast fixture."""
    p = Path("tests/fixtures/audio/podcast_2speakers_60s.wav")
    if not p.exists():
        pytest.skip(f"audio fixture 缺失: {p}")
    return p


@pytest.fixture(scope="module")
def cpu_turns(audio_path: Path) -> list[dict]:
    if not _diarize_models_ready():
        pytest.skip("diarize 模型未落地, 见 scripts/download_qwen3_models.sh")
    from src.core.config import config
    from src.core.qwen3.diarize_ort import run_diarization_ort_cpu

    return run_diarization_ort_cpu(
        str(audio_path),
        segmentation_model=config.qwen3.segmentation_model,
        embedding_model=config.qwen3.embedding_model,
        num_speakers=None,
        cluster_threshold=config.qwen3.cluster_threshold,
        num_threads=config.qwen3.num_threads,
    )


@pytest.fixture(scope="module")
def cuda_turns(audio_path: Path) -> list[dict]:
    if not _diarize_models_ready():
        pytest.skip("diarize 模型未落地")
    import onnxruntime
    from src.core.config import config
    from src.core.qwen3 import diarize_ort

    diarize_ort.reset_session_cache()
    turns = diarize_ort.run_diarization_ort_cuda(
        str(audio_path),
        segmentation_model=config.qwen3.segmentation_model,
        embedding_model=config.qwen3.embedding_model,
        num_speakers=None,
        cluster_threshold=config.qwen3.cluster_threshold,
    )
    if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
        # Read the same cached sessions that produced cuda_turns, not just the advertised EPs.
        assert "CUDAExecutionProvider" in diarize_ort._get_pyannote_session(
            config.qwen3.segmentation_model,
        ).get_providers()
        assert "CUDAExecutionProvider" in diarize_ort._get_titanet_session(
            config.qwen3.embedding_model,
        ).get_providers()
    return turns


def test_ort_cuda_returns_nonempty_turn_list(cuda_turns):
    assert len(cuda_turns) > 0, "ort_cuda diarize 应该至少出几个 turn"


def test_ort_cuda_turn_schema_matches_ort_cpu(cuda_turns, cpu_turns):
    for src_name, turns in [("ort_cuda", cuda_turns), ("ort_cpu", cpu_turns)]:
        for t in turns:
            assert "start" in t and "end" in t and "speaker" in t, src_name
            assert isinstance(t["start"], float) and isinstance(t["end"], float), src_name
            assert t["end"] > t["start"], f"{src_name} bad turn {t}"
            assert isinstance(t["speaker"], int), src_name


def test_ort_turns_are_bounded_and_cover_two_speakers(cpu_turns, cuda_turns, audio_path):
    """真实推理的独立基线: 边界合法、非空、双人 fixture 至少 2 人且覆盖非平凡语音."""
    import soundfile as sf

    duration = float(sf.info(str(audio_path)).duration)
    assert duration > 0, f"audio fixture 时长异常: {duration}"
    # 帧→秒映射带 0.5*receptive_field 偏移 (~0.02s), 末尾帧允许一个偏移量越界.
    bound_tolerance = 0.05
    for src_name, turns in [("ort_cpu", cpu_turns), ("ort_cuda", cuda_turns)]:
        assert len(turns) > 0, f"{src_name} 必须产出非空 turn 列表"
        for t in turns:
            assert 0.0 <= t["start"] < t["end"], f"{src_name} bad turn {t}"
            assert t["end"] <= duration + bound_tolerance, (
                f"{src_name} turn 越界 {t} duration={duration}"
            )
        speakers = {t["speaker"] for t in turns}
        assert len(speakers) >= 2, (
            f"{src_name} 双人 fixture 应识别 >=2 说话人, got {sorted(speakers)}"
        )
        masks = _build_speaker_masks(turns, duration)
        covered = np.zeros(int(duration * 100.0) + 1, dtype=bool)
        for mask in masks.values():
            covered |= mask
        coverage = float(covered.mean())
        assert coverage >= 0.15, f"{src_name} 语音覆盖率过低: {coverage:.2%}"


def test_speaker_count_parity(cuda_turns, cpu_turns):
    n_cpu = len({t["speaker"] for t in cpu_turns})
    n_cuda = len({t["speaker"] for t in cuda_turns})
    assert n_cpu == n_cuda, f"speaker count mismatch: CPU={n_cpu}, CUDA={n_cuda}"


def test_total_speech_time_within_15pct(cuda_turns, cpu_turns):
    cpu_total = sum(t["end"] - t["start"] for t in cpu_turns)
    cuda_total = sum(t["end"] - t["start"] for t in cuda_turns)
    if cpu_total == 0:
        pytest.skip("CPU baseline 全 silence, 无法比对")
    rel_diff = abs(cpu_total - cuda_total) / cpu_total
    assert rel_diff < 0.15, (
        f"speech duration differs by {rel_diff:.1%}: CPU={cpu_total:.1f}s, CUDA={cuda_total:.1f}s"
    )


def test_per_speaker_iou_above_threshold(cuda_turns, cpu_turns):
    total_dur = 60.0
    cpu_masks = _build_speaker_masks(cpu_turns, total_dur)
    cuda_masks = _build_speaker_masks(cuda_turns, total_dur)
    if not cpu_masks or not cuda_masks:
        pytest.skip("缺方音频活动")
    pairs = _best_speaker_alignment(cpu_masks, cuda_masks)
    ious: list[float] = []
    for cpu_id, cuda_id in pairs.items():
        inter = (cpu_masks[cpu_id] & cuda_masks[cuda_id]).sum()
        union = (cpu_masks[cpu_id] | cuda_masks[cuda_id]).sum()
        if union > 0:
            ious.append(inter / union)
    assert ious, "没有任何 speaker 能配对"
    mean_iou = float(np.mean(ious))
    assert mean_iou >= 0.95, (
        f"per-speaker IoU 太低 mean={mean_iou:.2f} pairs={pairs} ious={ious}"
    )


def test_diarize_dispatched_routes_consistently(audio_path):
    from src.core.config import config
    from src.core.qwen3.diarize import run_diarization_dispatched

    if not _diarize_models_ready():
        pytest.skip("fixture 或模型缺失")

    for backend in ("ort_cpu", "ort_cuda"):
        turns = run_diarization_dispatched(
            str(audio_path),
            segmentation_model=config.qwen3.segmentation_model,
            embedding_model=config.qwen3.embedding_model,
            cluster_threshold=config.qwen3.cluster_threshold,
            num_threads=config.qwen3.num_threads,
            backend=backend,
        )
        assert isinstance(turns, list) and turns
        for t in turns:
            assert {"start", "end", "speaker"} <= set(t.keys())
