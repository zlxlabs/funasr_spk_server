"""公开播客开场快速轮流自我介绍的说话人归属回归评测。

跑法（远端 CUDA 开发机，仓根目录）：
  # 先按 scripts/_remote_*.sh 的方式将 TensorRT/NVIDIA 库注入 LD_LIBRARY_PATH
  export FUNASR_PROFILE=cuda_prod
  venv/bin/python scripts/_remote_intro_turn_regression.py

脚本只下载公开音频到 tmp_long_audio/eval_set/，校验固定 sha256 后调用生产
Qwen3 管线（diarize=true、word_align=false）。评分和全量结果打印到 stdout，并写入
tmp_long_audio/eval_set/intro_turn_regression.json；任一样本失败即 exit 1。
当前主干预期两样本均失败，属已知缺陷 #51；本脚本用于后续修复的回归判定。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 时间窗来自公开音频的 MMS 词时间戳。音频不进仓；哈希变化必须显式更新窗口依据。
SAMPLES = {
    "next_token_013": {
        "filename": "next_token_013.m4a",
        "page_url": "https://www.xiaoyuzhoufm.com/episode/6b15ae988b841ef58e578cb6",
        "audio_url": "https://media.xyzcdn.net/6a9956fafbb9512fc83ddbb5/nqPiY7TetxpW6HlI1OIPdmUogOtD.m4a",
        "sha256": "2e5ab53750b35d3371073cd464c40684341b8f27da8a7b1fbca9b00d0bd2bd13",
        "duration_sec": 6627.1,
        "speaker_count": 4,
        "intros": {
            "杨帆": (150.202, 151.442),
            "向乔木": (151.662, 152.622),
            "归藏": (152.702, 153.442),
            "橘子": (153.542, 154.482),
        },
        "name_anchors": {
            "杨帆": (150.202, 151.442),
            "向乔木": (151.662, 152.622),
            "归藏": (152.702, 153.442),
            "橘子": (153.542, 154.482),
        },
        "constraints": [],
    },
    "laogong_ep60": {
        "filename": "laogong_ep60.m4a",
        "page_url": "https://www.xiaoyuzhoufm.com/episode/6b17aaf31cf81347ed87e10a",
        "audio_url": "https://media.xyzcdn.net/687880525e709bbd20a63027/npqcsCtY-WMKtspDew_ZhPFpAZT3.m4a",
        "sha256": "51cf318d95cd13c015c18f91eac871ca1efd9e8e69b2c2c13165cb912ad31953",
        "duration_sec": 3533.3,
        "speaker_count": 4,
        "intros": {
            "菊仔": (7.920, 10.240),
            "田鱼": (14.420, 21.160),
            "秋秋": (22.580, 25.920),
            "希拉里": (29.559, 37.859),
        },
        "name_anchors": {
            "菊仔": (9.600, 10.040),
            "田鱼": (20.760, 21.160),
            "秋秋": (25.040, 25.340),
            "希拉里": (37.179, 37.859),
        },
        "constraints": [
            {
                "check": "cheer_same_as_juzai",
                "name": "我是我老公的啦啦队",
                "window": (10.440, 12.400),
                "same_as": "菊仔",
            },
            {
                "check": "hillary_greeting_same_as_name",
                "name": "希拉里开场大家好",
                "window": (29.559, 30.219),
                "same_as": "希拉里",
            },
        ],
    },
}


def _describe_window(segments: list[dict], name: str, window: tuple[float, float]) -> dict:
    """累计各说话人与窗口的真实重叠时长，最大者为主说话人。"""
    lo, hi = window
    overlaps: dict[str, float] = {}
    for row in segments:
        overlap = max(0.0, min(hi, float(row["end"])) - max(lo, float(row["start"])))
        if overlap > 0:
            speaker = str(row["speaker"])
            overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap
    duration = sum(overlaps.values())
    ranked = sorted(overlaps.items(), key=lambda item: (-item[1], item[0]))
    return {
        "name": name,
        "window": list(window),
        "dominant_speaker": ranked[0][0] if ranked else None,
        "speaker_overlap_shares": {
            speaker: value / duration if duration else 0.0
            for speaker, value in ranked
        },
        "covered_sec": round(duration, 6),
        "window_sec": round(hi - lo, 6),
    }


def score_intro_sample(
    sample_key: str,
    segments: list[dict],
    elapsed_sec: float | None = None,
) -> dict:
    """对管线最终 ``[{start, end, speaker, ...}]`` 段列表做确定性评分。

    opening_pass 要求自我介绍与姓名锚点各自四人两两不同、同人的两类窗口归属
    一致，且样本附加约束全部满足；pass 额外要求全片最终说话人数等于实际人数。
    """
    sample = SAMPLES[sample_key]
    intros = {
        name: _describe_window(segments, name, window)
        for name, window in sample["intros"].items()
    }
    anchors = {
        name: _describe_window(segments, name, window)
        for name, window in sample["name_anchors"].items()
    }

    intro_speakers = [item["dominant_speaker"] for item in intros.values()]
    anchor_speakers = [item["dominant_speaker"] for item in anchors.values()]
    opening_checks = {
        "intro_dominant_speakers_pairwise_distinct": (
            all(speaker is not None for speaker in intro_speakers)
            and len(set(intro_speakers)) == len(intro_speakers)
        ),
        "name_anchor_speakers_pairwise_distinct": (
            all(speaker is not None for speaker in anchor_speakers)
            and len(set(anchor_speakers)) == len(anchor_speakers)
        ),
    }
    intro_anchor_speaker_matches = {}
    for name in intros:
        intro_speaker = intros[name]["dominant_speaker"]
        anchor_speaker = anchors[name]["dominant_speaker"]
        intro_anchor_speaker_matches[name] = {
            "intro_speaker": intro_speaker,
            "name_anchor_speaker": anchor_speaker,
            "same_speaker": (
                intro_speaker is not None
                and anchor_speaker is not None
                and intro_speaker == anchor_speaker
            ),
        }
    opening_checks["intro_anchor_same_speaker"] = all(
        item["same_speaker"] for item in intro_anchor_speaker_matches.values()
    )

    constraints = {}
    for constraint in sample["constraints"]:
        name = constraint["name"]
        described = _describe_window(segments, name, constraint["window"])
        constraints[constraint["check"]] = described
        target_speaker = anchors[constraint["same_as"]]["dominant_speaker"]
        opening_checks[constraint["check"]] = (
            described["dominant_speaker"] is not None
            and described["dominant_speaker"] == target_speaker
        )

    speakers = sorted({str(row["speaker"]) for row in segments})
    exact_count = len(speakers) == sample["speaker_count"]
    opening_pass = all(opening_checks.values())
    return {
        "sample": sample_key,
        "pass": opening_pass and exact_count,
        "opening_pass": opening_pass,
        "checks": {
            **opening_checks,
            "full_audio_exactly_four_speakers": exact_count,
        },
        "intros": intros,
        "name_anchors": anchors,
        "intro_anchor_speaker_matches": intro_anchor_speaker_matches,
        "constraints": constraints,
        "full_audio": {
            "speaker_count": len(speakers),
            "speakers": speakers,
            "segment_count": len(segments),
            "elapsed_sec": round(elapsed_sec, 3) if elapsed_sec is not None else None,
        },
    }


def _file_sha256(path: Path) -> str:
    """分块计算音频哈希，避免把长播客一次性读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ensure_sample_audio(sample: dict, directory: Path) -> Path:
    """下载缺失样本并强制校验哈希；平台换文件时给出稳定错误标识。"""
    directory.mkdir(parents=True, exist_ok=True)
    audio_path = directory / sample["filename"]
    if not audio_path.exists():
        print(f"下载 {sample['filename']}: {sample['audio_url']}", flush=True)
        urllib.request.urlretrieve(sample["audio_url"], audio_path)
    actual = _file_sha256(audio_path)
    if actual != sample["sha256"]:
        raise RuntimeError(
            "INTRO-REGRESSION-SHA-MISMATCH "
            f"file={sample['filename']} expected={sample['sha256']} actual={actual}"
        )
    return audio_path


async def _evaluate_all(audio_paths: dict[str, Path]) -> list[dict]:
    """复用同一生产 Qwen3 实例，依次跑两个样本的完整管线。"""
    from src.core.qwen3_transcriber import get_qwen3_transcriber
    from src.models.schemas import TranscribeOptions

    transcriber = get_qwen3_transcriber()
    options = TranscribeOptions(diarize=True, word_align=False)
    results = []
    for sample_key, audio_path in audio_paths.items():
        print(f"运行生产 Qwen3 管线: {sample_key}", flush=True)
        started = time.monotonic()
        transcription, _raw = await transcriber.transcribe(
            audio_path=str(audio_path),
            task_id=f"intro-regression-{sample_key}",
            progress_callback=None,
            output_format="json",
            options=options,
        )
        elapsed = time.monotonic() - started
        segments = [
            {
                "start": segment.start_time,
                "end": segment.end_time,
                "speaker": segment.speaker,
            }
            for segment in transcription.segments
        ]
        result = score_intro_sample(sample_key, segments, elapsed)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        results.append(result)
    return results


def main() -> int:
    """下载、校验并评测全部样本；评分失败与哈希失败均非零退出。"""
    eval_dir = ROOT / "tmp_long_audio" / "eval_set"
    audio_paths = {
        key: _ensure_sample_audio(sample, eval_dir)
        for key, sample in SAMPLES.items()
    }
    print(f"FUNASR_PROFILE={os.environ.get('FUNASR_PROFILE', '(not set)')}", flush=True)
    results = asyncio.run(_evaluate_all(audio_paths))
    payload = {
        "profile": os.environ.get("FUNASR_PROFILE"),
        "pass": all(result["pass"] for result in results),
        "samples": results,
    }
    output_path = eval_dir / "intro_turn_regression.json"
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    output_path.write_text(rendered, encoding="utf-8")
    print(f"结果已写入 {output_path.relative_to(ROOT)}", flush=True)
    print(f"总体 pass={payload['pass']}", flush=True)
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
