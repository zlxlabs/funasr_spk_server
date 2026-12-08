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


def _speaker_label(value) -> str | None:
    """None 和空白 speaker 都是无效归属，不能转成字符串后参与计数。"""
    if value is None:
        return None
    label = str(value)
    return label if label.strip() else None


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    """返回区间并集时长；重叠或重复区间只计一次。"""
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def _describe_window(segments: list[dict], name: str, window: tuple[float, float]) -> dict:
    """按窗口内区间并集评分，只有严格唯一的第一名才可判定。

    同一 speaker 的交集先求并集再计时；不同 speaker 的全局覆盖也取并集。
    顶两名差值 <= 1e-9 是精确并列，不设额外 margin 或覆盖率通过阈值。
    任一正时长相交段的 speaker 无效时，整个窗口不可判定。
    """
    lo, hi = window
    intervals_by_speaker: dict[str, list[tuple[float, float]]] = {}
    valid_intervals: list[tuple[float, float]] = []
    invalid_speaker = False
    for row in segments:
        start = max(lo, float(row["start"]))
        end = min(hi, float(row["end"]))
        if end <= start:
            continue
        speaker = _speaker_label(row["speaker"])
        if speaker is None:
            invalid_speaker = True
            continue
        interval = (start, end)
        intervals_by_speaker.setdefault(speaker, []).append(interval)
        valid_intervals.append(interval)

    supports = {
        speaker: _union_duration(intervals)
        for speaker, intervals in intervals_by_speaker.items()
    }
    ranked = sorted(supports.items(), key=lambda item: (-item[1], item[0]))
    top_support = ranked[0][1] if ranked else 0.0
    second_support = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_support - second_support
    tie = len(ranked) > 1 and margin <= 1e-9
    tied_speakers = (
        [speaker for speaker, support in ranked if top_support - support <= 1e-9]
        if tie else []
    )
    dominant = ranked[0][0] if ranked and not tie and not invalid_speaker else None
    covered_union = _union_duration(valid_intervals)
    total_support = sum(supports.values())
    window_sec = hi - lo
    return {
        "name": name,
        "window": list(window),
        "dominant_speaker": dominant,
        "invalid_speaker": invalid_speaker,
        "tie": tie,
        "tied_speakers": tied_speakers,
        "speaker_support_sec": supports,
        "speaker_overlap_shares": {
            speaker: support / total_support if total_support else 0.0
            for speaker, support in ranked
        },
        "top_support_sec": top_support,
        "second_support_sec": second_support,
        "support_margin_sec": margin,
        "covered_union_sec": covered_union,
        "coverage_ratio": covered_union / window_sec,
        "window_sec": window_sec,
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

    opening_checks["windows_have_valid_speakers"] = all(
        not item["invalid_speaker"]
        for item in (*intros.values(), *anchors.values(), *constraints.values())
    )

    labels = [_speaker_label(row["speaker"]) for row in segments]
    speakers = sorted({label for label in labels if label is not None})
    all_speakers_valid = all(label is not None for label in labels)
    exact_count = len(speakers) == sample["speaker_count"]
    opening_pass = all(opening_checks.values())
    return {
        "sample": sample_key,
        "pass": opening_pass and exact_count and all_speakers_valid,
        "opening_pass": opening_pass,
        "checks": {
            **opening_checks,
            "full_audio_exactly_four_speakers": exact_count,
            "full_audio_all_speakers_valid": all_speakers_valid,
        },
        "intros": intros,
        "name_anchors": anchors,
        "intro_anchor_speaker_matches": intro_anchor_speaker_matches,
        "constraints": constraints,
        "full_audio": {
            "speaker_count": len(speakers),
            "speakers": speakers,
            "invalid_speaker_segment_count": labels.count(None),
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
    """缓存正确正式文件；下载在 .part 验哈希后原子替换，超时不重试。"""
    directory.mkdir(parents=True, exist_ok=True)
    audio_path = directory / sample["filename"]
    if audio_path.exists():
        actual = _file_sha256(audio_path)
        if actual == sample["sha256"]:
            return audio_path
        raise RuntimeError(
            "INTRO-REGRESSION-SHA-MISMATCH "
            f"file={sample['filename']} expected={sample['sha256']} actual={actual}；"
            "已有正式文件哈希不符，请删除该文件后重跑"
        )

    part_path = directory / f"{sample['filename']}.part"
    print(f"下载 {sample['filename']}: {sample['audio_url']}", flush=True)
    try:
        # 60 秒超时直接上抛；异常只负责清理临时文件，不重试、不写正式文件。
        with urllib.request.urlopen(sample["audio_url"], timeout=60) as response:
            with part_path.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
        actual = _file_sha256(part_path)
        if actual != sample["sha256"]:
            raise RuntimeError(
                "INTRO-REGRESSION-SHA-MISMATCH "
                f"file={sample['filename']} expected={sample['sha256']} actual={actual}"
            )
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
    os.replace(part_path, audio_path)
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
