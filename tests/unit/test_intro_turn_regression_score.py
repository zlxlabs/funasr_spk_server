"""开场快速轮流自我介绍回归样本的确定性评分语义测试。"""
from __future__ import annotations

import pytest

from scripts._remote_intro_turn_regression import (
    SAMPLES,
    _ensure_sample_audio,
    score_intro_sample,
)


def _valid_segments(sample_key: str, speaker_by_name: dict[str, str] | None = None) -> list[dict]:
    """按样本窗口构造四人完全可区分、额外约束也满足的最终段列表。"""
    sample = SAMPLES[sample_key]
    speakers = speaker_by_name or {}
    segments = [
        {
            "start": start,
            "end": end,
            "speaker": speakers.get(name, name),
        }
        for name, (start, end) in sample["intros"].items()
    ]
    for constraint in sample["constraints"]:
        start, end = constraint["window"]
        target = constraint["same_as"]
        segments.append({
            "start": start,
            "end": end,
            "speaker": speakers.get(target, target),
        })
    return segments


@pytest.mark.parametrize("sample_key", ["next_token_013", "laogong_ep60"])
def test_four_distinct_speakers_and_exact_full_audio_count_pass(sample_key: str) -> None:
    result = score_intro_sample(sample_key, _valid_segments(sample_key))

    assert result["opening_pass"] is True
    assert result["pass"] is True
    assert result["full_audio"]["speaker_count"] == 4
    assert all(result["checks"].values())


def test_two_intros_with_same_speaker_fail_opening() -> None:
    segments = _valid_segments("next_token_013", {"向乔木": "杨帆"})

    result = score_intro_sample("next_token_013", segments)

    assert result["checks"]["intro_dominant_speakers_pairwise_distinct"] is False
    assert result["opening_pass"] is False
    assert result["pass"] is False


def test_extra_full_audio_speaker_fails_pass_but_not_opening() -> None:
    segments = _valid_segments("next_token_013")
    segments.append({"start": 1000.0, "end": 1001.0, "speaker": "片尾嘉宾"})

    result = score_intro_sample("next_token_013", segments)

    assert result["opening_pass"] is True
    assert result["full_audio"]["speaker_count"] == 5
    assert result["checks"]["full_audio_exactly_four_speakers"] is False
    assert result["pass"] is False


def test_laogong_cheer_must_share_juzai_speaker() -> None:
    segments = _valid_segments("laogong_ep60")
    cheer = next(row for row in segments if row["start"] == 10.440)
    cheer["speaker"] = "田鱼"

    result = score_intro_sample("laogong_ep60", segments)

    assert result["checks"]["intro_dominant_speakers_pairwise_distinct"] is True
    assert result["checks"]["name_anchor_speakers_pairwise_distinct"] is True
    assert result["checks"]["cheer_same_as_juzai"] is False
    assert result["opening_pass"] is False
    assert result["pass"] is False


def test_intro_and_name_anchor_must_match_for_each_person() -> None:
    sample = SAMPLES["laogong_ep60"]
    segments = _valid_segments(
        "laogong_ep60",
        {"菊仔": "S1", "田鱼": "S2", "秋秋": "S3", "希拉里": "S4"},
    )
    # 两组窗口各自仍为四人互异，但秋秋/希拉里的介绍与姓名锚点交叉错配。
    for name, anchor_speaker in (("秋秋", "S4"), ("希拉里", "S3")):
        intro_start, intro_end = sample["intros"][name]
        anchor_start, anchor_end = sample["name_anchors"][name]
        intro = next(
            row for row in segments
            if row["start"] == intro_start and row["end"] == intro_end
        )
        intro_speaker = intro["speaker"]
        segments.remove(intro)
        segments.extend([
            {"start": intro_start, "end": anchor_start, "speaker": intro_speaker},
            {"start": anchor_start, "end": anchor_end, "speaker": anchor_speaker},
            {"start": anchor_end, "end": intro_end, "speaker": intro_speaker},
        ])
    # 让既有「开场大家好」约束跟随希拉里的姓名锚点，隔离本次要验证的检查项。
    greeting = next(row for row in segments if row["start"] == 29.559 and row["end"] == 30.219)
    greeting["speaker"] = "S3"

    result = score_intro_sample("laogong_ep60", segments)

    assert result["checks"]["intro_dominant_speakers_pairwise_distinct"] is True
    assert result["checks"]["name_anchor_speakers_pairwise_distinct"] is True
    assert result["checks"]["hillary_greeting_same_as_name"] is True
    assert result["opening_pass"] is False
    assert result["checks"]["intro_anchor_same_speaker"] is False
    assert result["intro_anchor_speaker_matches"]["秋秋"] == {
        "intro_speaker": "S3",
        "name_anchor_speaker": "S4",
        "same_speaker": False,
    }
    assert result["intro_anchor_speaker_matches"]["希拉里"]["same_speaker"] is False


def test_window_dominant_speaker_uses_largest_overlap_not_first_segment() -> None:
    segments = _valid_segments("next_token_013")
    segments = [
        row for row in segments
        if not (row["start"] == 150.202 and row["end"] == 151.442)
    ]
    # 短重叠段故意放在前面；主说话人必须由累计重叠时长决定。
    segments.extend([
        {"start": 150.202, "end": 150.502, "speaker": "短重叠"},
        {"start": 150.502, "end": 151.442, "speaker": "长重叠"},
    ])

    result = score_intro_sample("next_token_013", segments)
    yang_fan = result["intros"]["杨帆"]

    assert yang_fan["dominant_speaker"] == "长重叠"
    assert yang_fan["speaker_overlap_shares"]["长重叠"] == pytest.approx(0.94 / 1.24)
    assert yang_fan["speaker_overlap_shares"]["短重叠"] == pytest.approx(0.30 / 1.24)


def test_existing_audio_with_wrong_sha256_fails_visibly(tmp_path) -> None:
    sample = SAMPLES["next_token_013"]
    audio_path = tmp_path / "next_token_013.m4a"
    audio_path.write_bytes(b"not the expected public podcast")

    with pytest.raises(RuntimeError, match="INTRO-REGRESSION-SHA-MISMATCH"):
        _ensure_sample_audio(sample, tmp_path)
