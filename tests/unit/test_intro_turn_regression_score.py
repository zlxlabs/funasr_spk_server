"""开场快速轮流自我介绍回归样本的确定性评分语义测试。"""
from __future__ import annotations

import hashlib
import io

import pytest

from scripts import _remote_intro_turn_regression as regression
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


def _override_anchor_speaker(
    segments: list[dict], sample: dict, name: str, anchor_speaker: str
) -> None:
    """只替换姓名锚点内的归属，保留介绍窗口其余部分的说话时长优势。"""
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

    under_segments = [
        row for row in _valid_segments("next_token_013")
        if row["speaker"] != "橘子"
    ]
    under_result = score_intro_sample("next_token_013", under_segments)
    assert under_result["full_audio"]["speaker_count"] == 3
    assert under_result["checks"]["full_audio_exactly_four_speakers"] is False
    assert under_result["pass"] is False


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
    _override_anchor_speaker(segments, sample, "秋秋", "S4")
    _override_anchor_speaker(segments, sample, "希拉里", "S3")
    # 让既有「开场大家好」约束跟随希拉里的姓名锚点，隔离本次要验证的检查项。
    greeting = next(row for row in segments if row["start"] == 29.559 and row["end"] == 30.219)
    greeting["speaker"] = "S3"
    # 移除与 greeting 完全重叠的 S4 介绍段，避免新语义下形成合法但非目标的并列。
    segments.remove(next(
        row for row in segments
        if row["start"] == 29.559 and row["end"] == 37.179 and row["speaker"] == "S4"
    ))
    segments.append({"start": 30.219, "end": 37.179, "speaker": "S4"})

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

    duplicate_segments = _valid_segments(
        "laogong_ep60",
        {"菊仔": "S1", "田鱼": "S2", "秋秋": "S3", "希拉里": "S4"},
    )
    _override_anchor_speaker(duplicate_segments, sample, "秋秋", "S1")
    duplicate_result = score_intro_sample("laogong_ep60", duplicate_segments)
    assert duplicate_result["checks"]["intro_dominant_speakers_pairwise_distinct"] is True
    assert duplicate_result["checks"]["name_anchor_speakers_pairwise_distinct"] is False
    assert duplicate_result["checks"]["intro_anchor_same_speaker"] is False
    assert duplicate_result["opening_pass"] is False


def test_exact_tie_has_no_dominant_speaker_and_fails_opening() -> None:
    segments = _valid_segments("next_token_013")
    segments = [
        row for row in segments
        if not (row["start"] == 150.202 and row["end"] == 151.442)
    ]
    segments.extend([
        {"start": 150.202, "end": 150.822, "speaker": "tie-a"},
        {"start": 150.822, "end": 151.442, "speaker": "tie-b"},
    ])

    result = score_intro_sample("next_token_013", segments)
    window = result["intros"]["杨帆"]

    assert window["dominant_speaker"] is None
    assert window["tie"] is True
    assert window["tied_speakers"] == ["tie-a", "tie-b"]
    assert window["top_support_sec"] == pytest.approx(0.62)
    assert window["second_support_sec"] == pytest.approx(0.62)
    assert window["support_margin_sec"] == pytest.approx(0.0)
    assert result["opening_pass"] is False


def test_none_speaker_intersecting_window_makes_it_undecidable() -> None:
    segments = _valid_segments("next_token_013")
    segments[0]["speaker"] = "Speaker1"
    segments.append({"start": 150.500, "end": 150.700, "speaker": None})

    result = score_intro_sample("next_token_013", segments)
    window = result["intros"]["杨帆"]

    assert window["invalid_speaker"] is True
    assert window["dominant_speaker"] is None
    assert result["checks"]["windows_have_valid_speakers"] is False
    assert result["opening_pass"] is False


def test_same_speaker_overlap_is_union_before_duration_comparison() -> None:
    segments = _valid_segments("next_token_013")
    segments = [
        row for row in segments
        if not (row["start"] == 150.202 and row["end"] == 151.442)
    ]
    # A 的原始累计 1.40s 会胜过 B 的 0.94s；按区间并集后 A 仅 0.80s。
    segments.extend([
        {"start": 150.202, "end": 151.002, "speaker": "A"},
        {"start": 150.402, "end": 151.002, "speaker": "A"},
        {"start": 150.502, "end": 151.442, "speaker": "B"},
    ])

    result = score_intro_sample("next_token_013", segments)
    window = result["intros"]["杨帆"]

    assert window["dominant_speaker"] == "B"
    assert window["speaker_support_sec"]["A"] == pytest.approx(0.80)
    assert window["speaker_support_sec"]["B"] == pytest.approx(0.94)
    assert window["top_support_sec"] == pytest.approx(0.94)
    assert window["second_support_sec"] == pytest.approx(0.80)
    assert window["support_margin_sec"] == pytest.approx(0.14)
    assert window["covered_union_sec"] == pytest.approx(1.24)
    assert window["coverage_ratio"] == pytest.approx(1.0)


def test_segment_partially_intersecting_window_counts_only_intersection() -> None:
    segments = _valid_segments("next_token_013")
    segments = [
        row for row in segments
        if not (row["start"] == 150.202 and row["end"] == 151.442)
    ]
    # 不按窗口裁剪时 A 的完整段长更大；裁剪后 B 的 0.74s 胜过 A 的 0.50s。
    segments.extend([
        {"start": 100.000, "end": 150.702, "speaker": "A"},
        {"start": 150.702, "end": 151.642, "speaker": "B"},
    ])

    result = score_intro_sample("next_token_013", segments)
    window = result["intros"]["杨帆"]

    assert window["dominant_speaker"] == "B"
    assert window["speaker_support_sec"]["A"] == pytest.approx(0.50)
    assert window["speaker_support_sec"]["B"] == pytest.approx(0.74)
    assert window["covered_union_sec"] == pytest.approx(1.24)


def test_window_without_evidence_is_undecidable() -> None:
    segments = [
        row for row in _valid_segments("next_token_013")
        if row["speaker"] != "杨帆"
    ]

    result = score_intro_sample("next_token_013", segments)
    window = result["intros"]["杨帆"]

    assert window["dominant_speaker"] is None
    assert window["covered_union_sec"] == 0.0
    assert window["coverage_ratio"] == 0.0
    assert result["opening_pass"] is False


def test_full_audio_none_speaker_fails_independently_of_count() -> None:
    segments = _valid_segments("next_token_013")
    segments.append({"start": 1000.0, "end": 1001.0, "speaker": None})

    result = score_intro_sample("next_token_013", segments)

    assert result["opening_pass"] is True
    assert result["full_audio"]["speaker_count"] == 4
    assert result["checks"]["full_audio_exactly_four_speakers"] is True
    assert result["checks"]["full_audio_all_speakers_valid"] is False
    assert result["pass"] is False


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

    with pytest.raises(RuntimeError, match="INTRO-REGRESSION-SHA-MISMATCH") as error:
        _ensure_sample_audio(sample, tmp_path)
    assert "删除" in str(error.value)


def test_download_is_atomic_hash_checked_and_cached(monkeypatch, tmp_path) -> None:
    content = b"expected public podcast bytes"
    sample = dict(SAMPLES["next_token_013"])
    sample["sha256"] = hashlib.sha256(content).hexdigest()
    downloaded = {"content": b"wrong bytes"}
    calls = []

    def fake_urlopen(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(downloaded["content"])

    def unexpected_urlretrieve(*args, **kwargs):
        raise AssertionError("下载必须走带超时的 urlopen 分块路径")

    monkeypatch.setattr(regression.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(regression.urllib.request, "urlretrieve", unexpected_urlretrieve)
    formal_path = tmp_path / sample["filename"]
    part_path = tmp_path / f"{sample['filename']}.part"

    with pytest.raises(RuntimeError, match="INTRO-REGRESSION-SHA-MISMATCH"):
        _ensure_sample_audio(sample, tmp_path)
    assert not formal_path.exists()
    assert not part_path.exists()

    downloaded["content"] = content
    assert _ensure_sample_audio(sample, tmp_path) == formal_path
    assert formal_path.read_bytes() == content
    assert not part_path.exists()
    assert calls == [(sample["audio_url"], 60), (sample["audio_url"], 60)]

    def unexpected_urlopen(*args, **kwargs):
        raise AssertionError("已有正确 sha256 的正式文件不得访问网络")

    monkeypatch.setattr(regression.urllib.request, "urlopen", unexpected_urlopen)
    assert _ensure_sample_audio(sample, tmp_path) == formal_path
    assert formal_path.read_bytes() == content


def test_download_timeout_propagates_without_retry(monkeypatch, tmp_path) -> None:
    sample = SAMPLES["next_token_013"]
    calls = []

    def timeout_urlopen(url, timeout):
        calls.append((url, timeout))
        raise TimeoutError("download timed out")

    def unexpected_urlretrieve(*args, **kwargs):
        raise AssertionError("旧下载路径不应访问网络")

    monkeypatch.setattr(regression.urllib.request, "urlopen", timeout_urlopen)
    monkeypatch.setattr(regression.urllib.request, "urlretrieve", unexpected_urlretrieve)
    with pytest.raises(TimeoutError, match="download timed out"):
        _ensure_sample_audio(sample, tmp_path)

    assert calls == [(sample["audio_url"], 60)]
    assert not (tmp_path / sample["filename"]).exists()
    assert not (tmp_path / f"{sample['filename']}.part").exists()
