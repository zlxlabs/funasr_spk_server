from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.core.qwen3.word_align import (
    align_chunks,
    align_window,
    normalize_word_align_language,
)


def test_align_window_rejects_emissions_shorter_than_ctc_minimum(monkeypatch):
    ctc = types.SimpleNamespace(
        generate_emissions=lambda *args, **kwargs: (np.zeros((2, 4), dtype=np.float32), 0.02),
        preprocess_text=lambda *args, **kwargs: ([1, 1], "xx"),
        get_alignments=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "ctc_forced_aligner", ctc)

    with pytest.raises(ValueError, match="WORD-ALIGN-FRAMES-TOO-SHORT"):
        align_window(
            np.zeros(320, dtype=np.float32), "xx", session=object(), tokenizer=object(),
        )
    ctc.get_alignments.assert_not_called()


def test_align_window_calls_ctc_when_emissions_meet_minimum(monkeypatch):
    ctc = types.SimpleNamespace(
        generate_emissions=lambda *args, **kwargs: (np.zeros((3, 4), dtype=np.float32), 0.02),
        preprocess_text=lambda *args, **kwargs: ([1, 1], "xx"),
        get_alignments=MagicMock(return_value=([], [], 0)),
        get_spans=MagicMock(return_value=[]),
        postprocess_results=MagicMock(return_value=[]),
    )
    monkeypatch.setitem(sys.modules, "ctc_forced_aligner", ctc)

    align_window(
        np.zeros(320, dtype=np.float32), "xx", session=object(), tokenizer=object(),
    )
    ctc.get_alignments.assert_called_once()


def test_partial_window_stats_are_explicit(monkeypatch):
    chunks = [
        {"start": 0, "end": 1, "text": "a"},
        {"start": 1, "end": 2, "text": "b"},
    ]
    calls = iter(([{"text": "a", "start": 0, "end": 1, "score": 0}], RuntimeError("bad")))

    def fake_align_window(*args, **kwargs):
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr("src.core.qwen3.word_align.align_window", fake_align_window)
    words, stats = align_chunks(
        np.zeros(32000, dtype=np.float32), chunks,
        session=object(), tokenizer=object(),
    )

    assert len(words) == 1
    assert stats["failed_windows"] == 1
    assert stats["total_windows"] == 2
    assert stats["partial"] is True
    assert stats["error"].startswith("WORD-ALIGN-PARTIAL-FAILURE:")


@pytest.mark.parametrize(
    ("value", "expected"),
    [("zh", "chi"), ("zh-CN", "chi"), ("cmn", "chi"), ("zho", "chi"),
     ("Chinese", "chi"), ("CHI", "chi"), ("ja", "jpn"), ("jp", "jpn"),
     ("ko", "kor"), ("kor", "kor"), ("korean", "kor")],
)
def test_word_align_language_aliases(value, expected):
    assert normalize_word_align_language(value) == expected


def test_word_align_language_rejects_unknown_code():
    with pytest.raises(ValueError, match="WORD-ALIGN-UNSUPPORTED-LANGUAGE"):
        normalize_word_align_language(" Klingon ")


def test_result_metadata_exposes_partial_word_align():
    from src.core.result_projection import build_result_metadata
    from src.models.schemas import TranscribeOptions

    metadata = build_result_metadata(
        engine="qwen3", options=TranscribeOptions(word_align=True), has_words=True,
        word_align_partial=True, word_align_failed_windows=1,
    )
    assert metadata["word_align_partial"] is True
    assert metadata["word_align_failed_windows"] == 1
