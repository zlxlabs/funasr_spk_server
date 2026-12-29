from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.database import cache_params


def _unworded_tag(task):
    return cache_params(task.engine, task.options.model_copy(update={"word_align": False}))


@pytest.mark.asyncio
async def test_partial_word_align_metadata_and_cache_are_demoted(tmp_path):
    from src.core.task_manager import TaskManager
    from src.models.schemas import (
        TaskStatus,
        TranscriptionResult,
        TranscriptionSegment,
        TranscriptionTask,
    )

    mgr = TaskManager()
    task = TranscriptionTask(
        task_id="qwen3-partial-1", file_name="x.wav", file_path=str(tmp_path / "x.wav"),
        file_size=100, file_hash="partial-hash", engine="qwen3", output_format="json",
    )
    task.options.word_align = True
    mgr.tasks[task.task_id] = task
    (tmp_path / "x.wav").write_bytes(b"\x00" * 100)

    result = TranscriptionResult(
        task_id=task.task_id, file_name="x.wav", file_hash=task.file_hash, duration=2.0,
        segments=[TranscriptionSegment(
            start_time=0, end_time=2, text="你好", speaker="Speaker1",
            words=[{"text": "你", "start": 0.1, "end": 0.2}],
        )],
        speakers=["Speaker1"], processing_time=0.1,
    )
    raw = {
        "engine": "qwen3",
        "word_align": {
            "enabled": True, "partial": True, "failed_windows": 1,
            "total_windows": 2,
            "error": "WORD-ALIGN-PARTIAL-FAILURE: 1/2 windows failed",
        },
    }
    fake_transcriber = MagicMock()
    fake_transcriber.transcribe = AsyncMock(return_value=(result, raw))

    with patch("src.core.transcriber_dispatch.resolve_transcriber", return_value=fake_transcriber), \
         patch("src.core.task_manager.db_manager") as mock_db:
        mock_db.save_result = AsyncMock()
        with patch.object(mgr, "_notify_task_progress", new=AsyncMock()), \
             patch.object(mgr, "_notify_task_complete", new=AsyncMock()):
            await mgr._process_task(task.task_id)

    assert task.status == TaskStatus.COMPLETED
    assert task.result.metadata["word_align_partial"] is True
    assert task.result.metadata["word_align_failed_windows"] == 1
    assert task.result.metadata["word_align"] is False
    assert mock_db.save_result.await_args.kwargs["engine"] == _unworded_tag(task)


@pytest.mark.asyncio
@pytest.mark.parametrize("word_split", [0, 1])
async def test_partial_words_are_not_persisted_in_no_wa_cache(tmp_path, word_split):
    import json
    import sqlite3
    from src.core.database import DatabaseManager
    from src.core.task_manager import TaskManager
    from src.models.schemas import TranscriptionResult, TranscriptionSegment, TranscriptionTask

    db = DatabaseManager(str(tmp_path / "cache.db"))
    await db.init_db()
    mgr = TaskManager()
    task = TranscriptionTask(task_id="partial", file_name="x.wav", file_path=str(tmp_path / "x.wav"),
                             file_size=1, file_hash="hash", engine="qwen3", output_format="json")
    task.options.word_align = True
    mgr.tasks[task.task_id] = task
    (tmp_path / "x.wav").write_bytes(b"x")
    result = TranscriptionResult(task_id=task.task_id, file_name="x.wav", file_hash=task.file_hash,
        duration=2, segments=[TranscriptionSegment(start_time=0, end_time=1, text="你",
        speaker="Speaker1", words=[{"text": "你", "start": 0.1, "end": 0.2}]),
        TranscriptionSegment(start_time=1, end_time=2, text="好", speaker="Speaker1")],
        speakers=["Speaker1"], processing_time=0.1)
    transcriber = MagicMock()
    transcriber.transcribe = AsyncMock(return_value=(result, {
        "word_align": {"partial": True}, "nospk_split": {"word_split": word_split},
    }))
    with patch("src.core.transcriber_dispatch.resolve_transcriber", return_value=transcriber), \
         patch("src.core.task_manager.db_manager", db), \
         patch.object(mgr, "_notify_task_progress", new=AsyncMock()), \
         patch.object(mgr, "_notify_task_complete", new=AsyncMock()):
        await mgr._process_task(task.task_id)

    with sqlite3.connect(db.db_path) as conn:
        rows = conn.execute("SELECT engine, result FROM transcription_cache").fetchall()
    engine = _unworded_tag(task)
    cached = await db.get_cached_result(task.file_hash, engine=engine)
    if word_split:
        assert rows == []
        assert cached is None
    else:
        assert len(rows) == 1
        assert rows[0][0] == engine
        assert all(segment.get("words") is None for segment in json.loads(rows[0][1])["segments"])
        assert cached is not None
        assert all(segment.words is None for segment in cached.segments)
    assert task.result.segments[0].words
    assert result.segments[0].words
