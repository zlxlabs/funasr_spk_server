import asyncio
import json
import os
import sqlite3
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.core.config import config
from src.core.database import DatabaseManager
from src.core.task_manager import TaskManager
from src.models.schemas import FileUploadRequest, TaskStatus, TranscriptionResult, TranscriptionSegment


async def make_task(manager, tmp_path, *, force=True, output_format="json", diarize=False):
    task = await manager.create_task(FileUploadRequest(
        file_name="sample.wav", file_hash="hash", file_size=4, force_refresh=force,
        output_format=output_format, diarize=diarize,
    ))
    path = tmp_path / "audio.wav"
    path.write_bytes(b"test")
    task.file_path = str(path)
    return task, path


def result_for(task):
    return TranscriptionResult(
        task_id="internal", file_name="audio.wav", file_hash=task.file_hash, duration=2,
        processing_time=1, speakers=["Speaker1"],
        segments=[TranscriptionSegment(start_time=.12, end_time=1.24, text="test", speaker="Speaker1")],
    )


@pytest.fixture
async def runtime(monkeypatch, tmp_path):
    db = DatabaseManager(str(tmp_path / "cache.sqlite"))
    await db.init_db()
    manager = TaskManager()
    handler = WebSocketHandler()
    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path))
    monkeypatch.setattr(config.transcription, "delete_after_transcription", True)
    monkeypatch.setattr(config.transcription, "default_engine", "funasr")
    monkeypatch.setattr(config.transcription, "cache_enabled", True)
    monkeypatch.setattr(config.transcription, "orphan_file_grace_seconds", 2)
    monkeypatch.setattr("src.core.task_manager.db_manager", db)
    monkeypatch.setattr("src.core.database.db_manager", db)
    monkeypatch.setattr("src.core.task_manager.task_manager", manager)
    monkeypatch.setattr("src.api.websocket_handler.ws_handler", handler)
    return manager, db, handler


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [TaskStatus.CANCELLED, TaskStatus.TIMED_OUT])
async def test_physical_owner_survives_terminal_and_sweep(runtime, tmp_path, monkeypatch, terminal):
    manager, db, handler = runtime
    task, path = await make_task(manager, tmp_path)
    os.utime(path, (1, 1))
    entered, release = asyncio.Event(), asyncio.Event()

    async def transcribe(**kwargs):
        entered.set()
        await release.wait()
        assert path.read_bytes() == b"test"
        await kwargs["progress_callback"](99)
        return result_for(task), []

    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    work = asyncio.create_task(manager._process_task(task.task_id))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        if terminal is TaskStatus.CANCELLED:
            assert await manager.cancel_task(task.task_id)
        else:
            task.started_at = datetime.now() - timedelta(days=1)
            assert manager._terminalize_stale_processing() == [task]
        assert manager.processing_tasks == 1
        await manager._sweep_orphan_upload_files()
        assert path.exists()
    finally:
        release.set()
        await asyncio.wait_for(work, 2)
    assert not path.exists()
    assert manager.processing_tasks == 0
    assert task.status is terminal
    assert task.result is None and task.srt_content is None and task.progress == 0
    ws = SimpleNamespace(send=AsyncMock())
    await handler._send_task_status(ws, task.task_id)
    assert json.loads(ws.send.await_args.args[0])["data"]["result"] is None
    batch = handler._build_task_status_batch_item(manager, task.task_id)
    assert batch.status is terminal and batch.result is None and batch.srt_content is None
    assert await db.get_cached_result(task.file_hash) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("force, expected", [(True, TaskStatus.FAILED), (False, TaskStatus.COMPLETED)])
async def test_sqlite_failure_is_required_only_for_refresh(runtime, tmp_path, monkeypatch, force, expected):
    manager, db, _ = runtime
    task, _ = await make_task(manager, tmp_path, force=force)
    old = result_for(task).model_copy(update={"duration": 99})
    await db.save_result(old)
    if not force:
        task.file_hash = "uncached"
    with sqlite3.connect(db.db_path) as conn:
        conn.execute("CREATE TRIGGER broken BEFORE INSERT ON transcription_cache "
                     "BEGIN SELECT RAISE(ABORT, 'failed write'); END")
    transcribe = AsyncMock(return_value=(result_for(task), []))
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    await manager._process_task(task.task_id)
    assert task.status is expected
    assert (task.result is None) is force
    assert transcribe.await_count == 1
    assert (await db.get_cached_result(old.file_hash)).duration == 99
    with pytest.raises(sqlite3.IntegrityError, match="failed write"):
        await db.save_result(old)


@pytest.mark.asyncio
async def test_refresh_commit_timeout_releases_guard(runtime, tmp_path, monkeypatch):
    manager, db, _ = runtime
    task, _ = await make_task(manager, tmp_path)
    other, _ = await make_task(manager, tmp_path)
    entered = asyncio.Event()

    async def stalled_save(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(config.transcription, "task_max_processing_seconds", 0.1)
    monkeypatch.setattr(db, "save_result", stalled_save)
    transcribe = AsyncMock(return_value=(result_for(task), []))
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    work = asyncio.create_task(manager._process_task(task.task_id))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        other.status = TaskStatus.PROCESSING
        other.started_at = datetime.now() - timedelta(seconds=2)
        task.started_at = other.started_at
        assert manager._terminalize_stale_processing() == [other]
        assert not await manager.cancel_task(task.task_id)
        assert task.status is TaskStatus.PROCESSING and task.result is None
        await asyncio.wait_for(asyncio.shield(work), 1)
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    assert task.status in {TaskStatus.FAILED, TaskStatus.TIMED_OUT}
    assert task.result is None
    assert manager.processing_tasks == 0
    task.status = TaskStatus.PROCESSING
    task.started_at = other.started_at
    assert manager._terminalize_stale_processing() == [task]


@pytest.mark.asyncio
@pytest.mark.parametrize("output_format", ["json", "srt"])
async def test_first_and_cached_result_use_same_projection(runtime, tmp_path, monkeypatch, output_format):
    manager, db, handler = runtime
    ws = SimpleNamespace(send=AsyncMock())
    handler.connections["observer"] = ws
    task, _ = await make_task(manager, tmp_path, output_format=output_format)
    handler.task_connections[task.task_id] = {"observer"}
    result = result_for(task)
    raw = [{"sentence_info": [{"start": 123, "end": 1236, "text": "test", "spk": 0}]}]
    transcribe = AsyncMock(return_value=(result, raw))
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    await manager._process_task(task.task_id)
    assert transcribe.await_args.kwargs["output_format"] == "json"
    cached, _ = await make_task(manager, tmp_path, force=False, output_format=output_format)
    assert await manager._try_complete_from_cache(cached)
    assert task.result.model_dump(exclude={"task_id"}) == cached.result.model_dump(exclude={"task_id"})
    assert task.result.task_id == task.task_id and cached.result.task_id == cached.task_id
    assert task.result.segments[0].start_time == .123
    stored = await db.get_cached_result(task.file_hash)
    assert stored.segments[0].end_time == 1.236
    assert stored.segments[0].speaker == "Speaker1" and stored.metadata is None
    fresh = json.loads(ws.send.await_args.args[0])["data"]["result"]
    await handler._handle_upload_request(ws, "observer", {
        "file_name": task.file_name, "file_hash": task.file_hash, "file_size": task.file_size,
        "output_format": output_format, "diarize": False,
        "upload_mode": "chunked", "total_chunks": 1,
    })
    early = json.loads(ws.send.await_args.args[0])
    assert early["type"] == "task_complete"
    early_payload = early["data"]["result"]
    if output_format == "json":
        assert fresh.pop("task_id") == task.task_id
        assert early_payload.pop("task_id") == early["data"]["task_id"]
    assert fresh == early_payload
    if output_format == "srt":
        assert task.srt_content == cached.srt_content == "1\n00:00:00,123 --> 00:00:01,236\ntest\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("within_budget", [True, False])
async def test_shutdown_drain_preserves_active_file_until_worker_returns(runtime, tmp_path, monkeypatch, within_budget):
    manager, db, _ = runtime
    task, path = await make_task(manager, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()

    async def transcribe(**kwargs):
        entered.set()
        await release.wait()
        assert path.exists()
        return result_for(task), []

    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr("src.core.task_manager._SHUTDOWN_DRAIN_SECONDS", 0.5 if within_budget else 0.05, raising=False)
    await manager.submit_task(task.task_id, str(path))
    await manager.start()
    await asyncio.wait_for(entered.wait(), 1)
    stopping = asyncio.create_task(manager.stop())
    try:
        await asyncio.sleep(0)
        assert not stopping.done()
        if within_budget:
            release.set()
        await asyncio.wait_for(stopping, 1)
        if not within_budget:
            assert task.status is TaskStatus.CANCELLED
            assert manager.processing_tasks == 1 and path.exists()
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*manager.workers), 2)
    assert not path.exists()
    assert task.status is (TaskStatus.COMPLETED if within_budget else TaskStatus.CANCELLED)
    assert (await db.get_cached_result(task.file_hash) is not None) is within_budget


@pytest.mark.asyncio
async def test_refresh_timeout_does_not_replace_locked_sqlite_row(runtime, tmp_path, monkeypatch):
    manager, db, _ = runtime
    task, _ = await make_task(manager, tmp_path)
    await db.save_result(result_for(task).model_copy(update={"duration": 99}))
    transcribe = AsyncMock(return_value=(result_for(task), []))
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr(config.transcription, "task_max_processing_seconds", .1)
    with sqlite3.connect(db.db_path) as lock:
        lock.execute("BEGIN IMMEDIATE")
        await asyncio.wait_for(manager._process_task(task.task_id), 1)
        assert task.status is not TaskStatus.COMPLETED and task.result is None
        lock.rollback()
    assert (await db.get_cached_result(task.file_hash)).duration == 99
