"""回归：任务被取消或看门狗超时后，worker 不得改写终态或继续重跑。"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from src.core.task_manager import TaskManager
from src.models.schemas import (
    FileUploadRequest,
    TaskStatus,
    TranscriptionResult,
    TranscriptionSegment,
)

TERMINAL_KEPT_MARKER = "TASK-TERMINAL-KEPT"


@pytest.fixture
def config_guard():
    """隔离任务队列、重试、看门狗与文件清理配置。"""
    from src.core.config import config

    transcription = config.transcription
    saved = (
        transcription.max_queue_size,
        transcription.max_concurrent_tasks,
        transcription.retry_times,
        transcription.delete_after_transcription,
        transcription.task_max_processing_seconds,
    )
    transcription.max_queue_size = 4
    transcription.max_concurrent_tasks = 1
    transcription.retry_times = 2
    transcription.delete_after_transcription = False
    transcription.task_max_processing_seconds = 3600
    yield transcription
    (
        transcription.max_queue_size,
        transcription.max_concurrent_tasks,
        transcription.retry_times,
        transcription.delete_after_transcription,
        transcription.task_max_processing_seconds,
    ) = saved


class _BlockedTranscriber:
    """转写调用可控阻塞，放行后按用例成功或抛可重试错误。"""

    def __init__(self, error: str | None = None):
        self.error = error
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.calls = 0

    async def transcribe(self, audio_path, task_id, progress_callback, output_format, options):
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        self.finished.set()
        if self.error:
            raise RuntimeError(self.error)
        return _success_result(task_id), {"sentence_info": []}


def _success_result(task_id: str) -> TranscriptionResult:
    """构造 JSON 转写出口需要的最小有效结果。"""
    return TranscriptionResult(
        task_id=task_id,
        file_name=f"{task_id}.wav",
        file_hash=f"hash-{task_id}",
        duration=1.0,
        segments=[
            TranscriptionSegment(
                start_time=0.0,
                end_time=1.0,
                text="你好",
                speaker="Speaker1",
            )
        ],
        speakers=["Speaker1"],
        processing_time=0.1,
    )


async def _submit(mgr: TaskManager, task_id: str, tmp_path, output_format="json") -> None:
    """从任务管理器的创建、提交入口排入真实 worker。"""
    request = FileUploadRequest(
        file_name=f"{task_id}.wav",
        file_size=10,
        file_hash=f"hash-{task_id}",
        force_refresh=True,
        output_format=output_format,
    )
    await mgr.create_task(request, task_id=task_id)
    audio_path = tmp_path / f"{task_id}.wav"
    audio_path.write_bytes(b"\x00" * 10)
    await mgr.submit_task(task_id, str(audio_path))


def _patch_runtime(mgr: TaskManager, fake: _BlockedTranscriber):
    """隔离缓存、通知与模型边界，保留真实 TaskManager/worker 流程。"""
    stack = patch("src.core.transcriber_dispatch.resolve_transcriber", return_value=fake)
    stack.start()
    db_patch = patch("src.core.task_manager.db_manager")
    db = db_patch.start()
    db.get_cached_result = AsyncMock(return_value=None)
    db.save_result = AsyncMock()
    cache_patch = patch("src.core.database.cache_allowed_for", return_value=False)
    cache_patch.start()
    notify_patches = []
    for name in (
        "_notify_task_progress",
        "_notify_task_complete",
        "_notify_task_failed",
        "_send_wework_notification",
    ):
        patcher = patch.object(mgr, name, new=AsyncMock())
        patcher.start()
        notify_patches.append(patcher)
    return [stack, db_patch, cache_patch, *notify_patches]


def _stop_patches(patches) -> None:
    """按建立顺序恢复测试替身。"""
    for patcher in reversed(patches):
        patcher.stop()


async def _wait_processing_done(mgr: TaskManager, timeout: float = 2.0) -> None:
    """等 worker 完成该轮处理，避免只观察到转写器刚返回的中间态。"""
    deadline = time.monotonic() + timeout
    while mgr.processing_tasks and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    assert mgr.processing_tasks == 0, "worker 未在时限内结束本轮处理"


@pytest.mark.asyncio
async def test_cancelled_during_transcription_stays_cancelled_after_success(config_guard, tmp_path):
    """在途取消后转写成功，仍为 CANCELLED 且 worker 不发完成通知。"""
    mgr = TaskManager()
    fake = _BlockedTranscriber()
    patches = _patch_runtime(mgr, fake)
    records = []
    sink = logger.add(records.append, level="WARNING", format="{message}")
    await mgr.start()
    try:
        await _submit(mgr, "cancelled", tmp_path)
        await asyncio.wait_for(fake.entered.wait(), timeout=2.0)

        assert await mgr.cancel_task("cancelled") is True
        fake.release.set()
        await asyncio.wait_for(fake.finished.wait(), timeout=2.0)
        await _wait_processing_done(mgr)

        task = mgr.get_task("cancelled")
        assert task.status is TaskStatus.CANCELLED
        assert mgr._terminal_counter[TaskStatus.CANCELLED.value] == 1
        assert mgr._terminal_counter[TaskStatus.COMPLETED.value] == 0
        mgr._notify_task_complete.assert_not_awaited()
        assert fake.calls == 1
        assert any(TERMINAL_KEPT_MARKER in str(record) for record in records)
    finally:
        await mgr.stop()
        logger.remove(sink)
        _stop_patches(patches)


@pytest.mark.asyncio
async def test_timed_out_during_transcription_does_not_retry_failure(config_guard, tmp_path):
    """看门狗超时后转写抛可重试错误，不复活、不重跑或重复通知。"""
    config_guard.task_max_processing_seconds = 1
    mgr = TaskManager()
    fake = _BlockedTranscriber(error="temporary engine failure")
    patches = _patch_runtime(mgr, fake)
    records = []
    sink = logger.add(records.append, level="WARNING", format="{message}")
    await mgr.start()
    try:
        await _submit(mgr, "timed-out", tmp_path)
        await asyncio.wait_for(fake.entered.wait(), timeout=2.0)

        task = mgr.get_task("timed-out")
        task.started_at = datetime.now() - timedelta(seconds=2)
        assert mgr._terminalize_stale_processing() == [task]
        assert task.status is TaskStatus.TIMED_OUT
        assert mgr._terminal_counter[TaskStatus.TIMED_OUT.value] == 1
        # 看门狗的通知属于超时终态化；清空后仅核 worker 是否另发失败通知。
        mgr._notify_task_failed.reset_mock()

        fake.release.set()
        await asyncio.wait_for(fake.finished.wait(), timeout=2.0)
        await _wait_processing_done(mgr)

        assert task.status is TaskStatus.TIMED_OUT
        assert task.retry_count == 0
        assert fake.calls == 1
        assert mgr._terminal_counter[TaskStatus.TIMED_OUT.value] == 1
        assert mgr._terminal_counter[TaskStatus.FAILED.value] == 0
        mgr._notify_task_failed.assert_not_awaited()
        mgr._notify_task_complete.assert_not_awaited()
        assert any(TERMINAL_KEPT_MARKER in str(record) for record in records)
    finally:
        await mgr.stop()
        logger.remove(sink)
        _stop_patches(patches)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [TaskStatus.CANCELLED, TaskStatus.TIMED_OUT])
@pytest.mark.parametrize("output_format", ["json", "srt"])
async def test_terminal_task_drops_late_success_and_polling_agrees(
    config_guard, tmp_path, monkeypatch, terminal, output_format,
):
    from src.api.websocket_handler import WebSocketHandler

    monkeypatch.setattr(config_guard, "default_engine", "funasr")
    mgr = TaskManager()
    fake = _BlockedTranscriber()
    late_result = _success_result("late")

    async def transcribe(**kwargs):
        result, raw = await fake.transcribe(**kwargs)
        if output_format == "json":
            return result, raw
        return {**late_result.model_dump(exclude={"segments"}),
                "raw_result": raw, "content": "late subtitles"}

    save = AsyncMock()
    monkeypatch.setattr("src.core.task_manager.db_manager.save_result", save)
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber",
                        lambda engine: SimpleNamespace(transcribe=transcribe))
    monkeypatch.setattr("src.core.task_manager.task_manager", mgr)
    await _submit(mgr, "late", tmp_path, output_format)
    worker = asyncio.create_task(mgr._process_task("late"))
    try:
        await asyncio.wait_for(fake.entered.wait(), timeout=2)
        task = mgr.get_task("late")
        if terminal is TaskStatus.CANCELLED:
            assert await mgr.cancel_task("late")
        else:
            task.started_at = datetime.now() - timedelta(hours=2)
            assert mgr._terminalize_stale_processing() == [task]
    finally:
        fake.release.set()
        await asyncio.wait_for(worker, timeout=2)

    handler = WebSocketHandler()
    websocket = SimpleNamespace(send=AsyncMock())
    await handler._send_task_status(websocket, "late")
    await handler._handle_task_status_batch(websocket, ["late"])
    single, batch = [json.loads(call.args[0])["data"] for call in websocket.send.await_args_list]
    assert single == batch["items"][0]
    assert single["status"] == terminal.value
    assert single["result"] is None and single["srt_content"] is None
    assert task.result is None and task.srt_content is None
    save.assert_not_awaited()


@pytest.mark.asyncio
async def test_force_refresh_completes_only_after_cache_persist(config_guard, tmp_path, monkeypatch):
    from src.api.websocket_handler import WebSocketHandler
    from src.core.database import DatabaseManager, cache_params_for

    monkeypatch.setattr(config_guard, "default_engine", "funasr")
    monkeypatch.setattr(config_guard, "cache_enabled", True)
    mgr = TaskManager()
    monkeypatch.setattr("src.core.task_manager.task_manager", mgr)
    await _submit(mgr, "success", tmp_path)
    task = mgr.get_task("success")
    assert task.force_refresh
    tag = cache_params_for(task)
    db = DatabaseManager(db_path=str(tmp_path / "cache.db"))
    await db.init_db()
    old_result = _success_result("old").model_copy(update={"file_hash": task.file_hash})
    await db.save_result(old_result, engine=tag)

    fake = _BlockedTranscriber()
    fake.release.set()
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda engine: fake)
    saving, finish_save = asyncio.Event(), asyncio.Event()
    persist = db.save_result

    async def save_result(*args, **kwargs):
        saving.set()
        await finish_save.wait()
        await persist(*args, **kwargs)

    monkeypatch.setattr(db, "save_result", save_result)
    monkeypatch.setattr("src.core.task_manager.db_manager", db)
    handler = WebSocketHandler()
    websocket = SimpleNamespace(send=AsyncMock())
    worker = asyncio.create_task(mgr._process_task("success"))
    try:
        await asyncio.wait_for(saving.wait(), timeout=2)
        cached = await db.get_cached_result(task.file_hash, engine=tag, options=task.options)
        assert cached.task_id == "old"
        await handler._send_task_status(websocket, "success")
        pending = json.loads(websocket.send.await_args.args[0])["data"]
        assert pending["status"] == TaskStatus.PROCESSING.value
        assert pending["result"] is None and task.result is None
        assert await mgr.cancel_task("success") is False
        task.started_at = datetime.now() - timedelta(hours=2)
        assert mgr._terminalize_stale_processing() == []
    finally:
        finish_save.set()
        await asyncio.wait_for(worker, timeout=2)

    await handler._send_task_status(websocket, "success")
    completed = json.loads(websocket.send.await_args.args[0])["data"]
    assert completed["status"] == TaskStatus.COMPLETED.value
    assert completed["result"]["task_id"] == "success"
    cached = await db.get_cached_result(task.file_hash, engine=tag, options=task.options)
    assert cached.task_id == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [TaskStatus.CANCELLED, TaskStatus.TIMED_OUT])
async def test_terminal_task_keeps_file_and_slot_until_engine_finally_exits(
    config_guard, tmp_path, monkeypatch, terminal,
):
    from src.api.http_endpoints import render_prometheus
    from src.api.websocket_handler import WebSocketHandler
    from src.core.config import config

    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path))
    monkeypatch.setattr(config_guard, "default_engine", "funasr")
    monkeypatch.setattr(config_guard, "delete_after_transcription", True)
    mgr = TaskManager()
    monkeypatch.setattr("src.core.task_manager.task_manager", mgr)
    handler = WebSocketHandler()
    monkeypatch.setattr("src.api.websocket_handler.ws_handler", handler)
    fake = _BlockedTranscriber()
    in_finally, leave_finally, next_entered = (asyncio.Event() for _ in range(3))

    class Transcriber:
        async def transcribe(self, **kwargs):
            if kwargs["task_id"] == "next":
                next_entered.set()
                return _success_result("next"), {}
            try:
                return await fake.transcribe(**kwargs)
            finally:
                in_finally.set()
                await leave_finally.wait()

    patches = _patch_runtime(mgr, Transcriber())
    await mgr.start()
    try:
        await _submit(mgr, "held", tmp_path)
        audio = tmp_path / "held.wav"
        old = time.time() - config_guard.orphan_file_grace_seconds - 1
        os.utime(audio, (old, old))
        await asyncio.wait_for(fake.entered.wait(), timeout=2)
        task = mgr.get_task("held")
        if terminal is TaskStatus.CANCELLED:
            assert await mgr.cancel_task("held")
        else:
            task.started_at = datetime.now() - timedelta(hours=2)
            assert mgr._terminalize_stale_processing() == [task]
        assert audio.exists(), "logical terminal state must not unlink active audio"

        fake.release.set()
        await asyncio.wait_for(in_finally.wait(), timeout=2)
        task.completed_at = datetime.now() - timedelta(seconds=config_guard.task_retention_ttl_seconds + 1)
        assert mgr._evict_terminal_tasks() == 1
        assert mgr.get_task("held") is None
        assert await mgr._sweep_orphan_upload_files() == 0
        assert audio.exists()

        handler.upload_sessions["expired"] = {
            "created_at": old - config_guard.upload_session_ttl_seconds,
            "file_hash": task.file_hash, "finalized_file_path": str(audio),
        }
        handler._sweep_upload_sessions()
        assert handler.upload_sessions == {}
        assert audio.exists(), "session cleanup must also honor active execution"

        await _submit(mgr, "next", tmp_path)
        snapshot = mgr.get_metrics_snapshot()
        assert "funasr_tasks_inflight 1" in render_prometheus(snapshot).splitlines()
        assert snapshot["pool_size"] == 1 and snapshot["queue_size"] == 1
        assert not next_entered.is_set()
        leave_finally.set()
        await asyncio.wait_for(next_entered.wait(), timeout=2)
        await _wait_processing_done(mgr)
        assert not audio.exists()
        assert mgr.get_metrics_snapshot()["processing"] == 0
    finally:
        fake.release.set()
        leave_finally.set()
        await mgr.stop()
        _stop_patches(patches)


@pytest.mark.asyncio
@pytest.mark.parametrize("loop_teardown", [False, True])
async def test_shutdown_waits_for_cancelled_tasks_native_reader(config_guard, tmp_path, monkeypatch, loop_teardown):
    monkeypatch.setattr(config_guard, "default_engine", "funasr")
    config_guard.delete_after_transcription = True
    mgr = TaskManager()
    loop = asyncio.get_running_loop()
    reading = asyncio.Event()
    read_finished = asyncio.Event()
    read_contents = []
    release = threading.Event()
    audio = tmp_path / "shutdown.wav"

    def read_audio():
        loop.call_soon_threadsafe(reading.set)
        try:
            assert release.wait(timeout=5)
            read_contents.append(audio.read_bytes())
            return read_contents[0]
        finally:
            loop.call_soon_threadsafe(read_finished.set)

    async def transcribe(**kwargs):
        assert await loop.run_in_executor(None, read_audio) == b"\x00" * 10
        return _success_result("shutdown"), {}

    patches = _patch_runtime(mgr, SimpleNamespace(transcribe=transcribe))
    await mgr.start()
    maintenance = mgr._maintenance_task
    worker, = mgr.workers
    stop = None
    try:
        await _submit(mgr, "shutdown", tmp_path)
        await asyncio.wait_for(reading.wait(), timeout=2)
        assert await mgr.cancel_task("shutdown")
        if loop_teardown:
            await asyncio.wait_for(mgr.stop(drain_timeout=0.01), timeout=1)
            worker.cancel()
            await asyncio.wait_for(worker, timeout=1)
        else:
            stop = asyncio.create_task(mgr.stop())
            await asyncio.gather(maintenance, return_exceptions=True)
            assert not stop.done()
            assert mgr.processing_tasks == 1
        assert audio.exists()
    finally:
        release.set()
        if reading.is_set():
            await asyncio.wait_for(read_finished.wait(), timeout=2)
        await asyncio.wait_for(stop if stop is not None else mgr.stop(), timeout=2)
        _stop_patches(patches)
    assert read_contents == [b"\x00" * 10]
    assert audio.exists() is loop_teardown
    assert mgr.processing_tasks == 0


@pytest.mark.asyncio
async def test_shutdown_drain_timeout_leaves_inference_and_audio_owned(config_guard, tmp_path, monkeypatch):
    monkeypatch.setattr(config_guard, "default_engine", "funasr")
    config_guard.delete_after_transcription = True
    mgr = TaskManager()
    fake = _BlockedTranscriber()
    patches = _patch_runtime(mgr, fake)
    records = []
    sink = logger.add(records.append, level="WARNING", format="{message}")
    await mgr.start()
    worker, = mgr.workers
    try:
        await _submit(mgr, "hung", tmp_path)
        await asyncio.wait_for(fake.entered.wait(), timeout=2)
        assert await mgr.cancel_task("hung")
        await asyncio.wait_for(mgr.stop(drain_timeout=0.01), timeout=1)
        assert not worker.done()
        assert not mgr.is_running
        with pytest.raises(RuntimeError, match="still draining"):
            await mgr.start()
        assert mgr.processing_tasks == 1
        assert (tmp_path / "hung.wav").exists()
        assert any("TASK-WORKER-DRAIN-TIMEOUT" in record for record in records)
    finally:
        fake.release.set()
        await asyncio.wait_for(worker, timeout=2)
        await mgr.stop()
        logger.remove(sink)
        _stop_patches(patches)
    assert not (tmp_path / "hung.wav").exists()
    assert mgr.processing_tasks == 0


@pytest.mark.asyncio
async def test_cancel_timed_out_task_returns_false_without_terminal_count_change(config_guard):
    """cancel_task 遇到看门狗终态返回 False，不能重复计数。"""
    mgr = TaskManager()
    task = await mgr.create_task(
        FileUploadRequest(file_name="timed-out.wav", file_size=10, file_hash="timed-out"),
        task_id="timed-out",
    )
    task.status = TaskStatus.PROCESSING
    task.started_at = datetime.now() - timedelta(seconds=2)
    config_guard.task_max_processing_seconds = 1
    assert mgr._terminalize_stale_processing() == [task]
    terminal_counts = dict(mgr._terminal_counter)

    assert await mgr.cancel_task("timed-out") is False
    assert task.status is TaskStatus.TIMED_OUT
    assert dict(mgr._terminal_counter) == terminal_counts


@pytest.mark.asyncio
async def test_cancel_during_cache_lookup_cannot_become_completed(config_guard, tmp_path):
    """缓存查询 await 期间取消，稍后命中缓存也不能覆盖终态。"""
    mgr = TaskManager()
    task = await mgr.create_task(
        FileUploadRequest(file_name="cache.wav", file_size=10, file_hash="cache-hash"),
        task_id="cache-race",
    )
    audio_path = tmp_path / "cache.wav"
    audio_path.write_bytes(b"\x00" * 10)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _cached_result(*args, **kwargs):
        entered.set()
        await release.wait()
        return _success_result(task.task_id)

    notify_complete = AsyncMock()
    with patch("src.core.task_manager.db_manager") as db:
        db.get_cached_result = AsyncMock(side_effect=_cached_result)
        db.save_result = AsyncMock()
        with patch.object(mgr, "_notify_task_complete", new=notify_complete):
            submit = asyncio.create_task(mgr.submit_task(task.task_id, str(audio_path)))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            assert await mgr.cancel_task(task.task_id) is True
            release.set()
            await asyncio.wait_for(submit, timeout=2.0)

    assert task.status is TaskStatus.CANCELLED
    assert mgr.task_queue.empty()
    assert mgr._terminal_counter[TaskStatus.CANCELLED.value] == 1
    assert mgr._terminal_counter[TaskStatus.COMPLETED.value] == 0
    notify_complete.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_commit_timeout_releases_watchdog_guard(config_guard, tmp_path, monkeypatch):
    """DB 写锁卡死时缓存提交超时释放 _committing_task_ids，不无限屏蔽看门狗或重跑推理。"""
    monkeypatch.setattr(config_guard, "default_engine", "funasr")
    monkeypatch.setattr(config_guard, "cache_enabled", True)
    mgr = TaskManager()
    mgr._cache_commit_timeout = 0.02
    monkeypatch.setattr("src.core.task_manager.task_manager", mgr)
    await _submit(mgr, "commit-timeout", tmp_path)

    fake = _BlockedTranscriber()
    fake.release.set()
    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda engine: fake)
    monkeypatch.setattr(mgr, "_notify_task_progress", AsyncMock())
    monkeypatch.setattr(mgr, "_notify_task_complete", AsyncMock())

    entered = asyncio.Event()
    never = asyncio.Event()
    cancelled = False

    async def hung_save(*args, **kwargs):
        nonlocal cancelled
        entered.set()
        try:
            await never.wait()
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr("src.core.task_manager.db_manager.save_result", hung_save)
    records = []
    sink = logger.add(records.append, level="WARNING", format="{message}")
    worker = asyncio.create_task(mgr._process_task("commit-timeout"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        assert await asyncio.wait_for(worker, timeout=1.0) is False
    finally:
        never.set()
        if not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        logger.remove(sink)

    task = mgr.get_task("commit-timeout")
    assert cancelled is True
    assert "commit-timeout" not in mgr._committing_task_ids
    assert mgr.processing_tasks == 0
    assert task.status is TaskStatus.COMPLETED
    assert fake.calls == 1
    assert any("CACHE-COMMIT-TIMEOUT" in str(record) for record in records)
