"""Batch 2C-1 排队状态：在跑任务必须计入准入提示与等待估计。"""
from unittest.mock import AsyncMock, patch

import pytest

from src.core.task_manager import TaskManager
from src.models.schemas import TaskStatus, TranscriptionTask


def _task(task_id: str) -> TranscriptionTask:
    return TranscriptionTask(
        task_id=task_id,
        file_name=f"{task_id}.wav",
        file_path="",
        file_size=10,
        file_hash=f"hash-{task_id}",
        engine="qwen3",
        status=TaskStatus.PENDING,
    )


@pytest.fixture
def cfg_guard():
    from src.core.config import config

    t = config.transcription
    saved = (t.max_queue_size, t.max_concurrent_tasks, t.default_engine)
    yield t
    (t.max_queue_size, t.max_concurrent_tasks, t.default_engine) = saved


async def _submit(mgr: TaskManager, task_id: str, tmp_path):
    audio = tmp_path / f"{task_id}.wav"
    audio.write_bytes(b"0" * 10)
    mgr.tasks[task_id] = _task(task_id)
    with patch("src.core.task_manager.db_manager") as db:
        db.get_cached_result = AsyncMock(return_value=None)
        return await mgr.submit_task(task_id, str(audio))


@pytest.mark.asyncio
async def test_all_workers_busy_and_empty_queue_reports_task_queued(cfg_guard, tmp_path):
    cfg_guard.default_engine = "funasr"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.max_queue_size = 4
    mgr = TaskManager()
    mgr._active_tasks.update({tid: _task(tid) for tid in ("busy-1", "busy-2")})

    queue_info = await _submit(mgr, "waiting", tmp_path)

    assert queue_info == {
        "queued": True,
        "position": 3,
        "estimated_wait": 90,
    }


@pytest.mark.asyncio
async def test_idle_worker_with_empty_queue_reports_upload_complete(cfg_guard, tmp_path):
    cfg_guard.default_engine = "funasr"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.max_queue_size = 4
    mgr = TaskManager()
    mgr._active_tasks["busy"] = _task("busy")

    queue_info = await _submit(mgr, "starts-now", tmp_path)

    assert queue_info["queued"] is False
    assert queue_info["position"] == 2
    assert queue_info["estimated_wait"] == 45


@pytest.mark.asyncio
async def test_wait_estimate_combines_processing_and_waiting_without_double_counting(
    cfg_guard, tmp_path
):
    cfg_guard.default_engine = "funasr"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.max_queue_size = 4
    mgr = TaskManager()
    mgr._active_tasks["busy"] = _task("busy")
    mgr.task_queue.put_nowait("already-waiting")

    queue_info = await _submit(mgr, "last-in-line", tmp_path)

    assert queue_info["queued"] is True
    assert queue_info["position"] == 3
    assert queue_info["estimated_wait"] == 90
