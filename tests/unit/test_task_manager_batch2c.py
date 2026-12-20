"""Batch 2C: 有效并发对齐与 processing_tasks 排队契约。"""
from unittest.mock import AsyncMock, patch

import pytest

from src.core.task_manager import TaskManager
from src.models.schemas import FileUploadRequest


@pytest.fixture
def cfg_guard():
    from src.core.config import config

    t = config.transcription
    saved = (
        t.default_engine,
        t.max_concurrent_tasks,
        t.qwen3_pool_size,
        t.max_queue_size,
        t.queue_status_enabled,
    )
    yield t
    (
        t.default_engine,
        t.max_concurrent_tasks,
        t.qwen3_pool_size,
        t.max_queue_size,
        t.queue_status_enabled,
    ) = saved


def _request(task_id: str) -> FileUploadRequest:
    return FileUploadRequest(
        file_name=f"{task_id}.wav", file_size=1, file_hash=f"hash-{task_id}"
    )


@pytest.mark.parametrize(("pool_size", "expected"), [(3, 2), (1, 1)])
def test_effective_concurrency_is_minimum_of_consumers_and_qwen_pool(
    cfg_guard, pool_size, expected
):
    cfg_guard.default_engine = "qwen3"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.qwen3_pool_size = pool_size
    pool = type("Pool", (), {"pool_size": pool_size})()
    with patch(
        "src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber",
        return_value=pool,
    ):
        assert TaskManager()._effective_concurrency() == expected


@pytest.mark.asyncio
async def test_submit_reports_busy_workers_as_queued(cfg_guard, tmp_path):
    cfg_guard.default_engine = "funasr"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.max_queue_size = 10
    mgr = TaskManager()
    mgr.processing_tasks = 2
    await mgr.create_task(_request("new"), task_id="new")
    audio = tmp_path / "new.wav"
    audio.write_bytes(b"x")

    with patch("src.core.task_manager.db_manager") as db:
        db.get_cached_result = AsyncMock(return_value=None)
        info = await mgr.submit_task("new", str(audio))

    assert info == {"queued": True, "position": 3, "estimated_wait": 90}


@pytest.mark.asyncio
async def test_submit_is_immediate_only_when_worker_is_free(cfg_guard, tmp_path):
    cfg_guard.default_engine = "funasr"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.max_queue_size = 10
    mgr = TaskManager()
    mgr.processing_tasks = 1
    await mgr.create_task(_request("new"), task_id="new")
    audio = tmp_path / "new.wav"
    audio.write_bytes(b"x")

    with patch("src.core.task_manager.db_manager") as db:
        db.get_cached_result = AsyncMock(return_value=None)
        info = await mgr.submit_task("new", str(audio))

    assert info["queued"] is False
    assert info["position"] == 2


@pytest.mark.asyncio
async def test_estimated_wait_counts_processing_and_queued_tasks_once(cfg_guard, tmp_path):
    cfg_guard.default_engine = "funasr"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.max_queue_size = 10
    mgr = TaskManager()
    mgr.processing_tasks = 2
    mgr.task_queue.put_nowait("already-waiting")
    await mgr.create_task(_request("new"), task_id="new")
    audio = tmp_path / "new.wav"
    audio.write_bytes(b"x")

    with patch("src.core.task_manager.db_manager") as db:
        db.get_cached_result = AsyncMock(return_value=None)
        info = await mgr.submit_task("new", str(audio))

    assert info["queued"] is True
    assert info["position"] == 4
    assert info["estimated_wait"] == 135


def test_model_error_path_has_no_model_reset_hook():
    assert not hasattr(TaskManager(), "_try_reset_model")


@pytest.mark.asyncio
async def test_start_uses_effective_concurrency_for_consumers(cfg_guard):
    cfg_guard.default_engine = "qwen3"
    cfg_guard.max_concurrent_tasks = 2
    cfg_guard.qwen3_pool_size = 1
    pool = type("Pool", (), {"pool_size": 1})()
    mgr = TaskManager()

    with patch(
        "src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber",
        return_value=pool,
    ):
        await mgr.start()
        try:
            assert len(mgr.workers) == 1
        finally:
            await mgr.stop()
