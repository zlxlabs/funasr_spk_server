"""Batch 2C-2: 任务消费者数与 Qwen3 池容量对齐。"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.core.task_manager import TaskManager


@pytest.fixture
def cfg_guard():
    from src.core.config import config

    t = config.transcription
    saved = (t.default_engine, t.max_concurrent_tasks, t.qwen3_pool_size)
    yield t
    t.default_engine, t.max_concurrent_tasks, t.qwen3_pool_size = saved


def _pool(size):
    return SimpleNamespace(pool_size=size)


class TestEffectiveConcurrency:
    def test_qwen3_pool_larger_than_consumers_uses_consumers(self, cfg_guard):
        cfg_guard.default_engine = "qwen3"
        cfg_guard.max_concurrent_tasks = 2
        cfg_guard.qwen3_pool_size = 3
        manager = TaskManager()

        with patch("src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber", return_value=_pool(3)):
            assert manager._effective_concurrency() == 2

    def test_qwen3_pool_smaller_than_consumers_uses_pool(self, cfg_guard):
        cfg_guard.default_engine = "qwen3"
        cfg_guard.max_concurrent_tasks = 2
        cfg_guard.qwen3_pool_size = 1
        manager = TaskManager()

        with patch("src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber", return_value=_pool(1)):
            assert manager._effective_concurrency() == 1


class TestWorkerCount:
    @pytest.mark.asyncio
    async def test_start_uses_effective_concurrency_and_warns_on_mismatch(self, cfg_guard):
        cfg_guard.default_engine = "qwen3"
        cfg_guard.max_concurrent_tasks = 2
        cfg_guard.qwen3_pool_size = 1
        manager = TaskManager()

        with patch("src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber", return_value=_pool(1)), \
             patch("src.core.task_manager.logger.warning") as warning:
            await manager.start()
            assert len(manager.workers) == 1
            warning.assert_called_once()
        await manager.stop()

    @pytest.mark.asyncio
    async def test_start_does_not_warn_when_capacity_matches(self, cfg_guard):
        cfg_guard.default_engine = "qwen3"
        cfg_guard.max_concurrent_tasks = 2
        cfg_guard.qwen3_pool_size = 2
        manager = TaskManager()

        with patch("src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber", return_value=_pool(2)), \
             patch("src.core.task_manager.logger.warning") as warning:
            await manager.start()
            assert len(manager.workers) == 2
            warning.assert_not_called()
        await manager.stop()


class TestQueueEstimatesUseEffectiveConcurrency:
    def test_retry_after_and_estimated_wait_use_pool_limited_capacity(self, cfg_guard):
        cfg_guard.default_engine = "qwen3"
        cfg_guard.max_concurrent_tasks = 2
        cfg_guard.qwen3_pool_size = 1
        manager = TaskManager()
        manager._processing_seconds_ema = 100

        with patch("src.core.qwen3_pool_transcriber.get_qwen3_pool_transcriber", return_value=_pool(1)):
            assert manager._compute_retry_after() == 100
            assert manager._estimate_wait_seconds(3) == 200
