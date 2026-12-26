import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from src.core.qwen3_inproc_pool import Qwen3InProcPool


@pytest.mark.asyncio
async def test_cancel_keeps_slot_until_work_finishes(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    @asynccontextmanager
    async def prepare(path):
        yield SimpleNamespace(actual_audio_path=path)

    class Tx:
        async def initialize(self):
            pass

        async def transcribe(self, **kwargs):
            calls.append(kwargs['task_id'])
            started.set()
            await release.wait()
            return kwargs['task_id']

    monkeypatch.setattr('src.core.qwen3_inproc_pool.async_prepare_qwen3_audio_input', prepare)
    monkeypatch.setattr('src.core.qwen3_inproc_pool.apply_prepared_identity', lambda result, *args: result)
    pool = Qwen3InProcPool(1, Tx)
    first = asyncio.create_task(pool.transcribe('a', 'first'))
    await started.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(pool.transcribe('b', 'second'))
    await asyncio.sleep(0.02)
    assert calls == ['first']
    release.set()
    assert await asyncio.wait_for(second, 1) == 'second'
    await pool.cleanup()
