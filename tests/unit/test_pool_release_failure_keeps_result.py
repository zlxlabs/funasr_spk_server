"""成功结果交付不应被 worker lease 回收失败覆盖。"""
from __future__ import annotations

import asyncio
import json
import pickle
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from loguru import logger

from src.core import file_based_process_pool as pool_module
from src.core.file_based_process_pool import FileBasedProcessPool


@pytest.fixture(autouse=True)
def fast_pool_polling(monkeypatch):
    monkeypatch.setattr(pool_module, "_READY_POLL_INTERVAL_SEC", 0.01)
    monkeypatch.setattr(pool_module, "_RESULT_POLL_INTERVAL_SEC", 0.01)


FAKE_WORKER = Path(__file__).parents[1] / "fixtures/workers/fake_file_pool_worker.py"


@pytest.mark.parametrize("failure", ["reap", "unlink"])
@pytest.mark.asyncio
async def test_success_result_survives_lease_reap_failure(tmp_path, monkeypatch, failure):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_POOL_MODE", "success")
    capture = tmp_path / "capture.json"
    monkeypatch.setenv("FAKE_POOL_CAPTURE", str(capture))
    pool = FileBasedProcessPool(
        pool_size=1,
        worker_entry_script=str(FAKE_WORKER),
        task_dir=str(tmp_path / "tasks"),
    )
    pool._calculate_timeout = MagicMock(return_value=5)
    audio = tmp_path / "input.wav"
    audio.write_bytes(b"audio-bytes")
    await pool.initialize()
    log_messages = []
    sink_id = logger.add(log_messages.append, level="ERROR", format="{message}")

    async def fail_reap(process, force=False):
        raise OSError("injected reap failure")

    original_unlink = Path.unlink
    blocked_task = None

    def fail_task_unlink(path, *args, **kwargs):
        nonlocal blocked_task
        if path.suffix == ".task":
            # 子进程可能在发布结果后未删掉 .task；保留生产者实际发出的字节。
            task_bytes = json.loads(capture.read_text(encoding="utf-8"))["task_bytes"]
            path.write_bytes(bytes.fromhex(task_bytes))
            blocked_task = path
            raise OSError("injected unlink failure")
        return original_unlink(path, *args, **kwargs)

    try:
        with monkeypatch.context() as inject:
            if failure == "reap":
                inject.setattr(pool, "_reap_worker_process", fail_reap)
            else:
                inject.setattr(Path, "unlink", fail_task_unlink)
            result = await pool.generate_with_pool(str(audio))

        assert result["source_basename"] == audio.name
        assert result["worker_id"] == 0
        assert result["worker_pid"] > 0
        assert any(
            "POOL-LEASE-RELEASE-FAILED" in message
            and f"task_id={result['task_id']}" in message
            and "worker_id=0" in message
            and f"OSError('injected {failure} failure')" in message
            for message in log_messages
        )

        next_audio = tmp_path / "next.wav"
        next_audio.write_bytes(b"next-audio")
        next_result = await asyncio.wait_for(pool.generate_with_pool(str(next_audio)), timeout=5)
        assert next_result["source_basename"] == next_audio.name
        assert next_result["worker_id"] == 0
        assert next_result["worker_pid"] != result["worker_pid"]
        if failure == "unlink":
            assert blocked_task.is_file()
            next_capture = json.loads(capture.read_text(encoding="utf-8"))
            worker_argv = next_capture["argv"]
            assert Path(worker_argv[worker_argv.index("--task-dir") + 1]) != blocked_task.parent
            next_payload = json.loads(bytes.fromhex(next_capture["task_bytes"]))
            assert next_payload["task_id"] == next_result["task_id"]
            assert next_payload["source_audio_path"] == str(next_audio)
    finally:
        await pool.cleanup()
        logger.remove(sink_id)


@pytest.mark.asyncio
async def test_failed_result_still_releases_lease_and_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_POOL_MODE", "success")
    pool = FileBasedProcessPool(
        pool_size=1,
        worker_entry_script=str(FAKE_WORKER),
        task_dir=str(tmp_path / "tasks"),
    )
    pool._calculate_timeout = MagicMock(return_value=5)
    audio = tmp_path / "failed.wav"
    audio.write_bytes(b"audio-bytes")
    await pool.initialize()
    original_load = pickle.load

    def load_failed_result(handle):
        result_data = original_load(handle)
        result_data["success"] = False
        result_data["error"] = "injected inference failure"
        return result_data

    monkeypatch.setattr(pool_module.pickle, "load", load_failed_result)
    try:
        with pytest.raises(Exception, match="处理失败: injected inference failure"):
            await pool.generate_with_pool(str(audio))
        assert pool._worker_tasks == {}
    finally:
        await pool.cleanup()
