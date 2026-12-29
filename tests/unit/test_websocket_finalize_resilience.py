"""
高负载队列机制止血 — Lane B: finalize 资源处理 + queue_full 信号

覆盖（红→绿）：
1. queue-full → 发 queue_full 消息(含 retry_after + 兼容 error 字段)，session 保留
2. 非 queue-full 真错误 → session 清理(防泄漏)
3. finalize_upload 幂等：已提交(无 session 但 task 存在) → 回 task_status 不重复提交
4. 轮询 expired vs not_found 区分
5. session TTL sweep + 硬数量上限
6. 提交后错误不删最终文件(错误分级)

mock task_manager / save_uploaded_file / db_manager 隔离。
"""
import asyncio
import hashlib
import shutil
import time
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock, MagicMock

import pytest
from loguru import logger

from src.api.websocket_handler import WebSocketHandler
from src.core.task_manager import QueueFullError


@pytest.fixture
def handler():
    return WebSocketHandler()


@pytest.fixture
def fake_ws():
    ws = MagicMock()
    ws.send = AsyncMock()
    ws.remote_address = ("127.0.0.1", 1234)
    return ws


def setup_session(handler, tmp_path, content=b"hello-world-audio", state="uploading", terms=None):
    """构造一个分片已收齐、hash 匹配的 session（force_refresh 跳过缓存分支）"""
    temp = tmp_path / "chunk.bin"
    temp.write_bytes(content)
    task_id = "task-xyz"
    handler.upload_sessions[task_id] = {
        "task_id": task_id, "file_name": "a.wav", "file_size": len(content),
        "file_hash": hashlib.md5(content).hexdigest(),
        "chunk_size": 1024, "total_chunks": 1, "received_chunks": 1,
        "temp_file_path": str(temp), "chunks_received": {0},
        "output_format": "json", "force_refresh": True,
        "connection_id": "c1", "engine": "qwen3", "language": None,
        "diarize": True, "word_align": None, "terms": list(terms or []),
        "state": state, "created_at": time.time(),
    }
    return task_id, temp


def sent_types(send_msg_mock, send_err_mock):
    """汇总 _send_message / _send_error 发出的消息类型"""
    types = [c.args[1] for c in send_msg_mock.call_args_list if len(c.args) >= 2]
    errs = [c.args[1] for c in send_err_mock.call_args_list if len(c.args) >= 2]
    return types, errs


@pytest.mark.asyncio
async def test_double_finalize_claims_one_real_queue_slot(handler, fake_ws, tmp_path, monkeypatch):
    from src.core.config import config
    from src.core.task_manager import TaskManager

    task_id, _ = setup_session(handler, tmp_path)
    manager = TaskManager()
    monkeypatch.setattr("src.core.task_manager.task_manager", manager)
    monkeypatch.setattr(config.transcription, "default_engine", "qwen3")
    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path / "uploads"))
    submitted = asyncio.Event()
    release = asyncio.Event()
    submit = manager.submit_task

    async def blocked_submit(*args):
        await submit(*args)
        if not submitted.is_set():
            submitted.set()
            await release.wait()

    monkeypatch.setattr(manager, "submit_task", blocked_submit)
    records = []
    sink = logger.add(records.append, format="{message}")
    first = asyncio.create_task(handler._handle_finalize_upload(fake_ws, task_id))
    try:
        await asyncio.wait_for(submitted.wait(), 2)
        await asyncio.wait_for(handler._handle_finalize_upload(MagicMock(send=AsyncMock()), task_id), 2)
    finally:
        release.set()
        await asyncio.wait_for(first, 2)
        logger.remove(sink)
    assert manager.task_queue.qsize() == 1
    assert manager.task_queue.get_nowait() == task_id
    assert any(f"FINALIZE-IN-PROGRESS task_id={task_id}" in record for record in records)


@pytest.mark.asyncio
async def test_queue_full_session_owns_shared_upload_after_cancelled_worker_exits(
    handler, fake_ws, tmp_path, monkeypatch,
):
    from src.core.config import config
    from src.core.task_manager import TaskManager
    from src.models.schemas import FileUploadRequest, TranscriptionResult

    task_id, temp = setup_session(handler, tmp_path)
    session = handler.upload_sessions[task_id]
    manager = TaskManager()
    monkeypatch.setattr("src.core.task_manager.task_manager", manager)
    monkeypatch.setattr("src.api.websocket_handler.ws_handler", handler)
    monkeypatch.setattr(config.transcription, "default_engine", "qwen3")
    monkeypatch.setattr(config.transcription, "max_queue_size", 1)
    monkeypatch.setattr(config.transcription, "delete_after_transcription", True)
    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path))
    active = await manager.create_task(FileUploadRequest(
        file_name="a.wav", file_hash=session["file_hash"], file_size=session["file_size"],
        force_refresh=True,
    ))
    path = tmp_path / f"{active.file_hash}.wav"
    path.write_bytes(temp.read_bytes())
    active.file_path = str(path)
    manager.task_queue.put_nowait("saturated")
    entered, release = asyncio.Event(), asyncio.Event()

    async def transcribe(**kwargs):
        entered.set()
        await release.wait()
        assert path.read_bytes() == temp.read_bytes()
        return TranscriptionResult(
            task_id=active.task_id, file_hash=active.file_hash, file_name="a.wav", duration=1,
            processing_time=1, segments=[], speakers=[],
        ), {}

    monkeypatch.setattr("src.core.transcriber_dispatch.resolve_transcriber", lambda _: SimpleNamespace(transcribe=transcribe))
    worker = asyncio.create_task(manager._process_task(active.task_id))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await handler._handle_finalize_upload(fake_ws, task_id)
        assert session["state"] == "ready" and session["finalized_file_path"] == str(path)
        assert manager.get_task(task_id) is None
        assert await manager.cancel_task(active.task_id)
        assert path.exists()
    finally:
        release.set()
        await asyncio.wait_for(worker, 1)
    assert path.exists(), "queue_full retry still owns the shared path"
    assert manager.task_queue.get_nowait() == "saturated"
    with patch("src.utils.file_utils.publish_file_atomically", side_effect=AssertionError("unexpected republish")):
        await handler._handle_finalize_upload(fake_ws, task_id)
    assert manager.task_queue.get_nowait() == task_id
    assert manager.get_task(task_id).file_path == str(path)
    assert task_id not in handler.upload_sessions


@pytest.mark.asyncio
async def test_failed_queue_full_reply_cannot_clean_up_new_finalize_owner(handler, fake_ws, tmp_path, monkeypatch):
    from src.core.config import config

    task_id, temp = setup_session(handler, tmp_path)
    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path / "uploads"))
    reply, fail_reply, retry, finish_retry = (asyncio.Event() for _ in range(4))

    async def send(_, kind, data):
        if kind == "queue_full":
            reply.set()
            await fail_reply.wait()
            raise ConnectionError("first connection closed")

    async def submit(*_):
        if not reply.is_set():
            raise QueueFullError(retry_after=1, queue_size=1, max_queue_size=1)
        retry.set()
        await finish_retry.wait()

    with patch("src.core.task_manager.task_manager") as manager, \
         patch.object(handler, "_send_message", side_effect=send):
        manager.create_task = AsyncMock(return_value=SimpleNamespace(completed_at=None))
        manager.submit_task = AsyncMock(side_effect=submit)
        first = asyncio.create_task(handler._handle_finalize_upload(fake_ws, task_id))
        await asyncio.wait_for(reply.wait(), 1)
        second = asyncio.create_task(handler._handle_finalize_upload(MagicMock(send=AsyncMock()), task_id))
        try:
            await asyncio.wait_for(retry.wait(), 1)
            fail_reply.set()
            await asyncio.wait_for(first, 1)
            assert handler.upload_sessions[task_id]["state"] == "finalizing"
            assert temp.exists()
        finally:
            fail_reply.set()
            finish_retry.set()
            await asyncio.wait_for(asyncio.gather(first, second), 2)
    assert not temp.exists() and task_id not in handler.upload_sessions


class TestQueueFullMapping:
    @pytest.mark.asyncio
    async def test_queue_full_finalize_retry_preserves_terms_and_reuses_file(
        self, handler, fake_ws, tmp_path, monkeypatch,
    ):
        from src.models.schemas import FileUploadRequest, TranscribeOptions, TranscriptionTask

        task_id, temp = setup_session(handler, tmp_path, terms=["Alpha", "Beta"])
        request = FileUploadRequest(
            file_name="a.wav", file_size=len(b"hello-world-audio"),
            file_hash=hashlib.md5(b"hello-world-audio").hexdigest(),
            engine="qwen3", terms=["Alpha", "Beta"],
        )
        handler.upload_sessions[task_id]["request"] = request
        upload_dir = tmp_path / "uploads"
        monkeypatch.setattr("src.core.config.config.server.upload_dir", str(upload_dir))
        final = upload_dir / f"{request.file_hash}.wav"
        created = []
        created_tasks = []

        async def create_task(req, task_id):
            created.append(req)
            task = TranscriptionTask(
                task_id=task_id, file_name="a.wav", file_path=str(final),
                file_size=10, file_hash=req.file_hash, engine="qwen3",
                options=TranscribeOptions(terms=list(req.terms)),
            )
            created_tasks.append(task)
            return task

        with patch("src.core.task_manager.task_manager") as tm, \
             patch("src.api.websocket_handler.shutil.copyfile", wraps=shutil.copyfile) as copied, \
             patch.object(handler, "_send_message", new=AsyncMock()), \
             patch.object(handler, "_send_error", new=AsyncMock()):
            tm.create_task = AsyncMock(side_effect=create_task)
            tm.submit_task = AsyncMock(side_effect=[
                QueueFullError(retry_after=30, queue_size=20, max_queue_size=20), None,
            ])
            await handler._handle_finalize_upload(fake_ws, task_id)
            assert handler.upload_sessions[task_id]["state"] == "ready"
            assert handler.upload_sessions[task_id]["terms"] == ["Alpha", "Beta"]
            await handler._handle_finalize_upload(fake_ws, task_id)

        assert len(created) == 2
        assert created[0] is created[1]
        assert all(task.options.terms == ["Alpha", "Beta"] for task in created_tasks)
        assert handler.upload_sessions == {}
        assert final.read_bytes() == b"hello-world-audio"
        assert copied.call_count == 1
        assert tm.submit_task.await_count == 2

    @pytest.mark.asyncio
    async def test_queue_full_sends_queue_full_message(self, handler, fake_ws, tmp_path):
        task_id, temp = setup_session(handler, tmp_path)
        from src.models.schemas import TranscriptionTask
        fake_task = TranscriptionTask(task_id=task_id, file_name="a.wav", file_path="",
                                      file_size=10, file_hash="h", engine="qwen3")
        with patch("src.core.task_manager.task_manager") as tm, \
             patch("src.utils.file_utils.save_uploaded_file",
                   new=AsyncMock(return_value=("/tmp/final_a.wav", None))), \
             patch.object(handler, "_send_message", new=AsyncMock()) as sm, \
             patch.object(handler, "_send_error", new=AsyncMock()) as se:
            tm.create_task = AsyncMock(return_value=fake_task)
            tm.submit_task = AsyncMock(side_effect=QueueFullError(
                retry_after=30, queue_size=20, max_queue_size=20))
            await handler._finalize_chunked_upload(fake_ws, task_id)

            types, _ = sent_types(sm, se)
            assert "queue_full" in types
            # 校验 retry_after 在消息里
            qf = next(c for c in sm.call_args_list if c.args[1] == "queue_full")
            assert qf.args[2]["retry_after"] == 30


class TestRealErrorCleansUp:
    @pytest.mark.asyncio
    async def test_non_queue_error_cleans_session(self, handler, fake_ws, tmp_path):
        task_id, temp = setup_session(handler, tmp_path)
        from src.models.schemas import TranscriptionTask
        fake_task = TranscriptionTask(task_id=task_id, file_name="a.wav", file_path="",
                                      file_size=10, file_hash="h", engine="qwen3")
        with patch("src.core.task_manager.task_manager") as tm, \
             patch("src.utils.file_utils.save_uploaded_file",
                   new=AsyncMock(return_value=("/tmp/final_a.wav", None))), \
             patch.object(handler, "_send_message", new=AsyncMock()), \
             patch.object(handler, "_send_error", new=AsyncMock()):
            tm.create_task = AsyncMock(return_value=fake_task)
            tm.submit_task = AsyncMock(side_effect=RuntimeError("模型崩了"))
            await handler._finalize_chunked_upload(fake_ws, task_id)
            # 真错误 → session 清理(防泄漏)
            assert task_id not in handler.upload_sessions
            # 临时文件也清掉
            assert not temp.exists()


class TestFinalizeUploadIdempotent:
    @pytest.mark.asyncio
    async def test_retry_when_already_submitted_returns_status(self, handler, fake_ws):
        """已提交：session 已清，task 仍在 → 回 task_status，不二次提交"""
        from src.models.schemas import TranscriptionTask
        fake_task = TranscriptionTask(task_id="t-sub", file_name="a.wav", file_path="/tmp/a",
                                      file_size=10, file_hash="h", engine="qwen3")
        with patch("src.core.task_manager.task_manager") as tm, \
             patch.object(handler, "_send_message", new=AsyncMock()) as sm, \
             patch.object(handler, "_send_error", new=AsyncMock()):
            tm.get_task = MagicMock(return_value=fake_task)
            tm.submit_task = AsyncMock()
            # 无 session
            await handler._handle_finalize_upload(fake_ws, "t-sub")
            # 不应再调 submit_task
            tm.submit_task.assert_not_called()
            types = [c.args[1] for c in sm.call_args_list if len(c.args) >= 2]
            assert "task_status" in types


class TestPollingExpiredVsNotFound:
    @pytest.mark.asyncio
    async def test_expired_when_evicted(self, handler, fake_ws):
        with patch("src.core.task_manager.task_manager") as tm, \
             patch.object(handler, "_send_error", new=AsyncMock()) as se:
            tm.get_task = MagicMock(return_value=None)
            tm.was_evicted = MagicMock(return_value=True)
            await handler._send_task_status(fake_ws, "gone")
            assert se.call_args.args[1] == "task_expired"

    @pytest.mark.asyncio
    async def test_not_found_when_never_existed(self, handler, fake_ws):
        with patch("src.core.task_manager.task_manager") as tm, \
             patch.object(handler, "_send_error", new=AsyncMock()) as se:
            tm.get_task = MagicMock(return_value=None)
            tm.was_evicted = MagicMock(return_value=False)
            await handler._send_task_status(fake_ws, "never")
            assert se.call_args.args[1] == "task_not_found"


class TestSessionSweep:
    def test_sweep_removes_expired_session(self, handler, tmp_path):
        from src.core.config import config
        temp = tmp_path / "old.bin"; temp.write_bytes(b"x")
        handler.upload_sessions["old"] = {
            "task_id": "old", "temp_file_path": str(temp),
            "created_at": time.time() - (config.transcription.upload_session_ttl_seconds + 100),
        }
        handler._sweep_upload_sessions()
        assert "old" not in handler.upload_sessions
        assert not temp.exists()

    def test_sweep_keeps_fresh_session(self, handler, tmp_path):
        temp = tmp_path / "fresh.bin"; temp.write_bytes(b"x")
        handler.upload_sessions["fresh"] = {
            "task_id": "fresh", "temp_file_path": str(temp),
            "created_at": time.time(),
        }
        handler._sweep_upload_sessions()
        assert "fresh" in handler.upload_sessions
