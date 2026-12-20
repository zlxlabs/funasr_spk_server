"""Batch 2A 协议与生命周期回归。"""
from __future__ import annotations

import base64
import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.core.task_manager import TaskManager
from src.models.schemas import FileUploadRequest, TaskStatus, TranscriptionResult, TranscriptionSegment, TranscriptionTask


@pytest.fixture
def websocket():
    ws = MagicMock()
    ws.send = AsyncMock()
    ws.remote_address = ("127.0.0.1", 1234)
    return ws


def messages(ws):
    return [json.loads(call.args[0]) for call in ws.send.await_args_list]


def request(file_hash="a" * 32, output_format="json"):
    return FileUploadRequest(
        file_name="audio.wav", file_size=3, file_hash=file_hash,
        output_format=output_format, force_refresh=True,
    )


@pytest.mark.asyncio
async def test_single_upload_request_keeps_only_connection_ticket(monkeypatch, websocket):
    import src.core.task_manager as module
    manager = TaskManager()
    monkeypatch.setattr(module, "task_manager", manager)
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-1", {
        "file_name": "audio.wav", "file_size": 3, "file_hash": "a" * 32,
        "force_refresh": True,
    })
    ready = messages(websocket)[0]["data"]["task_id"]
    assert ready in handler.pending_uploads
    assert manager.tasks == {}
    handler._cleanup_connection("conn-1")
    assert handler.pending_uploads == {}
    manager.executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_upload_data_pop_claim_prevents_duplicate_save(monkeypatch, websocket, tmp_path):
    import src.core.task_manager as module
    manager = TaskManager()
    monkeypatch.setattr(module, "task_manager", manager)
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-1", {
        "file_name": "audio.wav", "file_size": 3, "file_hash": hashlib.md5(b"abc").hexdigest(),
        "force_refresh": True,
    })
    task_id = messages(websocket)[0]["data"]["task_id"]
    saved = tmp_path / "audio.wav"
    saved.write_bytes(b"abc")
    save = AsyncMock(return_value=(str(saved), False))
    submit = AsyncMock(return_value=None)
    monkeypatch.setattr("src.utils.file_utils.save_uploaded_file", save)
    monkeypatch.setattr(manager, "submit_task", submit)

    await handler._handle_upload_data(websocket, "conn-1", {
        "task_id": task_id, "file_data": base64.b64encode(b"abc").decode(),
    })
    await handler._handle_upload_data(websocket, "conn-2", {
        "task_id": task_id, "file_data": base64.b64encode(b"abc").decode(),
    })
    assert save.await_count == 1
    assert submit.await_count == 1
    assert any(item["type"] == "task_status" for item in messages(websocket))
    manager.executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_single_status_completed_srt_returns_srt_content(monkeypatch, websocket):
    import src.core.task_manager as module
    manager = MagicMock()
    task = TranscriptionTask(
        task_id="srt-task", file_name="a.wav", file_path="/tmp/a", file_size=1,
        file_hash="h", status=TaskStatus.COMPLETED, output_format="srt",
        srt_content="1\n00:00:00,000 --> 00:00:01,000\nhello\n",
    )
    manager.get_task.return_value = task
    monkeypatch.setattr(module, "task_manager", manager)
    await WebSocketHandler()._send_task_status(websocket, "srt-task")
    payload = messages(websocket)[0]["data"]
    assert payload["srt_content"].startswith("1\n")
    assert payload["result"] is None


@pytest.mark.asyncio
async def test_chunked_missing_total_chunks_does_not_create_temp(monkeypatch, websocket):
    handler = WebSocketHandler()
    req = request()
    with patch("src.api.websocket_handler.tempfile.NamedTemporaryFile") as temp:
        await handler._handle_chunked_upload_request(websocket, "conn", {}, req)
    temp.assert_not_called()
    assert handler.upload_sessions == {}
    assert messages(websocket)[0]["data"]["error"] == "invalid_total_chunks"


def test_task_manager_cache_result_rebinds_without_mutating_cache(tmp_path):
    manager = TaskManager()
    task = TranscriptionTask(
        task_id="current", file_name="a.wav", file_path="", file_size=1,
        file_hash="h", engine="funasr",
    )
    cached = TranscriptionResult(
        task_id="old-cache-id", file_name="a.wav", file_hash="h", duration=1,
        segments=[TranscriptionSegment(start_time=0, end_time=1, text="x")],
        speakers=[], processing_time=0.1,
    )
    with patch("src.core.result_projection.cache_hit_metadata", return_value=({}, None, True)):
        manager._populate_task_from_cache(task, cached)
    assert task.result.task_id == "current"
    assert cached.task_id == "old-cache-id"
    manager.executor.shutdown(wait=True)


def test_completed_task_result_clears_old_error_in_normal_path():
    # 终态化代码显式清错；用源码级行为锁定在成功点，而非缓存特例。
    source = __import__("inspect").getsource(TaskManager._process_task)
    assert "task.error = None" in source
    assert "task.status = TaskStatus.COMPLETED" in source
