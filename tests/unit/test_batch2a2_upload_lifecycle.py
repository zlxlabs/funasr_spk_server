"""Batch 2A-2 上传生命周期回归测试。"""
from __future__ import annotations

import base64
import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.core.task_manager import TaskManager
from src.models.schemas import TaskStatus, TranscriptionTask


@pytest.fixture
def websocket():
    ws = MagicMock()
    ws.send = AsyncMock()
    ws.remote_address = ("127.0.0.1", 1234)
    return ws


def messages(websocket):
    return [json.loads(call.args[0]) for call in websocket.send.await_args_list]


def upload_request(content: bytes = b"audio"):
    return {
        "file_name": "audio.wav",
        "file_size": len(content),
        "file_hash": hashlib.md5(content).hexdigest(),
        "force_refresh": True,
    }


@pytest.fixture
def real_task_manager(monkeypatch):
    """用真实任务存储确认校验失败不会留下 PENDING 任务。"""
    import src.core.task_manager as task_manager_module

    manager = TaskManager()
    monkeypatch.setattr(task_manager_module, "task_manager", manager)
    yield manager
    manager.executor.shutdown(wait=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_data", "error"),
    [
        ("not-base64", "upload_data_error"),
        (base64.b64encode(b"x").decode(), "size_mismatch"),
        (base64.b64encode(b"other").decode(), "hash_mismatch"),
    ],
)
async def test_upload_data_validation_failure_leaves_no_pending_task(
    websocket, real_task_manager, file_data, error
):
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-validate", upload_request())
    task_id = messages(websocket)[-1]["data"]["task_id"]

    await handler._handle_upload_data(
        websocket, "conn-validate", {"task_id": task_id, "file_data": file_data}
    )

    assert real_task_manager.tasks == {}
    assert messages(websocket)[-1]["data"]["error"] == error


@pytest.mark.asyncio
async def test_single_upload_rejects_wrong_engine_before_ticket(websocket, real_task_manager):
    from src.core.config import config

    wrong_engine = "qwen3" if config.transcription.default_engine != "qwen3" else "funasr"
    request = upload_request()
    request["engine"] = wrong_engine
    handler = WebSocketHandler()

    await handler._handle_upload_request(websocket, "conn-engine", request)

    assert messages(websocket)[-1]["type"] == "error"
    assert messages(websocket)[-1]["data"]["error"] == "upload_error"
    assert handler.pending_uploads == {}
    assert real_task_manager.tasks == {}


@pytest.mark.asyncio
async def test_single_upload_request_keeps_only_connection_pending_ticket(websocket):
    """未收到文件数据前不得把空 PENDING 任务写入 TaskManager。"""
    from src.core.task_manager import task_manager

    handler = WebSocketHandler()
    with patch.object(task_manager, "create_task", new=AsyncMock()) as create_task:
        await handler._handle_upload_request(websocket, "conn-1", upload_request())

    create_task.assert_not_awaited()
    assert task_manager.get_task(next(iter(handler.pending_uploads["conn-1"]))) is None
    assert len(handler.pending_uploads["conn-1"]) == 1
    assert messages(websocket)[-1]["type"] == "upload_ready"


@pytest.mark.asyncio
async def test_connection_cleanup_removes_unsubmitted_single_upload_ticket(websocket):
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-1", upload_request())

    handler._cleanup_connection("conn-1")

    assert handler.pending_uploads == {}


@pytest.mark.asyncio
async def test_upload_data_replay_is_idempotent_before_disk_write(websocket):
    """同 task_id 重发只允许一次落盘和入队，既有任务状态通过轮询响应。"""
    from src.core import task_manager as task_manager_module

    content = b"audio"
    task = TranscriptionTask(
        task_id="task-1", file_name="audio.wav", file_path="", file_size=len(content),
        file_hash=hashlib.md5(content).hexdigest(), engine="funasr",
    )
    fake_manager = MagicMock()
    fake_manager.get_task = MagicMock(side_effect=[None, task, task])
    fake_manager.create_task = AsyncMock(return_value=task)
    fake_manager.submit_task = AsyncMock(return_value=None)
    handler = WebSocketHandler()
    with patch.object(task_manager_module, "task_manager", fake_manager), \
         patch("src.utils.file_utils.save_uploaded_file", new=AsyncMock(return_value=("/tmp/a.wav", None))) as save:
        await handler._handle_upload_request(websocket, "conn-1", upload_request(content))
        task_id = messages(websocket)[-1]["data"]["task_id"]
        payload = {"task_id": task_id, "file_data": base64.b64encode(content).decode()}
        await handler._handle_upload_data(websocket, "conn-1", payload)
        await handler._handle_upload_data(websocket, "conn-1", payload)

    save.assert_awaited_once()
    fake_manager.submit_task.assert_awaited_once()
    assert any(message["type"] in {"upload_complete", "task_queued"} for message in messages(websocket))
    assert any(message["type"] == "task_status" for message in messages(websocket))


@pytest.mark.asyncio
async def test_terminal_upload_data_replay_does_not_touch_file(websocket):
    """终态任务重发 upload_data 仅返回已有状态，不解码或落盘。"""
    from src.core import task_manager as task_manager_module

    task = TranscriptionTask(
        task_id="task-terminal", file_name="audio.wav", file_path="", file_size=5,
        file_hash=hashlib.md5(b"audio").hexdigest(), engine="funasr",
    )
    task.status = TaskStatus.COMPLETED
    fake_manager = MagicMock()
    fake_manager.get_task.return_value = task
    handler = WebSocketHandler()
    with patch.object(task_manager_module, "task_manager", fake_manager), \
         patch("src.utils.file_utils.save_uploaded_file", new=AsyncMock()) as save:
        await handler._handle_upload_data(
            websocket, "conn-1", {"task_id": task.task_id, "file_data": "not-base64"}
        )

    save.assert_not_awaited()
    assert messages(websocket)[-1]["type"] == "task_status"


@pytest.mark.asyncio
async def test_chunked_missing_total_chunks_rejected_before_temp_file(websocket):
    handler = WebSocketHandler()
    request = upload_request(b"x")
    request["upload_mode"] = "chunked"
    with patch("src.api.websocket_handler.tempfile.NamedTemporaryFile") as create_temp:
        await handler._handle_upload_request(websocket, "conn-1", request)

    create_temp.assert_not_called()
    assert handler.upload_sessions == {}
    assert messages(websocket)[-1]["type"] == "error"


@pytest.mark.asyncio
async def test_chunked_invalid_total_chunks_rejected_before_temp_file(websocket):
    handler = WebSocketHandler()
    request = upload_request(b"x")
    request.update(upload_mode="chunked", total_chunks=0)
    with patch("src.api.websocket_handler.tempfile.NamedTemporaryFile") as create_temp:
        await handler._handle_upload_request(websocket, "conn-1", request)

    create_temp.assert_not_called()
    assert handler.upload_sessions == {}
    assert messages(websocket)[-1]["type"] == "error"
