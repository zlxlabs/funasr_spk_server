"""Chunked upload admission, validation, and replay regressions."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.core.task_manager import TaskManager
from src.models.schemas import FileUploadRequest, TaskStatus
from src.utils.file_utils import publish_file_atomically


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
        "upload_mode": "chunked",
        "total_chunks": 1,
        "chunk_size": len(content),
    }


@pytest.fixture
def real_task_manager(monkeypatch, tmp_path):
    from src.core.config import config
    import src.core.task_manager as task_manager_module

    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr("src.api.websocket_handler.tempfile.tempdir", str(tmp_path))
    manager = TaskManager()
    monkeypatch.setattr(task_manager_module, "task_manager", manager)
    return manager


@pytest.mark.asyncio
@pytest.mark.parametrize(("chunk_data", "error", "session_retained"), [
    ("a", "chunk_upload_error", True),
    (base64.b64encode(b"too large").decode(), "upload_error", True),
    (base64.b64encode(b"other").decode(), "file_hash_mismatch", False),
])
async def test_chunk_validation_failure_leaves_no_pending_task(
    websocket, real_task_manager, chunk_data, error, session_retained, tmp_path,
):
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-validate", upload_request())
    task_id = messages(websocket)[-1]["data"]["task_id"]
    staging = Path(handler.upload_sessions[task_id]["temp_file_path"])

    await handler._handle_chunk_upload(websocket, "conn-validate", {
        "task_id": task_id, "chunk_index": 0, "chunk_data": chunk_data,
    })

    assert real_task_manager.tasks == {}
    assert real_task_manager.task_queue.empty()
    assert not (tmp_path / "uploads").exists()
    assert messages(websocket)[-1]["data"]["error"] == error
    assert staging.exists() is session_retained
    if session_retained:
        assert handler.upload_sessions[task_id]["received_chunks"] == 0
        assert staging.read_bytes() == b""
        await handler._cleanup_upload_session(task_id)
    assert handler.upload_sessions == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("declared_size", [4, 6])
async def test_chunked_finalize_rejects_declared_size_mismatch(
    websocket, real_task_manager, tmp_path, declared_size,
):
    handler = WebSocketHandler()
    content = b"audio"
    request = dict(upload_request(content), file_size=declared_size)
    await handler._handle_upload_request(websocket, "conn-size", request)
    task_id = messages(websocket)[-1]["data"]["task_id"]
    staging = Path(handler.upload_sessions[task_id]["temp_file_path"])

    await handler._handle_chunk_upload(websocket, "conn-size", {
        "task_id": task_id, "chunk_index": 0, "chunk_data": base64.b64encode(content).decode(),
    })

    assert messages(websocket)[-1]["type"] == "error"
    assert messages(websocket)[-1]["data"]["error"] == "size_mismatch"
    assert handler.upload_sessions == {}
    assert not staging.exists()
    assert not (tmp_path / "uploads").exists()
    assert real_task_manager.tasks == {}
    assert real_task_manager.task_queue.empty()


@pytest.mark.asyncio
async def test_chunked_upload_rejects_wrong_engine_before_session(websocket, real_task_manager):
    from src.core.config import config

    wrong_engine = "qwen3" if config.transcription.default_engine != "qwen3" else "funasr"
    request = upload_request()
    request["engine"] = wrong_engine
    handler = WebSocketHandler()

    await handler._handle_upload_request(websocket, "conn-engine", request)

    assert messages(websocket)[-1]["type"] == "error"
    assert messages(websocket)[-1]["data"]["error"] == "upload_error"
    assert handler.upload_sessions == {}
    assert real_task_manager.tasks == {}


@pytest.mark.asyncio
async def test_chunked_upload_request_does_not_create_pending_task(websocket, real_task_manager):
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-1", upload_request())

    ready, = messages(websocket)
    assert ready["type"] == "upload_ready"
    task_id = ready["data"]["task_id"]
    assert set(handler.upload_sessions) == {task_id}
    assert handler.upload_sessions[task_id]["received_chunks"] == 0
    assert real_task_manager.tasks == {}
    assert real_task_manager.task_queue.empty()
    await handler._cleanup_upload_session(task_id)


@pytest.mark.asyncio
async def test_connection_cleanup_detaches_but_preserves_resumable_chunk_session(
    websocket, real_task_manager,
):
    handler = WebSocketHandler()
    await handler._handle_upload_request(websocket, "conn-1", upload_request())
    task_id = messages(websocket)[-1]["data"]["task_id"]
    staging = Path(handler.upload_sessions[task_id]["temp_file_path"])

    handler._cleanup_connection("conn-1")

    assert handler.task_connections == {}
    assert set(handler.upload_sessions) == {task_id}
    assert staging.is_file()
    assert real_task_manager.tasks == {}
    await handler._cleanup_upload_session(task_id)


@pytest.mark.asyncio
async def test_finalize_replay_publishes_and_queues_only_once(websocket, real_task_manager):
    handler = WebSocketHandler()
    content = b"audio"
    with patch("src.utils.file_utils.publish_file_atomically", wraps=publish_file_atomically) as publish:
        await handler._handle_upload_request(websocket, "conn-1", upload_request(content))
        task_id = messages(websocket)[-1]["data"]["task_id"]
        await handler._handle_chunk_upload(websocket, "conn-1", {
            "task_id": task_id, "chunk_index": 0, "chunk_data": base64.b64encode(content).decode(),
        })
        await handler._handle_finalize_upload(websocket, task_id)

    publish.assert_called_once()
    assert real_task_manager.task_queue.qsize() == 1
    assert real_task_manager.task_queue.get_nowait() == task_id
    assert Path(real_task_manager.get_task(task_id).file_path).read_bytes() == content
    assert messages(websocket)[-2]["type"] in {"upload_complete", "task_queued"}
    assert messages(websocket)[-1]["type"] == "task_status"


@pytest.mark.asyncio
async def test_terminal_finalize_replay_does_not_touch_file(websocket, real_task_manager, tmp_path):
    path = tmp_path / "completed.wav"
    path.write_bytes(b"audio")
    task = await real_task_manager.create_task(FileUploadRequest(**upload_request()), task_id="task-terminal")
    task.file_path = str(path)
    task.status = TaskStatus.COMPLETED
    handler = WebSocketHandler()

    with patch.object(handler, "_calculate_file_hash") as calculate_hash, \
         patch("src.utils.file_utils.publish_file_atomically") as publish:
        await handler._handle_finalize_upload(websocket, task.task_id)

    calculate_hash.assert_not_called()
    publish.assert_not_called()
    assert path.read_bytes() == b"audio"
    assert real_task_manager.task_queue.empty()
    reply, = messages(websocket)
    assert reply["type"] == "task_status"
    assert reply["data"]["status"] == "completed"


@pytest.mark.asyncio
async def test_chunked_missing_total_chunks_rejected_before_temp_file(websocket):
    handler = WebSocketHandler()
    request = upload_request(b"x")
    del request["total_chunks"]
    with patch("src.api.websocket_handler.tempfile.NamedTemporaryFile") as create_temp:
        await handler._handle_upload_request(websocket, "conn-1", request)

    create_temp.assert_not_called()
    assert handler.upload_sessions == {}
    reply, = messages(websocket)
    assert reply["type"] == "error"
    assert reply["data"]["error"] == "upload_error"


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, -1, True, 1.0, "1"])
async def test_chunked_invalid_total_chunks_rejected_before_temp_file(websocket, count):
    handler = WebSocketHandler()
    request = dict(upload_request(b"x"), total_chunks=count)
    with patch("src.api.websocket_handler.tempfile.NamedTemporaryFile") as create_temp:
        await handler._handle_upload_request(websocket, "conn-1", request)

    create_temp.assert_not_called()
    assert handler.upload_sessions == {}
    reply, = messages(websocket)
    assert reply["type"] == "error"
    assert reply["data"]["error"] == "upload_error"
