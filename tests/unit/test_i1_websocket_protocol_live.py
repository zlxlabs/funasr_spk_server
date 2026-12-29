"""I1 真实 websockets.serve 入口：协议与 capability 绑定。"""
from contextlib import asynccontextmanager
import asyncio
import base64
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import websockets

from src.api import http_endpoints, websocket_handler
from src.api.http_endpoints import HttpEndpoints
from src.api.websocket_handler import WebSocketHandler
from src.core.task_manager import TaskManager
from src.models.schemas import TranscribeOptions, TranscriptionResult, TranscriptionTask


@asynccontextmanager
async def _running_server(monkeypatch):
    from src.core.config import config

    monkeypatch.setattr(config.auth, "enabled", False)
    monkeypatch.setattr(config.notification, "enabled", False)
    monkeypatch.setattr(config.observability, "metrics_enabled", True)
    monkeypatch.setattr(config.transcription, "default_engine", "funasr")
    monkeypatch.setattr(http_endpoints, "detect_runtime", lambda: SimpleNamespace(name="cpu"))
    monkeypatch.setattr(websocket_handler, "detect_runtime", lambda: SimpleNamespace(name="cpu"))
    handler = WebSocketHandler()
    monkeypatch.setattr(websocket_handler, "ws_handler", handler)
    tm = MagicMock(is_running=True)
    tm._maintenance_task = MagicMock()
    tm._maintenance_task.done.return_value = False
    endpoint = HttpEndpoints(tm, MagicMock(), config)
    server = await websockets.serve(
        handler.handle_connection, "127.0.0.1", 0, process_request=endpoint.process_request,
    )
    try:
        yield handler, server.sockets[0].getsockname()[1], config
    finally:
        server.close()
        await server.wait_closed()


async def _receive_type(ws, expected):
    while True:
        message = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
        if message["type"] == expected:
            return message


def _fake_task_manager():
    tasks, requests = {}, []
    tm = MagicMock()

    async def create_task(request, task_id=None):
        task_id = task_id or f"live-{len(tasks)}"
        requests.append(request)
        task = TranscriptionTask(
            task_id=task_id, file_name=request.file_name, file_path="",
            file_size=request.file_size, file_hash=request.file_hash, engine="funasr",
            output_format=request.output_format,
            options=TranscribeOptions(
                language=request.language, diarize=request.diarize,
                word_align=bool(request.word_align), terms=list(request.terms),
            ),
        )
        tasks[task_id] = task
        return task

    tm.create_task = AsyncMock(side_effect=create_task)
    tm.get_task = MagicMock(side_effect=tasks.get)
    tm.submit_task = AsyncMock(return_value=None)
    return tm, tasks, requests


async def _one_chunk_upload(ws, audio, *, file_name, **options):
    request = {
        "file_name": file_name, "file_size": len(audio),
        "file_hash": hashlib.md5(audio).hexdigest(), "force_refresh": True,
        "upload_mode": "chunked", "total_chunks": 1, "chunk_size": len(audio),
        **options,
    }
    await ws.send(json.dumps({"type": "upload_request", "data": request}))
    ready = await _receive_type(ws, "upload_ready")
    task_id = ready["data"]["task_id"]
    await ws.send(json.dumps({
        "type": "upload_chunk",
        "data": {"task_id": task_id, "chunk_index": 0,
                 "chunk_data": base64.b64encode(audio).decode()},
    }))
    await _receive_type(ws, "chunk_received")
    await _receive_type(ws, "upload_complete")
    return task_id


async def _complete_uploaded_task(ws, tm, task_id):
    """只替换模型和缓存写入，实际任务管理器计算并发布结果 metadata。"""
    assert tm.task_queue.qsize() == 1
    assert tm.task_queue.get_nowait() == task_id
    task = tm.get_task(task_id)
    result = TranscriptionResult(
        task_id=task_id, file_name=task.file_name, file_hash=task.file_hash,
        duration=1.0, segments=[], speakers=[], processing_time=0.1,
    )
    transcriber = SimpleNamespace(transcribe=AsyncMock(return_value=(result, [])))
    with patch("src.core.transcriber_dispatch.resolve_transcriber", return_value=transcriber), \
         patch("src.core.task_manager.db_manager.save_result", new_callable=AsyncMock):
        await tm._process_task(task_id)
    completed = await _receive_type(ws, "task_complete")
    assert completed["data"]["task_id"] == task_id
    return completed["data"]["result"]["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("terms", "expected"), [
    (None, []), ([], []), (["Alpha"], ["Alpha"]),
    (["  Ａlpha  ", "Alpha", "Beta"], ["Alpha", "Beta"]),
])
async def test_live_one_chunk_upload_terms_and_http_ws_capabilities(monkeypatch, tmp_path, terms, expected):
    async with _running_server(monkeypatch) as (_handler, port, config):
        tm = TaskManager()
        monkeypatch.setattr(config.server, "upload_dir", str(tmp_path))

        with patch("src.core.task_manager.task_manager", tm), \
             patch.object(tm, "create_task", wraps=tm.create_task) as create_task:
            async with httpx.AsyncClient() as client:
                response = await client.get(f"http://127.0.0.1:{port}/capabilities?probe=ws")
            assert response.status_code == 200
            http_capabilities = response.json()
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
                connected = await _receive_type(ws, "connected")
                assert connected["data"]["capabilities"] == http_capabilities
                options = {} if terms is None else {"terms": terms}
                task_id = await _one_chunk_upload(ws, b"fake-audio", file_name="single.wav", **options)
                assert next(tmp_path.glob("*.wav")).read_bytes() == b"fake-audio"
                metadata = await _complete_uploaded_task(ws, tm, task_id)
                if expected:
                    assert metadata["terms_count"] == len(expected)
                    assert metadata["context_applied"] is True
                else:
                    assert "terms_count" not in metadata
                    assert "context_applied" not in metadata

        assert create_task.await_args.args[0].terms == expected
        assert tm.get_task(task_id).options.terms == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("message_type", "overrides", "error_code", "hint"), [
    ("upload_data", {}, "unknown_message_type", "upload_chunk"),
    ("upload_request", {"total_chunks": 1}, "upload_error", 'upload_mode="chunked"'),
    ("upload_request", {"upload_mode": "single", "total_chunks": 1},
     "upload_error", 'upload_mode="chunked"'),
    ("upload_request", {"upload_mode": "chunked"}, "upload_error", "total_chunks"),
])
async def test_live_rejects_retired_upload_protocol(
    monkeypatch, tmp_path, message_type, overrides, error_code, hint,
):
    async with _running_server(monkeypatch) as (handler, port, _config):
        request = {"file_name": "audio.wav", "file_size": 5,
                   "file_hash": hashlib.md5(b"audio").hexdigest()}
        tm = TaskManager()
        with patch("src.core.task_manager.task_manager", tm), \
             patch("src.api.websocket_handler.tempfile.tempdir", str(tmp_path)), \
             patch("src.core.database.db_manager.get_cached_result", new=AsyncMock(return_value=None)) as cache:
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
                await _receive_type(ws, "connected")
                data = {**request, **overrides} if message_type == "upload_request" else {
                    "task_id": "legacy-ticket", "file_data": base64.b64encode(b"audio").decode(),
                }
                await ws.send(json.dumps({"type": message_type, "data": data}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), 2))
                assert reply["type"] == "error"
                assert reply["data"]["error"] == error_code
                assert hint in reply["data"]["message"]
                if message_type == "upload_data":
                    assert 'upload_mode="chunked"' in reply["data"]["message"]
                cache.assert_not_awaited()
                assert handler.upload_sessions == {}
                assert handler.task_connections == {}
                assert tm.tasks == {}
                assert tm.task_queue.empty()
                assert list(tmp_path.iterdir()) == []

                await ws.send(json.dumps({"type": "upload_request", "data": {
                    **request, "upload_mode": "chunked", "total_chunks": 1,
                    "chunk_size": 5, "force_refresh": True,
                }}))
                reply = json.loads(await asyncio.wait_for(ws.recv(), 2))
                assert reply["type"] == "upload_ready"
                assert reply["data"]["total_chunks"] == 1
                await handler._cleanup_upload_session(reply["data"]["task_id"])


@pytest.mark.asyncio
async def test_live_invalid_terms_returns_protocol_error(monkeypatch):
    async with _running_server(monkeypatch) as (handler, port, _config):
        tm, _tasks, requests = _fake_task_manager()
        with patch("src.core.task_manager.task_manager", tm):
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
                await _receive_type(ws, "connected")
                await ws.send(json.dumps({
                    "type": "upload_request",
                    "data": {"file_name": "bad.wav", "file_size": 1,
                             "file_hash": "bad", "terms": ["x"] * 101,
                             "upload_mode": "chunked", "total_chunks": 1},
                }))
                error = await _receive_type(ws, "error")
                assert error["data"]["error"] == "invalid_terms"
                assert error["data"]["reason"] == "too_many_raw_items"
        assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("overrides", "expected_type", "lookup"), [
    ({}, "task_complete", True),
    ({"output_format": "srt"}, "task_complete", True),
    ({"force_refresh": True}, "upload_ready", False),
    ({"terms": ["Alpha"]}, "upload_ready", False),
    ({"engine": "qwen3"}, "error", False),
])
async def test_live_chunked_request_checks_cache_before_receiving_chunks(
    monkeypatch, tmp_path, overrides, expected_type, lookup,
):
    async with _running_server(monkeypatch) as (handler, port, config):
        monkeypatch.setattr(config.transcription, "upload_session_max_count", 0 if lookup else 1)
        cached = TranscriptionResult(
            task_id="cached-task", file_name="old.wav", file_hash="known-hash",
            duration=1.0, segments=[], speakers=[], processing_time=0.1,
        )
        get_cached = AsyncMock(return_value=cached)
        tm = TaskManager()
        with patch("src.core.database.db_manager.get_cached_result", get_cached), \
             patch("src.core.task_manager.task_manager", tm), \
             patch("src.api.websocket_handler.tempfile.tempdir", str(tmp_path)):
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
                await _receive_type(ws, "connected")
                await ws.send(json.dumps({"type": "upload_request", "data": {
                    "file_name": "requested.wav", "file_size": 10, "file_hash": "known-hash",
                    "upload_mode": "chunked", "total_chunks": 1, "chunk_size": 10,
                    **overrides,
                }}))
                # The very first reply must be terminal on a hit; this client never sends chunks.
                reply = json.loads(await asyncio.wait_for(ws.recv(), 2))
                assert reply["type"] == expected_type
                if lookup:
                    result = reply["data"]["result"]
                    assert result["file_name"] == "requested.wav"
                    assert result["file_hash"] == "known-hash"
                    assert result["metadata"]["engine"] == "funasr"
                    assert reply["data"]["task_id"] != cached.task_id
                    if overrides.get("output_format") == "srt":
                        assert result["format"] == "srt"
                    assert handler.upload_sessions == {}
                    assert handler.task_connections == {}
                    assert list(tmp_path.iterdir()) == []
                elif expected_type == "upload_ready":
                    task_id = reply["data"]["task_id"]
                    assert task_id in handler.upload_sessions
                    await handler._cleanup_upload_session(task_id)
                else:
                    assert reply["data"]["error"] == "upload_error"
        assert tm.tasks == {}
        assert tm.task_queue.empty()
        if lookup:
            get_cached.assert_awaited_once_with("known-hash", engine="funasr", options=TranscribeOptions())
        else:
            get_cached.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_chunked_upload_terms_reach_finalize(monkeypatch, tmp_path):
    async with _running_server(monkeypatch) as (handler, port, config):
        tm = TaskManager()
        audio = b"chunk-audio"
        monkeypatch.setattr(config.server, "upload_dir", str(tmp_path))

        with patch("src.core.task_manager.task_manager", tm), \
             patch.object(tm, "create_task", wraps=tm.create_task) as create_task, \
             patch.object(tm, "submit_task", wraps=tm.submit_task) as submit_task:
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
                await _receive_type(ws, "connected")
                await ws.send(json.dumps({"type": "upload_request", "data": {
                    "file_name": "chunk.wav", "file_size": len(audio),
                    "file_hash": hashlib.md5(audio).hexdigest(), "force_refresh": True,
                    "upload_mode": "chunked", "total_chunks": 1,
                    "chunk_size": len(audio), "terms": ["Alpha"],
                }}))
                ready = await _receive_type(ws, "upload_ready")
                task_id = ready["data"]["task_id"]
                await ws.send(json.dumps({"type": "upload_chunk", "data": {
                    "task_id": task_id, "chunk_index": 0,
                    "chunk_data": base64.b64encode(audio).decode(),
                    "chunk_hash": hashlib.md5(audio).hexdigest(),
                }}))
                await _receive_type(ws, "chunk_received")
                await _receive_type(ws, "upload_complete")
                metadata = await _complete_uploaded_task(ws, tm, task_id)
                assert metadata["terms_count"] == 1
                assert metadata["context_applied"] is True
        assert create_task.await_args.args[0].terms == ["Alpha"]
        assert tm.get_task(task_id).options.terms == ["Alpha"]
        assert submit_task.await_count == 1
        assert handler.upload_sessions == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("output_format", ["json", "srt"])
async def test_live_reconnect_reads_original_task_result_after_disconnect(
    monkeypatch, tmp_path, output_format,
):
    """真实 socket 断开不取消任务，重连后 batch 查询取回对应格式的终态。"""
    from src.models.schemas import TaskStatus, TranscriptionSegment

    async with _running_server(monkeypatch) as (handler, port, config):
        tm, tasks, _requests = _fake_task_manager()
        audio = b"reconnect-audio"
        monkeypatch.setattr(config.server, "upload_dir", str(tmp_path))

        with patch("src.core.task_manager.task_manager", tm):
            async with websockets.connect(f"ws://127.0.0.1:{port}/") as first_ws:
                await _receive_type(first_ws, "connected")
                task_id = await _one_chunk_upload(
                    first_ws, audio, file_name="reconnect.wav", output_format=output_format,
                )

                # 模拟 worker 已接手任务后客户端掉线，任务对象仍处于 PROCESSING。
                tasks[task_id].status = TaskStatus.PROCESSING

            assert tasks[task_id].status == TaskStatus.PROCESSING
            assert tm.create_task.await_count == 1
            assert tm.submit_task.await_count == 1
            tm.cancel_task.assert_not_called()

            async with websockets.connect(f"ws://127.0.0.1:{port}/") as resumed_ws:
                await _receive_type(resumed_ws, "connected")
                query = json.dumps({"type": "task_status_batch", "data": {"task_ids": [task_id]}})
                await resumed_ws.send(query)
                processing_response = await _receive_type(resumed_ws, "task_status_batch")
                processing_item, = processing_response["data"]["items"]
                assert processing_item["task_id"] == task_id
                assert processing_item["status"] == "processing"
                assert processing_item["result"] is None
                assert processing_item["srt_content"] is None

                if output_format == "json":
                    tasks[task_id].result = TranscriptionResult(
                        task_id=task_id,
                        file_name="reconnect.wav",
                        file_hash=hashlib.md5(audio).hexdigest(),
                        duration=1.0,
                        segments=[TranscriptionSegment(
                            start_time=0.0, end_time=1.0, text="recovered",
                        )],
                        speakers=[],
                        processing_time=0.1,
                        metadata={"engine": "funasr"},
                    )
                    original_result = tasks[task_id].result.model_dump(mode="json")
                else:
                    original_result = "1\n00:00:00,000 --> 00:00:01,000\nrecovered\n"
                    tasks[task_id].srt_content = original_result
                tasks[task_id].progress = 100.0
                tasks[task_id].status = TaskStatus.COMPLETED

                await resumed_ws.send(query)
                response = await _receive_type(resumed_ws, "task_status_batch")

        item, = response["data"]["items"]
        assert item["task_id"] == task_id
        assert item["status"] == "completed"
        if output_format == "json":
            assert item["result"] == original_result
            assert item["srt_content"] is None
        else:
            assert item["srt_content"] == original_result
            assert item["result"] is None
        assert tm.create_task.await_count == 1
        assert tm.submit_task.await_count == 1
        tm.cancel_task.assert_not_called()
