"""分片上传 engine 字段归一化（strip）单元测试。

锁死分片上传 session 存储与 _finalize_chunked_upload 早返回查缓存路径对 engine 做
.strip()，空白串视为 None 并回退 default_engine，与单文件上传准入归一化一致。
"""
from __future__ import annotations

import hashlib
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.models.schemas import FileUploadRequest


def _make_ws() -> MagicMock:
    ws = MagicMock()
    ws.send = AsyncMock()
    ws.remote_address = ("127.0.0.1", 5678)
    return ws


def _make_chunked_session(tmp_path, *, engine: str | None, output_format: str = "json"):
    content = b"chunked-audio-bytes"
    file_hash = hashlib.md5(content).hexdigest()
    temp_file = tmp_path / "chunk.bin"
    temp_file.write_bytes(content)
    task_id = "task-strip-1"
    return task_id, {
        "task_id": task_id,
        "file_name": "sample.wav",
        "file_size": len(content),
        "file_hash": file_hash,
        "chunk_size": 1024,
        "total_chunks": 1,
        "received_chunks": 1,
        "temp_file_path": str(temp_file),
        "chunks_received": {0},
        "output_format": output_format,
        "force_refresh": False,
        "connection_id": "conn-1",
        "engine": engine,
        "language": None,
        "diarize": True,
        "word_align": None,
        "terms": [],
        "state": "uploading",
        "created_at": time.time(),
    }


@pytest.mark.asyncio
async def test_chunked_upload_request_strips_engine_into_session(tmp_path, monkeypatch):
    """分片上传创建 session 时，空白 engine 存为 None，前后带空白的 engine 去掉空白。"""
    handler = WebSocketHandler()
    ws = _make_ws()
    monkeypatch.setattr("src.core.config.config.transcription.upload_session_max_count", 10)
    monkeypatch.setattr("src.api.websocket_handler.tempfile.NamedTemporaryFile", lambda delete=False: open(tmp_path / f"tmp-{time.time_ns()}", "wb"))

    cases = [
        ("   ", None),
        ("", None),
        (" qwen3 ", "qwen3"),
        (None, None),
    ]
    for raw_engine, expected in cases:
        handler.upload_sessions.clear()
        request = FileUploadRequest(
            file_name="sample.wav",
            file_size=128,
            file_hash="abc123",
            engine=raw_engine,
        )
        with patch.object(handler, "_send_message", new=AsyncMock()):
            await handler._handle_chunked_upload_request(
                ws, "conn-1", {"total_chunks": 1, "chunk_size": 128}, request=request
            )
        assert len(handler.upload_sessions) == 1
        stored_session = next(iter(handler.upload_sessions.values()))
        assert stored_session["engine"] == expected


@pytest.mark.asyncio
async def test_finalize_cache_lookup_strips_whitespace_engine_to_default(tmp_path, monkeypatch):
    """_finalize_chunked_upload 查缓存时，空白 engine 须回退到 default_engine。"""
    handler = WebSocketHandler()
    ws = _make_ws()
    task_id, session = _make_chunked_session(tmp_path, engine="   ")
    handler.upload_sessions[task_id] = session

    monkeypatch.setattr("src.core.config.config.transcription.default_engine", "funasr")
    captured_engines: list[str] = []

    def fake_cache_params(engine, options, output_format):
        captured_engines.append(engine)
        return engine

    with (
        patch("src.core.database.cache_params", side_effect=fake_cache_params),
        patch("src.core.database.db_manager.get_cached_result", new=AsyncMock(return_value=None)),
        patch("src.core.result_projection.cache_hit_metadata", return_value=({}, None, False)),
        patch("src.core.task_manager.task_manager") as tm,
        patch.object(handler, "_send_message", new=AsyncMock()),
        patch.object(handler, "_send_error", new=AsyncMock()),
    ):
        monkeypatch.setattr("src.core.config.config.server.upload_dir", str(tmp_path / "uploads"))
        tm.create_task = AsyncMock(return_value=MagicMock(task_id=task_id))
        tm.submit_task = AsyncMock(return_value=None)
        await handler._finalize_chunked_upload(ws, task_id)

    assert captured_engines == ["funasr"]


@pytest.mark.asyncio
async def test_finalize_cache_lookup_strips_padded_engine(tmp_path, monkeypatch):
    """_finalize_chunked_upload 查缓存时，前后带空白的 engine 须 strip 后传入 cache_params。"""
    handler = WebSocketHandler()
    ws = _make_ws()
    task_id, session = _make_chunked_session(tmp_path, engine=" qwen3 ")
    handler.upload_sessions[task_id] = session

    monkeypatch.setattr("src.core.config.config.transcription.default_engine", "funasr")
    captured_engines: list[str] = []

    def fake_cache_params(engine, options, output_format):
        captured_engines.append(engine)
        return engine

    with (
        patch("src.core.database.cache_params", side_effect=fake_cache_params),
        patch("src.core.database.db_manager.get_cached_result", new=AsyncMock(return_value=None)),
        patch("src.core.result_projection.cache_hit_metadata", return_value=({}, None, False)),
        patch("src.core.task_manager.task_manager") as tm,
        patch.object(handler, "_send_message", new=AsyncMock()),
        patch.object(handler, "_send_error", new=AsyncMock()),
    ):
        monkeypatch.setattr("src.core.config.config.server.upload_dir", str(tmp_path / "uploads"))
        tm.create_task = AsyncMock(return_value=MagicMock(task_id=task_id))
        tm.submit_task = AsyncMock(return_value=None)
        await handler._finalize_chunked_upload(ws, task_id)

    assert captured_engines == ["qwen3"]
