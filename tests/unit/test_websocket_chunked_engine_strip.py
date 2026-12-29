"""分片上传 engine 字段归一化：入口选出的有效引擎同样用于 finalize 查缓存。"""
import hashlib
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.core.config import config
from src.models.schemas import TranscribeOptions


@pytest.mark.asyncio
async def test_chunked_upload_request_strips_engine_into_session(tmp_path, monkeypatch):
    handler = WebSocketHandler()
    ws = MagicMock(send=AsyncMock())
    monkeypatch.setattr(config.transcription, "default_engine", "qwen3")
    monkeypatch.setattr("src.api.websocket_handler.tempfile.tempdir", str(tmp_path))

    for raw_engine in ("   ", "", " qwen3 ", None):
        await handler._handle_upload_request(ws, "conn-1", {
            "file_name": "sample.wav", "file_size": 128, "file_hash": "abc123",
            "upload_mode": "chunked", "total_chunks": 1, "force_refresh": True,
            "engine": raw_engine,
        })
        assert len(handler.upload_sessions) == 1
        session = next(iter(handler.upload_sessions.values()))["upload"]
        assert session.request.engine == raw_engine
        assert session.engine == "qwen3"
        await handler._cleanup_upload_session(session.task_id)


async def _assert_finalize_uses_effective_engine(tmp_path, monkeypatch, raw_engine, expected):
    handler = WebSocketHandler()
    ws = MagicMock(send=AsyncMock())
    monkeypatch.setattr(config.transcription, "default_engine", expected)
    monkeypatch.setattr(config.qwen3, "word_align_enabled", False)
    monkeypatch.setattr(config.server, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr("src.api.websocket_handler.tempfile.tempdir", str(tmp_path))
    content = b"chunked-audio-bytes"
    file_hash = hashlib.md5(content).hexdigest()
    lookup = AsyncMock(return_value=None)
    from src.core.database import cache_params

    options = TranscribeOptions()
    expected_engine = cache_params(expected, options)
    with patch("src.core.database.db_manager.get_cached_result", lookup), \
         patch("src.core.task_manager.task_manager") as tm:
        tm.create_task = AsyncMock(return_value=MagicMock(completed_at=None))
        tm.submit_task = AsyncMock(return_value=None)
        await handler._handle_upload_request(ws, "conn-1", {
            "file_name": "sample.wav", "file_size": len(content), "file_hash": file_hash,
            "upload_mode": "chunked", "total_chunks": 1, "engine": raw_engine,
        })
        lookup.assert_awaited_once_with(file_hash, engine=expected_engine, options=options)
        lookup.reset_mock()
        (task_id, state), = handler.upload_sessions.items()
        with open(state["temp_file_path"], "wb") as f:
            f.write(content)
        state["chunks_received"].add(0)
        state["received_chunks"] = 1
        await handler._finalize_chunked_upload(ws, task_id)
        lookup.assert_awaited_once_with(file_hash, engine=expected_engine, options=options)
        assert tm.create_task.await_args.args[0] is state["upload"].request
        tm.submit_task.assert_awaited_once()


@pytest.mark.asyncio
async def test_finalize_cache_lookup_strips_whitespace_engine_to_default(tmp_path, monkeypatch):
    await _assert_finalize_uses_effective_engine(tmp_path, monkeypatch, "   ", "funasr")


@pytest.mark.asyncio
async def test_finalize_cache_lookup_strips_padded_engine(tmp_path, monkeypatch):
    await _assert_finalize_uses_effective_engine(tmp_path, monkeypatch, " qwen3 ", "qwen3")
