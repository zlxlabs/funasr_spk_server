"""
PR1 — websocket_handler engine 字段透传测试

验证：
1. 分片准入：cache 查询时把 engine 传给 db_manager
2. 分片上传：session 字典记录 engine
3. 分片上传完成：提交时沿用原始 FileUploadRequest
"""
from unittest.mock import patch, AsyncMock, MagicMock

import pytest

from src.api.websocket_handler import UploadSession, WebSocketHandler
from src.core.database import cache_params
from src.models.schemas import FileUploadRequest, TranscribeOptions, TranscriptionTask


@pytest.fixture
def handler():
    return WebSocketHandler()


@pytest.fixture
def fake_websocket():
    ws = MagicMock()
    ws.send = AsyncMock()
    ws.remote_address = ("127.0.0.1", 1234)
    return ws


class TestChunkedUploadSessionCapturesEngine:
    @pytest.mark.asyncio
    async def test_session_captures_engine_field(self, handler: WebSocketHandler, fake_websocket, monkeypatch):
        monkeypatch.setattr("src.core.config.config.transcription.default_engine", "qwen3")
        data = {
            "file_name": "x.wav",
            "file_size": 10000,
            "file_hash": "h-x",
            "total_chunks": 1,
            "engine": "qwen3", "upload_mode": "chunked", "force_refresh": True,
        }
        await handler._handle_upload_request(fake_websocket, "conn-1", data)
        assert len(handler.upload_sessions) == 1
        session = next(iter(handler.upload_sessions.values()))["upload"]
        assert session.request.engine == "qwen3"
        assert session.engine == "qwen3"
        await handler._cleanup_upload_session(session.task_id)

    @pytest.mark.asyncio
    async def test_session_engine_defaults_to_none_when_missing(self, handler: WebSocketHandler, fake_websocket):
        data = {
            "file_name": "x.wav",
            "file_size": 10000,
            "file_hash": "h-x",
            "total_chunks": 1, "upload_mode": "chunked", "force_refresh": True,
        }
        await handler._handle_upload_request(fake_websocket, "conn-1", data)
        session = next(iter(handler.upload_sessions.values()))["upload"]
        assert session.request.engine is None
        await handler._cleanup_upload_session(session.task_id)


class TestChunkedAdmissionCacheLookupPassesEngine:
    @pytest.mark.asyncio
    async def test_cache_lookup_includes_engine_from_request(
        self, handler: WebSocketHandler, fake_websocket, monkeypatch
    ):
        """The request's effective engine must be used for early cache lookup."""
        from src.core.config import config
        monkeypatch.setattr(config.transcription, "default_engine", "qwen3")
        data = {
            "file_name": "x.wav",
            "file_size": 100,
            "file_hash": "h-1",
            "engine": "qwen3",
            "force_refresh": False,
            "upload_mode": "chunked",
            "total_chunks": 1,
        }
        with patch("src.core.database.db_manager") as mock_db:
            mock_db.get_cached_result = AsyncMock(return_value=None)
            await handler._handle_upload_request(fake_websocket, "conn-1", data)

            mock_db.get_cached_result.assert_awaited_once_with(
                "h-1", engine=cache_params("qwen3", TranscribeOptions()), options=TranscribeOptions(),
            )
        task_id, = handler.upload_sessions
        await handler._cleanup_upload_session(task_id)


@pytest.mark.asyncio
async def test_nonempty_terms_skip_chunked_admission_cache_lookup(handler, fake_websocket):
    data = {"file_name": "x.wav", "file_size": 100, "file_hash": "h-terms", "terms": ["Alpha"],
            "upload_mode": "chunked", "total_chunks": 1}
    with patch("src.core.database.db_manager") as mock_db, \
         patch("src.core.database.cache_params") as params:
        mock_db.get_cached_result = AsyncMock(return_value=None)
        await handler._handle_upload_request(fake_websocket, "conn-terms", data)
    mock_db.get_cached_result.assert_not_called()
    params.assert_not_called()
    task_id, = handler.upload_sessions
    assert handler.upload_sessions[task_id]["upload"].options.terms == ["Alpha"]
    await handler._cleanup_upload_session(task_id)


@pytest.mark.asyncio
async def test_nonempty_terms_skip_chunked_finalize_cache_lookup(handler, fake_websocket, tmp_path):
    temp_file = tmp_path / "chunks.bin"
    temp_file.write_bytes(b"x")
    request = FileUploadRequest(file_name="x.wav", file_size=1, file_hash="h-terms", terms=["Alpha"])
    task = TranscriptionTask(task_id="t-ch-terms", file_name="x.wav", file_path="", file_size=1,
                             file_hash="h-terms", options=TranscribeOptions(terms=["Alpha"]))
    handler.upload_sessions["t-ch-terms"] = {
        "upload": UploadSession("t-ch-terms", request, "funasr", TranscribeOptions(terms=["Alpha"])),
        "temp_file_path": str(temp_file), "finalized_file_path": str(temp_file),
        "state": "uploading", "received_chunks": 1, "total_chunks": 1,
    }
    with patch.object(handler, "_calculate_file_hash", return_value="h-terms"), \
         patch.object(handler, "_cleanup_upload_session", new=AsyncMock()), \
         patch("src.core.database.db_manager") as db, \
         patch("src.core.database.cache_params") as params, \
         patch("src.core.task_manager.task_manager") as mock_tm:
        db.get_cached_result = AsyncMock(return_value=None)
        mock_tm.create_task = AsyncMock(return_value=task)
        mock_tm.submit_task = AsyncMock(return_value=None)
        await handler._finalize_chunked_upload(fake_websocket, "t-ch-terms")
    mock_tm.create_task.assert_awaited_once_with(request, task_id="t-ch-terms")
    db.get_cached_result.assert_not_called()
    params.assert_not_called()
