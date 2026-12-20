"""Batch 2A-1：状态单查、重试终态与任务身份/连接绑定契约。"""
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path

import pytest

from src.api.websocket_handler import WebSocketHandler
from src.models.schemas import (
    TaskStatus,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionTask,
)
from src.core.task_manager import TaskManager


def _result(task_id: str) -> TranscriptionResult:
    return TranscriptionResult(
        task_id=task_id,
        file_name="x.wav",
        file_hash="hash-x",
        duration=1.0,
        segments=[TranscriptionSegment(start_time=0, end_time=1, text="hello")],
        speakers=[],
        processing_time=0.1,
    )


def _task(task_id: str, *, output_format: str = "json") -> TranscriptionTask:
    return TranscriptionTask(
        task_id=task_id,
        file_name="x.wav",
        file_path="/tmp/x.wav",
        file_size=1,
        file_hash="hash-x",
        status=TaskStatus.COMPLETED,
        progress=100,
        output_format=output_format,
    )


@pytest.mark.asyncio
async def test_single_status_returns_srt_content_for_completed_task():
    handler = WebSocketHandler()
    task = _task("public-srt", output_format="srt")
    task.srt_content = "1\n00:00:00,000 --> 00:00:01,000\nhello\n"
    task_manager = MagicMock()
    task_manager.get_task.return_value = task
    handler._send_message = AsyncMock()

    with patch("src.core.task_manager.task_manager", task_manager):
        await handler._send_task_status(MagicMock(), task.task_id)

    payload = handler._send_message.await_args.args[2]
    assert payload["srt_content"] == task.srt_content
    assert payload["result"] is None
    assert "segments" not in payload


def test_cache_hit_rebinds_result_without_mutating_shared_cache():
    manager = TaskManager()
    task = _task("public-1")
    cached = _result("internal-cache-id")
    task.options.diarize = True

    manager._populate_task_from_cache(task, cached)

    assert task.result.task_id == "public-1"
    assert cached.task_id == "internal-cache-id"
    assert task.result is not cached


@pytest.mark.asyncio
async def test_finalize_rebinds_current_connection_for_existing_task():
    handler = WebSocketHandler()
    websocket = MagicMock()
    websocket.send = AsyncMock()
    handler.connections["new-conn"] = websocket
    task_manager = MagicMock()
    task_manager.get_task.return_value = _task("task-1")

    with patch("src.core.task_manager.task_manager", task_manager):
        await handler._handle_finalize_upload(websocket, "task-1")

    assert handler.task_connections["task-1"] == {"new-conn"}


@pytest.mark.asyncio
async def test_retry_success_clears_previous_error(monkeypatch):
    manager = TaskManager()
    task = TranscriptionTask(
        task_id="retry-success",
        file_name="x.wav",
        file_path="/tmp/x.wav",
        file_size=1,
        file_hash="hash-x",
        error="MODEL_ERROR",
    )
    manager.tasks[task.task_id] = task
    manager._try_complete_from_cache = AsyncMock(return_value=False)
    manager._notify_task_progress = AsyncMock()
    manager._notify_task_complete = AsyncMock()
    manager._maybe_delete_task_file = AsyncMock()

    class FakeTranscriber:
        async def transcribe(self, **kwargs):
            return _result(task.task_id), {}

    monkeypatch.setattr(
        "src.core.transcriber_dispatch.resolve_transcriber",
        lambda _engine: FakeTranscriber(),
    )
    monkeypatch.setattr("src.core.database.cache_allowed_for", lambda _options: False)

    await manager._process_task(task.task_id)

    assert task.status is TaskStatus.COMPLETED
    assert task.error is None




def test_qwen_worker_rebinds_json_result_to_public_task_id(tmp_path):
    from src.core import qwen3_worker_process as worker

    task_file = tmp_path / "worker_0_internal.task"
    task_file.write_text(
        '{"task_id":"internal-uuid","public_task_id":"public-uuid",'
        '"audio_path":"/tmp/input.wav","source_audio_path":"/tmp/original.wav",'
        '"output_format":"json"}',
        encoding="utf-8",
    )

    class Prepared:
        actual_audio_path = "/tmp/input.wav"
        original_file_hash = None
        original_basename = "original.wav"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Transcriber:
        async def transcribe(self, **kwargs):
            return _result("internal-uuid"), {}

    published = {}

    def publish(path, data):
        published[Path(path).name] = data

    with patch.object(worker, "prepare_qwen3_audio_input", return_value=Prepared()), \
         patch.object(worker, "publish_pickle_result", side_effect=publish):
        worker.process_task(0, Transcriber(), str(task_file), str(tmp_path))

    assert published["worker_0_internal.pkl"]["task_id"] == "internal-uuid"
    assert published["worker_0_internal.pkl"]["result"][0].task_id == "public-uuid"


def test_task_status_response_keeps_optional_srt_field():
    from src.models.schemas import TaskStatusResponse

    response = TaskStatusResponse(
        task_id="srt-task", status=TaskStatus.COMPLETED, progress=100,
        srt_content="srt text",
    )
    assert response.model_dump()["srt_content"] == "srt text"
