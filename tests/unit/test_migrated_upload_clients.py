"""Capture the migrated clients' actual WebSocket request and chunk frames."""
import asyncio
import base64
import hashlib
import json
import sys

import pytest
import websockets


@pytest.mark.asyncio
@pytest.mark.parametrize("client_name", [
    "word_align", "diarize", "smoke", "long_audio", "concurrent", "basic", "integration",
])
async def test_migrated_client_sends_a_one_chunk_upload(client_name, tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    content = b"one chunk of audio"
    audio.write_bytes(content)
    observed = []
    result = {"segments": [{"text": "test"}], "speakers": []}
    task_id = "test-task"

    async def peer(ws):
        await ws.send(json.dumps({"type": "connected", "data": {"message": "connected"}}))
        observed.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "upload_ready", "data": {"task_id": task_id}}))
        observed.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "chunk_received", "data": {
            "task_id": task_id, "chunk_index": 0, "status": "received", "progress": 100.0,
        }}))
        await ws.send(json.dumps({"type": "upload_complete", "data": {"task_id": task_id}}))
        await ws.send(json.dumps({"type": "task_complete", "data": {"task_id": task_id, "result": result}}))
        async for frame in ws:
            observed.append(json.loads(frame))

    async def run_client(url):
        if client_name == "word_align":
            from scripts._remote_word_align_probe import request_once

            return (await request_once(url, audio, word_align=True, language="chi", diarize=False))["result"]
        if client_name == "diarize":
            from scripts._remote_diarize_e2e_probe import request_once

            return (await request_once(url, audio, diarize=False))["result"]
        if client_name in {"smoke", "long_audio"}:
            from tests.manual.server import long_audio_concurrent, smoke_qwen3_concurrent

            module = smoke_qwen3_concurrent if client_name == "smoke" else long_audio_concurrent
            monkeypatch.setattr(module, "SERVER_URL", url)
            return (await module.transcribe_one(1, audio))["result"]
        if client_name == "concurrent":
            from tests.manual.server.test_concurrent_transcription import ConcurrentClient

            client = ConcurrentClient(1, url)
            assert await client.connect()
            try:
                response = await client.transcribe_file(str(audio))
            finally:
                await client.disconnect()
            assert response["success"] and response["segments_count"] == len(result["segments"])
            return response["task_id"]
        if client_name == "basic":
            from tests.manual.server.test_server_transcription import ServerTranscriptionTester

            client = ServerTranscriptionTester(url)
            assert await client.connect_to_server()
            try:
                response = await client.upload_file_and_transcribe(str(audio))
            finally:
                await client.disconnect_from_server()
            assert response["test_success"]
            return response["transcription_result"]

        from tests.integration._ws_e2e_common import client_upload_and_wait

        return (await client_upload_and_wait(url, audio))["result"]

    # Two historical manual clients prepend their script root at import time.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    async with websockets.serve(peer, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        received = await asyncio.wait_for(run_client(f"ws://127.0.0.1:{port}"), timeout=5)

    assert received == (task_id if client_name == "concurrent" else result)
    request, chunk = observed
    assert request["type"] == "upload_request"
    request_data = request["data"]
    assert request_data["file_name"] == audio.name
    assert request_data["file_size"] == request_data["chunk_size"] == len(content)
    assert request_data["file_hash"] == hashlib.md5(content).hexdigest()
    assert request_data["upload_mode"] == "chunked"
    assert request_data["total_chunks"] == 1
    if client_name == "word_align":
        assert request_data["word_align"] is True and request_data["language"] == "chi"
    if client_name in {"word_align", "diarize"}:
        assert request_data["diarize"] is False
    assert chunk["type"] == "upload_chunk"
    assert chunk["data"]["task_id"] == task_id
    assert chunk["data"]["chunk_index"] == 0
    assert base64.b64decode(chunk["data"]["chunk_data"], validate=True) == content
