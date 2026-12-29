"""Exercise the example client's actual serialized upload frames."""
import base64
import hashlib
import json
from unittest.mock import AsyncMock

import pytest

from examples.transcribe_media import MediaTranscriber


@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "total_chunks"), [(2 * 1024 * 1024, 1), (5 * 1024 * 1024 + 1, 6)])
@pytest.mark.parametrize("cached", [False, True])
async def test_example_uses_chunked_upload_for_any_size(tmp_path, size, total_chunks, cached):
    audio = b"x" * size
    path = tmp_path / "sample.wav"
    path.write_bytes(audio)
    result = {"segments": [], "speakers": []}
    completion = {"type": "task_complete", "data": {"task_id": "task", "result": result}}
    client = MediaTranscriber()
    client.websocket = AsyncMock()
    client.websocket.recv.side_effect = [json.dumps(frame) for frame in (
        [completion] if cached else [
            {"type": "upload_ready", "data": {"task_id": "task"}},
            *[{"type": "chunk_received", "data": {}}] * total_chunks,
            completion,
        ]
    )]

    output = await client.transcribe_file(path)

    request, *chunks = [json.loads(call.args[0]) for call in client.websocket.send.await_args_list]
    assert request["type"] == "upload_request"
    assert request["data"]["upload_mode"] == "chunked"
    assert request["data"]["total_chunks"] == total_chunks
    assert request["data"]["file_size"] == size
    assert request["data"]["file_hash"] == hashlib.md5(audio).hexdigest()
    assert output["cached_result"] is cached
    assert output["transcription_result"] == result
    if cached:
        assert chunks == []
    else:
        assert [frame["type"] for frame in chunks] == ["upload_chunk"] * total_chunks
        assert [frame["data"]["chunk_index"] for frame in chunks] == list(range(total_chunks))
        assert all(frame["data"]["task_id"] == "task" for frame in chunks)
        assert b"".join(base64.b64decode(frame["data"]["chunk_data"], validate=True) for frame in chunks) == audio
