"""真实 WebSocket 帧认证：认证通过前不得进入应用消息阶段。"""
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import warnings

from jose import jwt
import pytest
import websockets
from websockets.exceptions import ConnectionClosed

from src.api.websocket_handler import WebSocketHandler
from src.core.config import config
from src.utils.auth import create_access_token


def test_auth_import_does_not_load_passlib(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
import dotenv

dotenv.load_dotenv = lambda: None
import src.utils.auth

loaded = sorted(name for name in sys.modules if name.split('.')[0] == 'passlib')
assert not loaded, loaded
"""],
        cwd=tmp_path,
        env={
            **{key: value for key, value in os.environ.items() if not key.startswith("FUNASR_")},
            "PYTHONPATH": str(project_root),
            "FUNASR_NOTIFICATION_ENABLED": "false",
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("first_frame", ["nested-token", "top-level-token", "no-auth", "bad-token"])
async def test_live_auth_requires_token_in_data(monkeypatch, first_frame):
    """使用真实签名、首帧 JSON 和服务端关闭帧验证准入，不替换认证逻辑。"""
    monkeypatch.setattr(config.auth, "enabled", True)
    monkeypatch.setattr(config.auth, "secret_key", secrets.token_hex(32))
    token = create_access_token({"sub": "ws-test-user"})
    if first_frame == "bad-token":
        # 轮换签名密钥，原 JWT 结构、用户名和有效期均正常，但验签必须失败。
        monkeypatch.setattr(config.auth, "secret_key", secrets.token_hex(32))
    frames = {
        "nested-token": {"type": "auth", "data": {"token": token}},
        "top-level-token": {"type": "auth", "token": token},
        "no-auth": {"type": "upload_request", "data": {
            "file_name": "sample.wav", "file_size": 1, "file_hash": "unused", "token": token,
        }},
        "bad-token": {"type": "auth", "data": {"token": token}},
    }

    handler = WebSocketHandler()
    async with websockets.serve(handler.handle_connection, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with websockets.connect(f"ws://127.0.0.1:{port}/") as ws:
            required = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
            assert required["type"] == "auth_required"
            assert handler.connections == {}
            await ws.send(json.dumps(frames[first_frame]))
            response = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))

            if first_frame == "nested-token":
                assert response["type"] == "auth_success"
                assert response["data"]["user"] == {"username": "ws-test-user"}
                connected = json.loads(await asyncio.wait_for(ws.recv(), timeout=2))
                assert connected["type"] == "connected"
                assert connected["data"]["connection_id"] in handler.connections
            else:
                assert response["type"] == "error"
                assert response["data"]["error"] == "auth_failed"
                with pytest.raises(ConnectionClosed):
                    await asyncio.wait_for(ws.recv(), timeout=2)
                assert handler.connections == {}


@pytest.mark.parametrize(
    ("expires_delta", "expected_minutes"),
    [
        (None, 15),
        (timedelta(minutes=7), 7),
        # Preserve existing truthy `if expires_delta:` fallback behavior.
        (timedelta(0), 15),
    ],
)
def test_create_access_token_uses_aware_utc_without_deprecation(
    monkeypatch, expires_delta, expected_minutes
):
    """create_access_token emits UTC exp matching delta with no auth DeprecationWarning."""
    monkeypatch.setattr(config.auth, "secret_key", secrets.token_hex(32))
    monkeypatch.setattr(config.auth, "access_token_expire_minutes", 15)

    before = datetime.now(timezone.utc)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        token = create_access_token({"sub": "utc-user"}, expires_delta=expires_delta)
    after = datetime.now(timezone.utc)

    auth_deprecations = [
        item for item in caught
        if issubclass(item.category, DeprecationWarning)
        and Path(item.filename).name == "auth.py"
    ]
    assert not auth_deprecations, [str(item.message) for item in auth_deprecations]

    payload = jwt.decode(
        token, config.auth.secret_key, algorithms=[config.auth.algorithm]
    )
    assert payload["sub"] == "utc-user"
    expected_seconds = expected_minutes * 60
    assert int(before.timestamp()) + expected_seconds <= payload["exp"] <= int(after.timestamp()) + expected_seconds
