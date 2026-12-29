"""进程级启动失败契约：异常必须传播为非零退出，且不能发正常关闭通知。"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_original_notification_enabled = os.environ.get("FUNASR_NOTIFICATION_ENABLED")
os.environ["FUNASR_NOTIFICATION_ENABLED"] = "false"
import src.core.config  # noqa: F401 - 在 unit fixture 导入前以隔离配置初始化全局单例
if _original_notification_enabled is None:
    os.environ.pop("FUNASR_NOTIFICATION_ENABLED", None)
else:
    os.environ["FUNASR_NOTIFICATION_ENABLED"] = _original_notification_enabled


@pytest.mark.parametrize("port", ["8767", "0", "not-an-integer"])
def test_config_module_import_is_read_only(tmp_path, port):
    project_root = Path(__file__).resolve().parents[2]
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    env = {
        **{key: value for key, value in os.environ.items() if not key.startswith("FUNASR_")},
        "PYTHONPATH": str(project_root),
        "FUNASR_NOTIFICATION_ENABLED": "false",
        "FUNASR_SERVER_PORT": port,
        "FUNASR_TEMP_DIR": str(tmp_path / "temp"),
        "FUNASR_UPLOAD_DIR": str(blocked / "uploads"),
    }
    result = subprocess.run(
        [sys.executable, "-c", "import src.core.config; print('imported')"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "imported\n"
    assert set(tmp_path.iterdir()) == {blocked}


@pytest.mark.parametrize(
    ("port", "error"),
    [("0", "超出有效范围"), ("not-an-integer", "FUNASR_SERVER_PORT 转换失败")],
)
def test_run_server_rejects_invalid_config_before_creating_directories(tmp_path, port, error):
    project_root = Path(__file__).resolve().parents[2]
    env = {
        **{key: value for key, value in os.environ.items() if not key.startswith("FUNASR_")},
        "FUNASR_NOTIFICATION_ENABLED": "false",
        "FUNASR_SERVER_PORT": port,
        "FUNASR_TEMP_DIR": str(tmp_path / "temp"),
        "FUNASR_DATA_DIR": str(tmp_path / "data"),
        "FUNASR_LOG_DIR": str(tmp_path / "logs"),
    }
    result = subprocess.run(
        [sys.executable, str(project_root / "run_server.py")],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 1
    assert error in result.stderr
    assert not list(tmp_path.iterdir())


def test_startup_failure_exits_nonzero_without_normal_shutdown_notification(tmp_path):
    """经真实 Python 子进程和 main() 公开入口验证启动异常行为。"""
    project_root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(
        """
        import asyncio
        import os
        import signal
        from pathlib import Path
        os.environ["FUNASR_NOTIFICATION_ENABLED"] = "false"
        import src.main as server_main
        from src.core.task_manager import task_manager
        from src.utils import notification

        notifications = []
        async def fail_start(self):
            for key in ("TEMP", "UPLOAD", "MODEL", "DATA", "LOG"):
                assert Path(os.environ[f"FUNASR_{key}_DIR"]).is_dir(), key
            raise RuntimeError("injected startup failure")
        async def stop_tasks():
            return None
        async def capture_notification(title, *args):
            notifications.append(title)

        server_main.signal.signal = lambda *args: None
        server_main.log_platform_info = lambda: None
        server_main.check_system_requirements = lambda: None
        server_main.FunASRServer.start = fail_start
        task_manager.stop = stop_tasks
        notification.send_custom_notification = capture_notification

        try:
            asyncio.run(server_main.main())
        except RuntimeError:
            normal_shutdown_count = sum("已停止" in title for title in notifications)
            print(f"STARTUP_EXCEPTION_PROPAGATED=1 NORMAL_SHUTDOWN_COUNT={normal_shutdown_count}")
            raise
        else:
            normal_shutdown_count = sum("已停止" in title for title in notifications)
            print(f"STARTUP_EXCEPTION_PROPAGATED=0 NORMAL_SHUTDOWN_COUNT={normal_shutdown_count}")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        env={
            **os.environ,
            **{f"FUNASR_{key}_DIR": str(tmp_path / key.lower()) for key in ("TEMP", "UPLOAD", "MODEL", "DATA", "LOG")},
        },
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )

    assert result.returncode != 0
    assert "STARTUP_EXCEPTION_PROPAGATED=1 NORMAL_SHUTDOWN_COUNT=0" in result.stdout, result.stderr
