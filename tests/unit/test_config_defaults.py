"""用隔离子进程验证真实配置装配，不继承 pytest 注入的通知开关。"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def repo_and_cwd(tmp_path):
    """复制真实消费者和仓库配置，避免读取开发机的 .env 或写入仓库。"""
    repo = tmp_path / "repo"
    cwd = tmp_path / "outside"
    cwd.mkdir()
    for relative in (
        "src/__init__.py", "src/core/__init__.py", "src/core/config.py",
        "src/core/funasr_perf_config.py",
        # config.py 依赖链 (Card A2): MLX 配置 mixin 拆到独立模块, 临时仓需同步拷贝
        "src/core/qwen3/__init__.py", "src/core/qwen3/mlx_config.py",
        "src/core/config_profiles.py", "src/core/runtime.py",
        "src/core/doctor_config_probe.py", "src/core/doctor_diagnostics.py",
        "scripts/doctor.py", "config.json",
    ):
        dst = repo / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dst)
    return repo, cwd


def _run(repo, cwd, *args, **env):
    """裸环境运行真实导入或 doctor，只传入本条用例所需的环境变量。"""
    return subprocess.run(
        [sys.executable, *args], cwd=cwd,
        env={"PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1", **env},
        capture_output=True, text=True, timeout=15, check=False,
    )


@pytest.mark.parametrize("with_template", [False, True], ids=["bare", "env-example"])
def test_default_assembly_import_and_doctor(repo_and_cwd, with_template):
    """从仓外导入服务配置，且只读 doctor 在两种默认装配下均无配置错误。"""
    repo, cwd = repo_and_cwd
    expected_env_port = None
    if with_template:
        shutil.copyfile(ROOT / ".env.example", repo / ".env")
        expected_env_port = dotenv_values(ROOT / ".env.example")["FUNASR_SERVER_PORT"]

    # python -c 会让 python-dotenv 按交互模式从 cwd 搜索，实际服务使用脚本入口。
    entry = cwd / "import_config.py"
    entry.write_text("""
import json
import os
from src.core.config import config
print(json.dumps([config.notification.enabled, config.server.port, os.getenv('FUNASR_SERVER_PORT')]))
""", encoding="utf-8")
    result = _run(repo, cwd, str(entry))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [False, int(expected_env_port or "8767"), expected_env_port]

    doctor = _run(repo, cwd, str(repo / "scripts" / "doctor.py"), "--json")
    report = json.loads(doctor.stdout)
    assert doctor.returncode in {0, 1}, report
    assert report["errors"] == []


def test_notification_without_webhook_is_rejected(repo_and_cwd):
    """保留显式开启通知时的启动拒绝及 doctor 错误。"""
    repo, cwd = repo_and_cwd
    env = {"FUNASR_NOTIFICATION_ENABLED": "true"}
    result = _run(repo, cwd, "-c", "from src.core.config import config", **env)
    assert result.returncode == 1, result.stderr
    assert "但未设置 FUNASR_WEBHOOK_URL" in result.stderr

    doctor = _run(repo, cwd, str(repo / "scripts" / "doctor.py"), "--json", **env)
    assert doctor.returncode == 2
    assert "configuration_invalid" in json.loads(doctor.stdout)["errors"]


def test_external_cwd_uses_repo_config(repo_and_cwd):
    """默认导入忽略 cwd 的同名文件，并保留仓根真实的批大小、队列上限与 FunASR 推理加速默认字段。"""
    repo, cwd = repo_and_cwd
    (cwd / "config.json").write_text(
        '{"funasr": {"batch_size_s": 1}, "transcription": {"max_queue_size": 2}}',
        encoding="utf-8",
    )
    expected = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    result = _run(repo, cwd, "-c", """
import json
from src.core.config import config
print(json.dumps([
    config.funasr.batch_size_s,
    config.transcription.max_queue_size,
    config.funasr.batch_size_threshold_s,
    config.funasr.punc_split_size,
    config.funasr.spk_batch_size,
    config.funasr.perf_patch_enabled,
]))
""", FUNASR_NOTIFICATION_ENABLED="false")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        expected["funasr"]["batch_size_s"],
        expected["transcription"]["max_queue_size"],
        60,
        20,
        256,
        True,
    ]


def test_explicit_config_path_overrides_default_and_must_exist(repo_and_cwd):
    """显式相对路径仍从 cwd 解析，显式传入同名路径缺失时不可回退。"""
    repo, cwd = repo_and_cwd
    override = cwd / "config.json"
    override.write_text('{"server": {"port": 7890}}', encoding="utf-8")
    args = ("-c", "from src.core.config import Config; print(Config.load_from_file('config.json').server.port)")
    result = _run(repo, cwd, *args, FUNASR_NOTIFICATION_ENABLED="false")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "7890"

    override.unlink()
    result = _run(repo, cwd, *args, FUNASR_NOTIFICATION_ENABLED="false")
    assert result.returncode == 1, result.stderr
    assert "FileNotFoundError" in result.stderr and "config.json" in result.stderr
