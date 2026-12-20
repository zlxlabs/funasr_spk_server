"""scripts/gate-quality 的跨进程入口与 red-on-base 契约测试。"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "scripts" / "gate-quality"


def _run_gate(*, files: str | None = None, junit: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GATE_QUALITY_PYTHON"] = sys.executable
    if files is None:
        env.pop("GATE_RED_ON_BASE_PYTEST_FILES", None)
    else:
        env["GATE_RED_ON_BASE_PYTEST_FILES"] = files
    if junit is None:
        env.pop("GATE_RED_ON_BASE_JUNIT", None)
    else:
        env["GATE_RED_ON_BASE_JUNIT"] = str(junit)
    return subprocess.run(
        ["bash", str(ENTRY)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_red_on_base_writes_junit_and_propagates_success(tmp_path):
    """真实 shell 子进程消费环境变量，并把 pytest 字节写入指定 XML。"""
    junit = tmp_path / "reports" / "rob.xml"
    result = _run_gate(files="tests/unit/test_git_hooks.py", junit=junit)

    assert result.returncode == 0, result.stderr
    assert junit.is_file()
    payload = junit.read_text(encoding="utf-8")
    assert "test_pre_push_exists_executable" in payload
    assert payload.startswith("<?xml")


def test_red_on_base_rejects_parent_path_with_exit_two(tmp_path):
    """路径穿越输入必须在启动 pytest 前 fail-loud。"""
    result = _run_gate(files="../foo", junit=tmp_path / "report.xml")

    assert result.returncode == 2
    assert "GATE-QUALITY-INVALID-INPUT" in result.stderr


def test_red_on_base_rejects_missing_junit_path():
    """red-on-base 没有 JUnit 落点时不能静默改跑常规套件。"""
    result = _run_gate(files="tests/unit/test_git_hooks.py")

    assert result.returncode == 2
    assert "GATE-QUALITY-INVALID-INPUT" in result.stderr


def test_gate_quality_has_executable_entrypoint():
    assert ENTRY.is_file()
    assert os.access(ENTRY, os.X_OK)
