"""scripts/gate-quality 的跨进程入口与 red-on-base 契约测试。"""
from __future__ import annotations

import json
import os
import shutil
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


def test_bootstrap_installs_from_checkout_and_keys_cache_by_all_manifests(tmp_path):
    """Capture the actual uv argv and override file on cold builds and cache hits."""
    repo = tmp_path / "checkout space"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ENTRY, repo / "scripts" / ENTRY.name)
    for manifest in ROOT.glob("requirements*.txt"):
        shutil.copy(manifest, repo)
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "funasr.py").write_text('raise ImportError("force cold gate bootstrap")\n')
    uv = tools / "uv"
    uv.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if args[0] == "venv":
    python = Path(args[1]) / "bin/python"
    python.parent.mkdir()
    python.write_text("#!/bin/bash\\nexit 0\\n")
    python.chmod(0o755)
record = {"args": args, "cwd": os.getcwd()}
if "--override" in args:
    record["overrides"] = Path(args[args.index("--override") + 1]).read_text().splitlines()
with open(os.environ["UV_CAPTURE"], "a") as log:
    log.write(json.dumps(record) + "\\n")
''')
    uv.chmod(0o755)
    capture = tmp_path / "uv.jsonl"
    cache = tmp_path / "fresh cache"
    env = dict(
        os.environ,
        PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
        PYTHONPATH=str(tools),
        XDG_CACHE_HOME=str(cache),
        UV_CAPTURE=str(capture),
    )
    for key in ("GATE_QUALITY_PYTHON", "GATE_RED_ON_BASE_PYTEST_FILES", "GATE_JUNIT_XML"):
        env.pop(key, None)

    def run_gate():
        result = subprocess.run(["bash", f"scripts/{ENTRY.name}"], cwd=repo, env=env,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        return [json.loads(line) for line in capture.read_text().splitlines()]

    cold = run_gate()
    assert len(cold) == 3
    assert run_gate() == cold
    children = sorted(repo.glob("requirements-*.txt"))
    for build, child in enumerate(children, start=2):
        with child.open("a") as manifest:
            manifest.write("\n# Update this platform manifest.\n")
        assert len(run_gate()) == 3 * build, child.name
    assert len(list(cache.glob("funasr-spk-server/gate-venv-py312-*"))) == 1 + len(children)

    pins = ["torch==2.8.0+cpu", "torchaudio==2.8.0+cpu"]
    assert cold[1]["args"][-2:] == pins
    assert cold[2]["overrides"] == pins
    install = cold[2]
    args = install["args"]
    requirements = Path(install["cwd"]) / args[args.index("-r") + 1]
    assert requirements.resolve() == repo / "requirements.txt"
