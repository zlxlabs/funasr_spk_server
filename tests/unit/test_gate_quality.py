"""scripts/gate-quality 的跨进程入口与 red-on-base 契约测试。"""
from __future__ import annotations

import json
import os
import shlex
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
    funasr_pkg = tools / "funasr"
    (funasr_pkg / "auto").mkdir(parents=True)
    (funasr_pkg / "__init__.py").write_text("")
    (funasr_pkg / "auto" / "__init__.py").write_text("")
    (funasr_pkg / "auto" / "auto_model.py").write_text('raise ImportError("force cold gate bootstrap")\n')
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


def _make_isolated_runtime_python(
    base_dir: Path,
    bin_dir: Path,
    name: str,
    *,
    with_auto_model: bool,
    capture_path: Path | None = None,
) -> Path:
    """Create a stub Python executable isolated from host site-packages via -S."""
    site_dir = base_dir / f"{name}_site"
    funasr_dir = site_dir / "funasr"
    funasr_dir.mkdir(parents=True)
    (funasr_dir / "__init__.py").write_text('"""Minimal shell package without funasr.auto."""\n')
    if with_auto_model:
        auto_dir = funasr_dir / "auto"
        auto_dir.mkdir()
        (auto_dir / "__init__.py").write_text("")
        (auto_dir / "auto_model.py").write_text("")
    (site_dir / "torch.py").write_text("")
    if capture_path is None:
        (site_dir / "pytest.py").write_text("if __name__ == '__main__':\n    raise SystemExit(0)\n")
    else:
        (site_dir / "pytest.py").write_text(
            "import json, os, sys\n"
            "if __name__ == '__main__':\n"
            f"    with open({str(capture_path)!r}, 'a', encoding='utf-8') as f:\n"
            "        f.write(json.dumps({'python': sys.argv[0], 'tag': "
            f"{name!r}"
            ", 'openblas': os.environ.get('OPENBLAS_NUM_THREADS'), 'argv': sys.argv[1:]}) + '\\n')\n"
            "    raise SystemExit(0)\n"
        )
    launcher = base_dir / f"{name}_launcher.py"
    launcher.write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(site_dir)!r})\n"
        "args = sys.argv[1:]\n"
        "if args[:1] == ['-c']:\n"
        "    sys.argv = ['-c', *args[2:]]\n"
        "    exec(compile(args[1], '<string>', 'exec'), {'__name__': '__main__'})\n"
        "elif args[:2] == ['-m', 'pytest']:\n"
        "    sys.argv = ['pytest', *args[2:]]\n"
        "    runpy.run_module('pytest', run_name='__main__')\n"
        "else:\n"
        "    raise SystemExit(f'unexpected args: {args}')\n"
    )
    bin_dir.mkdir(parents=True, exist_ok=True)
    wrapper = bin_dir / name
    wrapper.write_text(
        f"#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -S {shlex.quote(str(launcher))} \"$@\"\n"
    )
    wrapper.chmod(0o755)
    return wrapper


def test_select_python_rejects_empty_shell_funasr_and_sets_openblas_default(tmp_path):
    """Reject a venv with only funasr/__init__.py and propagate OPENBLAS_NUM_THREADS."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(ENTRY, repo / "scripts" / ENTRY.name)
    capture = tmp_path / "pytest_calls.jsonl"
    # repo/venv has pytest, torch, and an empty-shell funasr/__init__.py (no funasr.auto).
    _make_isolated_runtime_python(
        tmp_path / "shell_rt", repo / "venv" / "bin", "python",
        with_auto_model=False, capture_path=capture,
    )
    # PATH python3 has funasr.auto.auto_model and should be selected instead.
    good_bin = tmp_path / "good_bin"
    _make_isolated_runtime_python(
        tmp_path / "good_rt", good_bin, "python3",
        with_auto_model=True, capture_path=capture,
    )
    env = dict(os.environ, PATH=f"{good_bin}{os.pathsep}{os.environ['PATH']}")
    for key in ("GATE_QUALITY_PYTHON", "GATE_RED_ON_BASE_PYTEST_FILES", "GATE_JUNIT_XML", "OPENBLAS_NUM_THREADS"):
        env.pop(key, None)

    res_default = subprocess.run(
        ["bash", f"scripts/{ENTRY.name}"], cwd=repo, env=env,
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert res_default.returncode == 0, res_default.stderr

    env_override = dict(env, OPENBLAS_NUM_THREADS="4")
    res_override = subprocess.run(
        ["bash", f"scripts/{ENTRY.name}"], cwd=repo, env=env_override,
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert res_override.returncode == 0, res_override.stderr

    calls = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
    assert [c["tag"] for c in calls] == ["python3", "python3"]
    assert calls[0]["openblas"] == "1"
    assert calls[1]["openblas"] == "4"
