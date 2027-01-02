"""runtime platform detection 单元测试.

覆盖 detect_runtime() 三个分支:
- darwin → name="mac_ane"
- linux + CUDA libs 在 → name="cuda"
- 其他 → name="cpu"

不真实加载 onnxruntime / sherpa lib, 全部 mock 平台 + 探测函数.
"""
from __future__ import annotations

import sys
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _isolate_runtime_env(monkeypatch):
    """隔离进程环境变量，避免外部 FUNASR_RUNTIME / DIARIZE_BACKEND 污染单测断言."""
    monkeypatch.delenv("FUNASR_RUNTIME", raising=False)
    monkeypatch.delenv("FUNASR_QWEN3_DIARIZE_BACKEND", raising=False)


def test_detect_runtime_returns_mac_on_darwin():
    with patch.object(sys, "platform", "darwin"):
        from src.core.runtime import detect_runtime

        runtime = detect_runtime("")
        assert runtime.name == "mac_ane"


def test_detect_runtime_returns_cuda_when_libs_present_on_linux():
    with patch.object(sys, "platform", "linux"):
        from src.core import runtime as runtime_mod

        with patch.object(runtime_mod, "_has_cuda_runtime_available", return_value=True):
            r = runtime_mod.detect_runtime("")
            assert r.name == "cuda"


def test_detect_runtime_returns_cpu_on_linux_without_cuda_libs():
    with patch.object(sys, "platform", "linux"):
        from src.core import runtime as runtime_mod

        with patch.object(runtime_mod, "_has_cuda_runtime_available", return_value=False):
            r = runtime_mod.detect_runtime("")
            assert r.name == "cpu"


def test_detect_runtime_returns_cpu_on_windows():
    """非 darwin/linux 默认走 cpu, 保守兜底."""
    with patch.object(sys, "platform", "win32"):
        from src.core.runtime import detect_runtime

        r = detect_runtime("")
        assert r.name == "cpu"
        assert r.recommend_diarize_backend() == "ort_cpu"


def test_detect_runtime_force_override_via_env(monkeypatch, tmp_path):
    """FUNASR_RUNTIME=cpu 强制覆盖, 给 dev/CI 留 escape hatch."""
    import src.core.config as config_module
    from src.core.runtime import detect_runtime

    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("FUNASR_RUNTIME", "cpu")
    monkeypatch.setattr(config_module, "config", config_module.Config.load_from_file(path))
    with patch.object(sys, "platform", "darwin"):
        r = detect_runtime()
        assert r.name == "cpu"


# ==================== validate() fail-fast ====================


def test_mac_validate_is_no_op():
    """MacRuntime.validate() 不做任何检查, 保持当前 production 行为 — 任何状态都不 raise."""
    from src.core.runtime import MacRuntime

    MacRuntime().validate()  # 不抛即通过


def test_cpu_validate_is_no_op():
    from src.core.runtime import CpuRuntime

    CpuRuntime().validate()


def test_cuda_validate_raises_when_cuda_ep_missing():
    """CUDA runtime 强制要求 CUDAExecutionProvider 可用, 缺则 fail-fast (替代 ORT silent fallback)."""
    from src.core import runtime as runtime_mod
    from src.core.runtime import CudaRuntime

    with patch.object(
        runtime_mod, "_available_ort_providers", return_value=["CPUExecutionProvider"]
    ):
        with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
            CudaRuntime().validate()


def test_cuda_validate_ok_when_cuda_ep_present():
    from src.core import runtime as runtime_mod
    from src.core.runtime import CudaRuntime

    with patch.object(
        runtime_mod,
        "_available_ort_providers",
        return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ):
        CudaRuntime().validate()  # 不抛即通过


# ==================== recommend_num_threads() — cpu_count 适配 ====================


def test_mac_recommend_num_threads_returns_4():
    """MacRuntime 固定 4 — Mac PoC 验证最优, 不依赖 cpu_count, 防 production 回归."""
    from src.core.runtime import MacRuntime

    assert MacRuntime().recommend_num_threads() == 4


def test_cuda_recommend_num_threads_small_vcpu_returns_2():
    """4 vCPU 上 sherpa num_threads=2 是 short audio sweet spot (60s wall 7.18s)."""
    from src.core import runtime as runtime_mod
    from src.core.runtime import CudaRuntime

    with patch.object(runtime_mod, "_cpu_count", return_value=4):
        assert CudaRuntime().recommend_num_threads() == 2


def test_cuda_recommend_num_threads_big_vcpu_returns_4():
    """≥8 vCPU 上推荐 4 — 长音频 sweet spot, 跟实测 5min wall 28.09s 一致."""
    from src.core import runtime as runtime_mod
    from src.core.runtime import CudaRuntime

    with patch.object(runtime_mod, "_cpu_count", return_value=8):
        assert CudaRuntime().recommend_num_threads() == 4


def test_cpu_recommend_num_threads_small_vcpu_returns_2():
    from src.core import runtime as runtime_mod
    from src.core.runtime import CpuRuntime

    with patch.object(runtime_mod, "_cpu_count", return_value=4):
        assert CpuRuntime().recommend_num_threads() == 2


def test_cpu_recommend_num_threads_big_vcpu_returns_4():
    from src.core import runtime as runtime_mod
    from src.core.runtime import CpuRuntime

    with patch.object(runtime_mod, "_cpu_count", return_value=16):
        assert CpuRuntime().recommend_num_threads() == 4


# ==================== recommend_diarize_backend() — config override ====================


def test_mac_recommend_diarize_backend_returns_ort_cpu():
    from src.core.runtime import MacRuntime

    assert MacRuntime().recommend_diarize_backend() == "ort_cpu"


def test_cuda_recommend_diarize_backend_default_ort_cuda():
    from src.core.runtime import CudaRuntime

    assert CudaRuntime().recommend_diarize_backend() == "ort_cuda"


def test_cpu_recommend_diarize_backend_returns_ort_cpu():
    from src.core.runtime import CpuRuntime

    assert CpuRuntime().recommend_diarize_backend() == "ort_cpu"


def test_recommend_diarize_backend_config_override_forces_ort_cpu_on_cuda():
    from src.core.config import Config

    runtime = Config(runtime="cuda", qwen3={"diarize_backend": "ort_cpu"}).resolve_runtime()
    assert runtime.recommend_diarize_backend() == "ort_cpu"


def test_recommend_diarize_backend_config_override_forces_ort_cuda_on_mac():
    from src.core.config import Config

    runtime = Config(runtime="mac_ane", qwen3={"diarize_backend": "ort_cuda"}).resolve_runtime()
    assert runtime.recommend_diarize_backend() == "ort_cuda"


# ==================== recommend_word_align_provider() — MMS ONNX EP ====================


def test_mac_recommend_word_align_provider_cpu():
    """Mac: MMS CTC-FA ONNX 走 CPUExecutionProvider (ANE 对 wav2vec2 无收益)."""
    from src.core.runtime import MacRuntime

    assert MacRuntime().recommend_word_align_provider() == "CPUExecutionProvider"


def test_cuda_recommend_word_align_provider_cuda():
    """CUDA: MMS ONNX 走 CUDAExecutionProvider, 跟 ASR/diarize 同卡."""
    from src.core.runtime import CudaRuntime

    assert CudaRuntime().recommend_word_align_provider() == "CUDAExecutionProvider"


def test_cpu_recommend_word_align_provider_cpu():
    from src.core.runtime import CpuRuntime

    assert CpuRuntime().recommend_word_align_provider() == "CPUExecutionProvider"


# ==================== describe_runtime() — 启动可观测性 ====================


def test_describe_runtime_includes_name_backend_threads_for_mac():
    """启动日志一行讲清楚 runtime, 给运维快速判断."""
    from src.core.runtime import MacRuntime, describe_runtime

    line = describe_runtime(MacRuntime())
    assert "runtime=mac_ane" in line
    assert "diarize_backend=ort_cpu" in line
    assert "num_threads=4" in line


def test_describe_runtime_for_cuda_runtime():
    from src.core import runtime as runtime_mod
    from src.core.runtime import CudaRuntime, describe_runtime

    with patch.object(runtime_mod, "_cpu_count", return_value=8):
        line = describe_runtime(CudaRuntime())
    assert "runtime=cuda" in line
    assert "diarize_backend=ort_cuda" in line
    assert "num_threads=4" in line


def test_detect_runtime_reads_env_without_importing_config():
    """runtime remains a leaf module when config has not been imported yet."""
    import os
    import subprocess

    env = os.environ.copy()
    env["FUNASR_RUNTIME"] = "cpu"
    env["FUNASR_QWEN3_DIARIZE_BACKEND"] = "ort_cpu"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from src.core.runtime import detect_runtime; "
                "r = detect_runtime(); "
                "assert r.name == 'cpu'; "
                "assert r.recommend_diarize_backend() == 'ort_cpu'; "
                "assert 'src.core.config' not in sys.modules"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_detect_runtime_reads_config_json_and_env_override_without_importing_config(tmp_path):
    """Before config is imported, detect_runtime honors config.json and env overrides identically."""
    import json
    import os
    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "_comment": "ignored",
                "runtime": "mac_ane",
                "qwen3": {"_comment": "ignored", "diarize_backend": "ort_cuda"},
            }
        ),
        encoding="utf-8",
    )
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("FUNASR_")}
    base_env["PYTHONPATH"] = str(repo_root)

    # Case 1: config.json sets non-default runtime and diarize_backend (differs from Linux CPU auto).
    script = (
        "import sys; from pathlib import Path; "
        "import src.core.runtime as rt; "
        "rt.sys.platform = 'linux'; "
        "rt._has_cuda_runtime_available = lambda: False; "
        f"assert rt._DEFAULT_CONFIG_PATH == Path(rt.__file__).resolve().parents[2] / 'config.json'; "
        f"rt._DEFAULT_CONFIG_PATH = Path({str(cfg_file)!r}); "
        "r = rt.detect_runtime(); "
        "assert r.name == 'mac_ane', r; "
        "assert r.recommend_diarize_backend() == 'ort_cuda', r; "
        "assert 'src.core.config' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], env=base_env, cwd=tmp_path, check=True)

    # Case 2: explicit env vars override config.json.
    override_env = dict(base_env)
    override_env["FUNASR_RUNTIME"] = "cpu"
    override_env["FUNASR_QWEN3_DIARIZE_BACKEND"] = "ort_cpu"
    override_script = (
        "import sys; from pathlib import Path; "
        "import src.core.runtime as rt; "
        f"rt._DEFAULT_CONFIG_PATH = Path({str(cfg_file)!r}); "
        "r = rt.detect_runtime(); "
        "assert r.name == 'cpu', r; "
        "assert r.recommend_diarize_backend() == 'ort_cpu', r; "
        "assert 'src.core.config' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", override_script], env=override_env, cwd=tmp_path, check=True)

    # Case 3: explicit empty env vars reset config.json back to auto-detection.
    empty_env = dict(base_env)
    empty_env["FUNASR_RUNTIME"] = ""
    empty_env["FUNASR_QWEN3_DIARIZE_BACKEND"] = ""
    empty_script = (
        "import sys; from pathlib import Path; "
        "import src.core.runtime as rt; "
        "rt.sys.platform = 'linux'; "
        "rt._has_cuda_runtime_available = lambda: False; "
        f"rt._DEFAULT_CONFIG_PATH = Path({str(cfg_file)!r}); "
        "r = rt.detect_runtime(); "
        "assert r.name == 'cpu', r; "
        "assert r.diarize_backend == 'auto', r; "
        "assert 'src.core.config' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", empty_script], env=empty_env, cwd=tmp_path, check=True)
