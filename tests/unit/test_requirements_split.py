"""Keep platform install graphs isolated and the compatibility entry usable."""

from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]


def read_manifest(path, parents=()):
    assert path not in parents, f"Recursive requirements include: {(*parents, path)}"
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("-r "):
            child = (path.parent / line[3:].strip()).resolve()
            names.update(read_manifest(child, (*parents, path)))
        elif line:
            names.add(canonicalize_name(Requirement(line).name))
    return names


def test_retired_packages_are_not_declared_in_any_manifest():
    retired = {"sherpa-onnx", "passlib", "bcrypt", "aioredis", "python-multipart"}
    for manifest in ROOT.glob("requirements*.txt"):
        assert retired.isdisjoint(read_manifest(manifest)), manifest.name


def test_cuda_install_graph_cannot_replace_gpu_ort():
    packages = read_manifest(ROOT / "requirements-cuda.txt")
    assert "onnxruntime-gpu" in packages
    assert packages.isdisjoint({"onnxruntime", "ctc-forced-aligner"})


def test_compatibility_entry_includes_cpu_and_dev():
    cpu = read_manifest(ROOT / "requirements-cpu.txt")
    dev = read_manifest(ROOT / "requirements-dev.txt")
    compat = read_manifest(ROOT / "requirements.txt")
    assert {"funasr", "modelscope", "torch", "torchaudio", "onnxruntime", "gguf"} <= cpu
    assert {"pytest", "pytest-asyncio", "black", "isort"} <= dev
    assert compat == cpu | dev


def test_mac_install_graph_does_not_require_funasr_or_cuda():
    packages = read_manifest(ROOT / "requirements-mac.txt")
    assert {"mlx", "mlx-qwen3-asr", "onnxruntime", "gguf"} <= packages
    assert packages.isdisjoint({"funasr", "modelscope", "torch", "onnxruntime-gpu"})
