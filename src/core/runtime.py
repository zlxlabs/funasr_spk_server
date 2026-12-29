"""Runtime environment detection — 集中表达"环境感知配置".

提供:
- detect_runtime() → 按已解析配置和硬件能力返回 RuntimeEnvironment
- RuntimeEnvironment 三个实现: MacRuntime / CudaRuntime / CpuRuntime
- validate() — 启动 sanity check, 缺关键 lib 时 fail-fast
- recommend_diarize_backend() — 给 dispatch 一个推荐 backend (sherpa / ort_cuda)
- recommend_num_threads() — 按 cpu_count 给 sherpa num_threads 推荐

设计目的:
- Mac 路径 100% 兼容当前行为, 不做任何破坏性改动
- Linux + CUDA 路径下推荐 ort_cuda diarize backend, 实现 wall RTF 阶跃下降
- 强制 escape hatch: FUNASR_RUNTIME=cpu 让 dev/CI 一键回退到 CPU baseline
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class RuntimeEnvironment(Protocol):
    """运行时环境的鸭子契约.

    所有 runtime 实现都暴露相同 API, 让 dispatch / config inject 不分支具体类型.
    """

    name: str

    def validate(self) -> None:
        """启动 sanity check, 关键 lib 缺失时 raise (替代 silent fallback)."""
        ...

    def recommend_diarize_backend(self) -> str:
        """返回显式 diarize backend 或当前硬件的推荐值。"""
        ...

    def recommend_num_threads(self) -> int:
        """根据物理核数算 sherpa num_threads 推荐."""
        ...

    def recommend_word_align_provider(self) -> str:
        """返回 MMS CTC-FA ONNX 的 onnxruntime ExecutionProvider 名.

        Mac/Cpu → 'CPUExecutionProvider', Cuda → 'CUDAExecutionProvider'.
        给 word_align wrapper 解析 provider="auto" 用.
        """
        ...


def _available_ort_providers() -> list[str]:
    """返回 onnxruntime 当前可用 provider 列表; 加载失败时返回空 list.

    跟 _has_cuda_runtime_available() 分开是为了让 validate() mock 更细 (能区分
    "ort 装了但 CUDA EP 缺" vs "ort 完全没装").
    """
    try:
        import onnxruntime as ort  # type: ignore

        return list(ort.get_available_providers())
    except Exception:
        return []


def _has_cuda_runtime_available() -> bool:
    """探测 onnxruntime-gpu CUDAExecutionProvider 是否可加载.

    在 import 阶段不真实 init session, 只看 ort.get_available_providers() 列表是否含 CUDA.
    silent fallback 留给 validate(), 这里只做能力探测.
    """
    return "CUDAExecutionProvider" in _available_ort_providers()


def _cpu_count() -> int:
    """物理核数兜底; os.cpu_count() 偶尔返回 None (容器), 兜底 4."""
    n = os.cpu_count()
    return int(n) if n else 4


_DIARIZE_BACKENDS = {"sherpa", "ort_cpu", "ort_cuda"}


def normalize_diarize_backend(value: str | None) -> str | None:
    """归一化 diarize backend；auto/空串表示未显式指定。"""
    normalized = (value or "").strip().lower()
    if normalized in {"", "auto"}:
        return None
    if normalized not in _DIARIZE_BACKENDS:
        raise ValueError(
            "QWEN3-UNKNOWN-DIARIZE-BACKEND: "
            f"{value!r}; allowed={sorted(_DIARIZE_BACKENDS)} or auto"
        )
    return normalized


def _env_diarize_backend_override() -> str | None:
    """Include the resolved diarizer in cache recipes whenever it can diverge from legacy sherpa.

    Only an automatic sherpa selection keeps the legacy bare recipe. Any ort_*
    diarizer (whether forced or auto-detected, e.g. CUDA auto-selecting ort_cuda)
    and any explicit runtime override must carry a distinct recipe tag.

    Real Config instances resolve through ``resolve_runtime()``. Test doubles that
    replace ``config`` with a SimpleNamespace have no resolver; those fall back to
    ``detect_runtime`` using whatever ``runtime`` / ``qwen3.diarize_backend`` they carry.
    """
    from src.core.config import config

    if hasattr(config, "resolve_runtime"):
        runtime = config.resolve_runtime()
    else:
        runtime = detect_runtime(
            getattr(config, "runtime", None),
            diarize_backend=getattr(getattr(config, "qwen3", None), "diarize_backend", None),
        )
    resolved = runtime.recommend_diarize_backend()
    if resolved != "sherpa":
        return resolved
    if getattr(config, "runtime", None) in _RUNTIMES:
        return resolved
    return normalize_diarize_backend(
        getattr(getattr(config, "qwen3", None), "diarize_backend", None)
    )


def _recommend_num_threads_for_vcpu(vcpu: int) -> int:
    """ASR + diarize 通过 asyncio.gather 真并行时, sherpa num_threads ≤ vCPU/2 是 sweet spot.

    实测 (3060, 4 vCPU): num_threads=8 让 ASR mel 等 9.5s, num_threads=4 摊薄到长音频后最优.
    通用规则:
    - vCPU ≤ 4 → 2 (避免 oversubscribe)
    - vCPU ≥ 5 → 4 (mel 慢一次, 长音频摊薄掉)
    """
    if vcpu <= 4:
        return 2
    return 4


@dataclass
class MacRuntime:
    name: str = "mac_ane"
    diarize_backend: str = "auto"

    def validate(self) -> None:
        return None

    def recommend_diarize_backend(self) -> str:
        return normalize_diarize_backend(self.diarize_backend) or "sherpa"

    def recommend_num_threads(self) -> int:
        # Mac 上 PoC 验证 4 最优 (10 cores M1/M2), 不依赖 cpu_count, 防 production 回归.
        return 4

    def recommend_word_align_provider(self) -> str:
        return "CPUExecutionProvider"


@dataclass
class CudaRuntime:
    name: str = "cuda"
    diarize_backend: str = "auto"

    def validate(self, required_provider: str | None = None) -> None:
        """fail-fast: 校验 CUDA，若配置要求 TensorRT 则同时校验 TensorRT EP。"""
        providers = _available_ort_providers()
        normalized = {str(provider).strip().lower() for provider in providers}
        if "cudaexecutionprovider" not in normalized:
            raise RuntimeError(
                "RUNTIME-CUDA-REQUIRED: CudaRuntime.validate(): onnxruntime CUDAExecutionProvider 不可用. "
                f"available_providers={providers}. "
                "通常意味着 onnxruntime-gpu 未装、LD_LIBRARY_PATH 缺 cudnn/cublas, "
                "或者 cuda 版本不匹配. 修复 CUDA 依赖后重试."
            )
        if required_provider and required_provider.strip().lower() in {"tensorrt", "trt"}:
            if not any("tensorrtexecutionprovider" in provider for provider in normalized):
                raise RuntimeError(
                    "RUNTIME-TENSORRT-REQUIRED: TensorrtExecutionProvider 不可用. "
                    f"available_providers={providers}. 请安装 onnxruntime-gpu TensorRT EP."
                )

    def recommend_diarize_backend(self) -> str:
        return normalize_diarize_backend(self.diarize_backend) or "ort_cuda"

    def recommend_num_threads(self) -> int:
        return _recommend_num_threads_for_vcpu(_cpu_count())

    def recommend_word_align_provider(self) -> str:
        return "CUDAExecutionProvider"


@dataclass
class CpuRuntime:
    name: str = "cpu"
    diarize_backend: str = "auto"

    def validate(self) -> None:
        return None

    def recommend_diarize_backend(self) -> str:
        return normalize_diarize_backend(self.diarize_backend) or "sherpa"

    def recommend_num_threads(self) -> int:
        return _recommend_num_threads_for_vcpu(_cpu_count())

    def recommend_word_align_provider(self) -> str:
        return "CPUExecutionProvider"


def describe_runtime(runtime: RuntimeEnvironment) -> str:
    """格式化 runtime 关键字段成单行启动日志, 给运维快速判断当前环境.

    格式: `runtime=<name> diarize_backend=<x> num_threads=<n>`
    """
    return (
        f"runtime={runtime.name} "
        f"diarize_backend={runtime.recommend_diarize_backend()} "
        f"num_threads={runtime.recommend_num_threads()}"
    )


_RUNTIMES = {"cpu": CpuRuntime, "mac_ane": MacRuntime, "cuda": CudaRuntime}


def normalize_runtime_override(value: str) -> str:
    """Keep legacy auto-detection for unrecognized overrides without retaining raw input."""
    forced = value.strip().lower()
    return forced if not forced or forced in _RUNTIMES else "unknown"


def detect_runtime(forced: str | None = None, *, diarize_backend: str | None = "auto") -> RuntimeEnvironment:
    """Use explicit parsed settings, or the process config for existing callers.

    ``forced is None`` on a real Config still delegates to ``resolve_runtime()``.
    A stand-in without that method (SimpleNamespace test doubles) uses its own
    ``runtime`` / ``qwen3.diarize_backend`` attributes, then hardware detection.
    """
    if diarize_backend is None:
        diarize_backend = "auto"
    if forced is None:
        from src.core.config import config

        if hasattr(config, "resolve_runtime"):
            return config.resolve_runtime()
        forced = getattr(config, "runtime", None) or ""
        stub_backend = getattr(getattr(config, "qwen3", None), "diarize_backend", None)
        if stub_backend:
            diarize_backend = stub_backend
    if forced in _RUNTIMES:
        return _RUNTIMES[forced](diarize_backend=diarize_backend)
    if sys.platform == "darwin":
        return MacRuntime(diarize_backend=diarize_backend)
    if sys.platform.startswith("linux") and _has_cuda_runtime_available():
        return CudaRuntime(diarize_backend=diarize_backend)
    return CpuRuntime(diarize_backend=diarize_backend)
