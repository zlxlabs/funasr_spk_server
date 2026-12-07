"""Qwen3 MLX 后端配置 mixin 与启动校验 (Card A2).

从 src/core/config.py 拆出 (config.py 封存 0 余量, 856 行红线, 只做薄接入):
- Qwen3MlxConfigMixin: 5 个 MLX 配置字段 (Qwen3Config 继承)
- apply_qwen3_mlx_env_overrides: env 覆盖注入 (复用 Config._override_if_set, 优先级链不变)
- validate_qwen3_mlx_runtime: 启动 fail-fast 校验 (非 mac_ane / 缺依赖 → errors)

asr_backend="gguf" (默认) 时所有逻辑 no-op, 对既有 GGUF/Linux/FunASR 路径零影响.
"""
from __future__ import annotations

import importlib.util
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

from src.core.qwen3.vllm_config import (
    Qwen3VllmConfigMixin,
    apply_qwen3_vllm_env_overrides,
    validate_qwen3_vllm_runtime,
)

# 卡面锁定的错误/日志标记字面量 (失败可见性 grep 锚点)
MLX_UNSUPPORTED_RUNTIME = "QWEN3-MLX-UNSUPPORTED-RUNTIME"
MLX_DEPENDENCY_MISSING = "QWEN3-MLX-DEPENDENCY-MISSING"

# (config 字段, env 名, 类型转换器) — 顺序即注入顺序
_MLX_ENV_FIELDS = (
    ("asr_backend", "FUNASR_QWEN3_ASR_BACKEND", None),
    ("mlx_model_id", "FUNASR_QWEN3_MLX_MODEL_ID", None),
    ("mlx_quant_bits", "FUNASR_QWEN3_MLX_QUANT_BITS", int),
    ("mlx_batch_size", "FUNASR_QWEN3_MLX_BATCH_SIZE", int),
    ("mlx_chunk_sec", "FUNASR_QWEN3_MLX_CHUNK_SEC", float),
    # Card A3: ort diarize 滑窗步长秒 (默认 1.0 零回归; 2.0 实测 diarize 2.1x)
    ("diarize_step_sec", "FUNASR_QWEN3_DIARIZE_STEP_SEC", float),
)

# MLX 后端必需的 Python 依赖 (find_spec 探测, 不真 import)
_MLX_REQUIRED_MODULES = ("mlx", "mlx_qwen3_asr")


class Qwen3MlxConfigMixin(Qwen3VllmConfigMixin):
    """Qwen3Config 的 MLX / vLLM 批解码后端字段混入 (Card A2 / C2).

    asr_backend: "gguf" (vendor llama.cpp, 默认/兼容路径)
               | "mlx" (Apple Silicon MLX Q4 真批处理)
               | "vllm" (CUDA vLLM HTTP 侧车连续批解码).
    mlx_quant_bits: 0=不量化, 4/8=Q4/Q8 (mlx.nn.quantize group_size=64).
    mlx_batch_size: 左填充真批处理 batch (>=1); mlx_chunk_sec: 低能量切分单段上限 (>0).
    """

    asr_backend: Literal["gguf", "mlx", "vllm"] = "gguf"
    mlx_model_id: str = "Qwen/Qwen3-ASR-1.7B"
    mlx_quant_bits: Literal[0, 4, 8] = 4
    mlx_batch_size: int = Field(default=16, ge=1)
    mlx_chunk_sec: float = Field(default=30.0, gt=0)
    # diarize 滑窗步长秒 (转 step_samples = round(sec * 16000)); 仅 ort backend 生效,
    # 纳入缓存配方 (非 1.0 → +run: 隔离)。默认 1.0 与历史行为一致。
    diarize_step_sec: float = Field(default=1.0, gt=0)

    model_config = {"protected_namespaces": ()}


class MlxThreadExecutor:
    """MLX 专用单线程执行器 — 引擎生命周期钉死在同一线程 (Card A3 P1 修复)."""

    def __init__(self) -> None:
        self._executor = None
        # Gate R1: 惰性创建与关闭摘取共用一把锁, 防并发首次访问建出两个线程池
        self._lock = threading.Lock()

    @property
    def executor(self):
        """惰性单线程执行器 (thread_name_prefix 供线程转储排查识别).

        锁内检查并创建, 并发首次访问只建一个池 (单线程 Metal Stream 亲和前提).
        """
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="qwen3-mlx"
                )
            return self._executor

    def run_and_close(self, cleanup_fn) -> None:
        """在执行器线程上同步跑 cleanup_fn 并释放线程池 (幂等, 不泄漏线程).

        锁内原子摘取 (与并发首次访问互斥; 摘取后 executor 属性不再发池),
        锁外执行 cleanup_fn — 不持锁跑用户回调防死锁。执行器未创建时直接
        调 cleanup_fn (无 Metal stream 亲和需求); cleanup_fn 异常经
        fut.result() 原样向上传播, finally 保证 shutdown(wait=False) 无条件执行。
        """
        with self._lock:
            ex, self._executor = self._executor, None
        try:
            if ex is not None and callable(cleanup_fn):
                ex.submit(cleanup_fn).result()
            elif callable(cleanup_fn):
                cleanup_fn()
        finally:
            if ex is not None:
                ex.shutdown(wait=False)


def apply_qwen3_mlx_env_overrides(qwen3_dict: Dict[str, Any], override_fn) -> None:
    """把 MLX / vLLM 字段的 env 覆盖注入 qwen3 配置 dict.

    override_fn 是 ``Config._override_if_set`` (签名 (dict, key, env, converter=None)),
    由 config.py 传入 — 保持优先级链 defaults < config.json < profile < env 不变.
    """
    for key, env_name, converter in _MLX_ENV_FIELDS:
        override_fn(qwen3_dict, key, env_name, converter)
    apply_qwen3_vllm_env_overrides(qwen3_dict, override_fn)


def validate_qwen3_mlx_runtime(config, runtime, errors: List[str]) -> None:
    """启动校验: default_engine=qwen3 时校验 mlx / vllm 后端前提 (fail-fast).

    - asr_backend=mlx: 非 mac_ane → QWEN3-MLX-UNSUPPORTED-RUNTIME; 缺依赖 → QWEN3-MLX-DEPENDENCY-MISSING.
    - asr_backend=vllm: 非法 URL / 空模型 ID → QWEN3-VLLM-CONFIG-INVALID.
    - asr_backend=gguf 或 default_engine != "qwen3" 时完全 no-op.
    """
    if config.transcription.default_engine != "qwen3":
        return
    if config.qwen3.asr_backend == "vllm":
        validate_qwen3_vllm_runtime(config, errors)
        return
    if config.qwen3.asr_backend != "mlx":
        return
    if runtime.name != "mac_ane":
        errors.append(
            f"{MLX_UNSUPPORTED_RUNTIME}: qwen3 asr_backend=mlx 仅支持 mac_ane runtime, "
            f"当前 runtime={runtime.name}. 切回 asr_backend=gguf 或换 Apple Silicon."
        )
    missing = [m for m in _MLX_REQUIRED_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        errors.append(
            f"{MLX_DEPENDENCY_MISSING}: 缺少 MLX 依赖 {missing}. "
            f"pip install mlx mlx_qwen3_asr, 或切回 asr_backend=gguf."
        )
