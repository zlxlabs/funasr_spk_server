"""Qwen3 MLX 后端配置 mixin 与启动校验 (Card A2).

从 src/core/config.py 拆出 (config.py 封存 0 余量, 856 行红线, 只做薄接入):
- Qwen3MlxConfigMixin: 5 个 MLX 配置字段 (Qwen3Config 继承)
- apply_qwen3_mlx_env_overrides: env 覆盖注入 (复用 Config._override_if_set, 优先级链不变)
- validate_qwen3_mlx_runtime: 启动 fail-fast 校验 (非 mac_ane / 缺依赖 → errors)

asr_backend="gguf" (默认) 时所有逻辑 no-op, 对既有 GGUF/Linux/FunASR 路径零影响.
"""
from __future__ import annotations

import importlib.util
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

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
)

# MLX 后端必需的 Python 依赖 (find_spec 探测, 不真 import)
_MLX_REQUIRED_MODULES = ("mlx", "mlx_qwen3_asr")


class Qwen3MlxConfigMixin(BaseModel):
    """Qwen3Config 的 MLX 后端字段混入 (Card A2).

    asr_backend: "gguf" (vendor llama.cpp, 默认/兼容路径) | "mlx" (MLX Q4 真批处理).
    mlx_quant_bits: 0=不量化, 4/8=Q4/Q8 (mlx.nn.quantize group_size=64).
    mlx_batch_size: 左填充真批处理 batch (>=1); mlx_chunk_sec: 低能量切分单段上限 (>0).
    """

    asr_backend: Literal["gguf", "mlx"] = "gguf"
    mlx_model_id: str = "Qwen/Qwen3-ASR-1.7B"
    mlx_quant_bits: Literal[0, 4, 8] = 4
    mlx_batch_size: int = Field(default=16, ge=1)
    mlx_chunk_sec: float = Field(default=30.0, gt=0)

    model_config = {"protected_namespaces": ()}


def apply_qwen3_mlx_env_overrides(qwen3_dict: Dict[str, Any], override_fn) -> None:
    """把 5 个 MLX 字段的 env 覆盖注入 qwen3 配置 dict.

    override_fn 是 ``Config._override_if_set`` (签名 (dict, key, env, converter=None)),
    由 config.py 传入 — 保持优先级链 defaults < config.json < profile < env 不变.
    """
    for key, env_name, converter in _MLX_ENV_FIELDS:
        override_fn(qwen3_dict, key, env_name, converter)


def validate_qwen3_mlx_runtime(config, runtime, errors: List[str]) -> None:
    """启动校验: default_engine=qwen3 且 asr_backend=mlx 时 fail-fast.

    - runtime.name != "mac_ane" → MLX 后端仅支持 Apple Silicon, 追加
      QWEN3-MLX-UNSUPPORTED-RUNTIME 错误;
    - 缺 mlx / mlx_qwen3_asr 依赖 → 追加 QWEN3-MLX-DEPENDENCY-MISSING 错误.

    asr_backend="gguf" 或 default_engine != "qwen3" 时完全 no-op.
    """
    if config.transcription.default_engine != "qwen3":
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
