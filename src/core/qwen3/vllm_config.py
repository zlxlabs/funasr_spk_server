"""Qwen3 vLLM HTTP 侧车批解码后端配置与启动校验 (Card C2).

与 mlx_config.py 对称，独立拆分以保持 config.py 零增量：
- Qwen3VllmConfigMixin: 7 个 vLLM HTTP 客户端配置字段
- apply_qwen3_vllm_env_overrides: FUNASR_QWEN3_VLLM_* 环境变量覆盖注入
- validate_qwen3_vllm_runtime: asr_backend="vllm" 时 fail-fast 校验 URL 与模型名
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field

VLLM_CONFIG_INVALID = "QWEN3-VLLM-CONFIG-INVALID"

_VLLM_ENV_FIELDS = (
    ("vllm_base_url", "FUNASR_QWEN3_VLLM_BASE_URL", None),
    ("vllm_model_id", "FUNASR_QWEN3_VLLM_MODEL_ID", None),
    ("vllm_api_key", "FUNASR_QWEN3_VLLM_API_KEY", None),
    ("vllm_max_concurrency", "FUNASR_QWEN3_VLLM_MAX_CONCURRENCY", int),
    ("vllm_chunk_sec", "FUNASR_QWEN3_VLLM_CHUNK_SEC", float),
    ("vllm_timeout_sec", "FUNASR_QWEN3_VLLM_TIMEOUT_SEC", float),
    ("vllm_endpoint", "FUNASR_QWEN3_VLLM_ENDPOINT", None),
)


class Qwen3VllmConfigMixin(BaseModel):
    """Qwen3Config 的 vLLM HTTP 侧车后端字段混入 (Card C2)."""

    vllm_base_url: str = "http://127.0.0.1:8000"
    vllm_model_id: str = "Qwen/Qwen3-ASR-1.7B"
    vllm_api_key: str = ""
    vllm_max_concurrency: int = Field(default=32, ge=1)
    vllm_chunk_sec: float = Field(default=30.0, gt=0)
    vllm_timeout_sec: float = Field(default=120.0, gt=0)
    # "chat": /v1/chat/completions (支持 system terms/hotwords + auto 语种);
    # "transcriptions": /v1/audio/transcriptions (标准 OpenAI multipart 接口)
    vllm_endpoint: Literal["chat", "transcriptions"] = "chat"

    model_config = {"protected_namespaces": ()}


def apply_qwen3_vllm_env_overrides(qwen3_dict: Dict[str, Any], override_fn) -> None:
    """将 FUNASR_QWEN3_VLLM_* 环境变量注入 qwen3 配置字典。"""
    for key, env_name, converter in _VLLM_ENV_FIELDS:
        override_fn(qwen3_dict, key, env_name, converter)


def validate_qwen3_vllm_runtime(config, errors: List[str]) -> None:
    """启动校验: default_engine=qwen3 且 asr_backend=vllm 时校验 URL 与模型 ID。"""
    if config.transcription.default_engine != "qwen3":
        return
    if getattr(config.qwen3, "asr_backend", "gguf") != "vllm":
        return
    url = (getattr(config.qwen3, "vllm_base_url", "") or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        errors.append(
            f"{VLLM_CONFIG_INVALID}: qwen3.vllm_base_url 必须以 http:// 或 https:// 开头，"
            f"当前值: {url!r}"
        )
    model_id = (getattr(config.qwen3, "vllm_model_id", "") or "").strip()
    if not model_id:
        errors.append(
            f"{VLLM_CONFIG_INVALID}: qwen3.vllm_model_id 不能为空"
        )
