"""
integration 测试共享 fixtures。

仅存放多个 Qwen3 集成测试共用的执行期前置校验，避免收集期导入 src.core.config。
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest


FUNASR_PARITY_SKIP_REASON = "FunASR parity lane skips Qwen3 integration tests"


def ensure_qwen3_models_ready(*, include_diarize: bool = True) -> None:
    """执行期校验 Qwen3 集成测试前提。

    1. FunASR parity 通道（FUNASR_DEFAULT_ENGINE=funasr）显式 skip，且不导入 src.core.config；
    2. 其余显式运行 Qwen3 集成测试的场景，若权重缺失则 pytest.fail 报出缺失路径，禁止静默 skip。
    """
    if os.getenv("FUNASR_DEFAULT_ENGINE", "").strip().lower() == "funasr":
        pytest.skip(FUNASR_PARITY_SKIP_REASON)

    from src.core.config import config

    asr_dir = Path(config.qwen3.asr_model_dir)
    paths = [
        asr_dir / "qwen3_asr_encoder_frontend.onnx",
        asr_dir / "qwen3_asr_encoder_backend.onnx",
        asr_dir / "qwen3_asr_llm.gguf",
    ]
    if include_diarize:
        paths.extend([
            Path(config.qwen3.segmentation_model),
            Path(config.qwen3.embedding_model),
        ])

    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        missing_lines = "\n  - ".join(missing)
        pytest.fail(
            "Qwen3 模型权重未落地，拒绝静默 skip。缺失路径:\n"
            f"  - {missing_lines}\n"
            "请先运行 scripts/download_qwen3_models.sh 或检查 config.qwen3 模型路径配置。",
            pytrace=False,
        )


@pytest.fixture(scope="session")
def require_qwen3_models() -> None:
    """执行期校验 Qwen3 ASR + diarize 全部模型权重。"""
    ensure_qwen3_models_ready(include_diarize=True)


@pytest.fixture(scope="session")
def require_qwen3_asr_models() -> None:
    """执行期校验 Qwen3 ASR 核心模型权重（不含 diarize 模型）。"""
    ensure_qwen3_models_ready(include_diarize=False)
