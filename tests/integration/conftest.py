"""Qwen3 集成测试的执行期模型检查。"""
import os
from pathlib import Path

import pytest


def ensure_qwen3_models_ready(*, include_diarize: bool = True) -> None:
    """显式跳过 parity，否则根据后端检查所需模型。"""
    if os.getenv("FUNASR_SKIP_QWEN3_INTEGRATION") == "1":
        pytest.skip("FUNASR_SKIP_QWEN3_INTEGRATION=1: skipping Qwen3 integration tests")

    from src.core.config import config

    paths = []
    if config.qwen3.asr_backend.strip().lower() == "gguf" or not include_diarize:
        paths.extend(Path(config.qwen3.asr_model_dir) / name for name in (
            "qwen3_asr_encoder_frontend.onnx",
            "qwen3_asr_encoder_backend.onnx",
            "qwen3_asr_llm.gguf",
        ))
    if include_diarize:
        paths.extend((Path(config.qwen3.segmentation_model), Path(config.qwen3.embedding_model)))
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        pytest.fail("Qwen3 模型缺失:\n" + "\n".join(missing) +
                    "\n请运行 scripts/download_qwen3_models.sh", pytrace=False)


@pytest.fixture(scope="session")
def require_qwen3_models() -> None:
    """检查完整 ASR 和 diarize 模型。"""
    ensure_qwen3_models_ready()


@pytest.fixture(scope="session")
def require_qwen3_asr_models() -> None:
    """检查 GGUF frontend 所需模型。"""
    ensure_qwen3_models_ready(include_diarize=False)
