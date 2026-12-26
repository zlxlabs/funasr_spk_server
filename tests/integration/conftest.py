"""
integration 测试共享 fixtures。

仅存放多个 Qwen3 集成测试共用的执行期前置校验，避免收集期导入 src.core.config。
"""
from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path

import pytest


FUNASR_PARITY_SKIP_REASON = "FunASR parity lane skips Qwen3 integration tests"


def _args_target_qwen3_explicitly(
    pytest_args: Sequence[str], rootdir: Path | None = None
) -> bool:
    """判断 pytest 命令行目标参数是否显式指向 qwen3 测试文件或节点。"""
    for raw in pytest_args:
        path_part, sep, node_part = raw.partition("::")
        target = path_part
        if rootdir is not None and path_part:
            try:
                target = Path(path_part).resolve().relative_to(rootdir.resolve()).as_posix()
            except ValueError:
                target = path_part
        if "qwen3" in target.lower() or (sep and "qwen3" in node_part.lower()):
            return True
    return False


def ensure_qwen3_models_ready(
    *,
    include_diarize: bool = True,
    explicit_qwen3_target: bool = False,
) -> None:
    """执行期校验 Qwen3 集成测试前提。

    1. FunASR parity 通道（FUNASR_DEFAULT_ENGINE=funasr 且命令行未显式指定 qwen3 测试路径）
       显式 skip，且不导入 src.core.config；
    2. 其余显式运行 Qwen3 集成测试的场景，按 asr_backend 校验所需权重（frontend ANE
       即 include_diarize=False 固定测 GGUF 路径，仍检查 3 个 GGUF/ONNX 文件；mlx/vllm
       且 include_diarize=True 时跳过 GGUF 仅校验 diarize 模型），缺失则 pytest.fail。
    """
    if (
        not explicit_qwen3_target
        and os.getenv("FUNASR_DEFAULT_ENGINE", "").strip().lower() == "funasr"
    ):
        pytest.skip(FUNASR_PARITY_SKIP_REASON)

    from src.core.config import config

    asr_backend = str(getattr(config.qwen3, "asr_backend", "gguf")).strip().lower()
    paths: list[Path] = []
    if asr_backend == "gguf" or not include_diarize:
        asr_dir = Path(config.qwen3.asr_model_dir)
        paths.extend([
            asr_dir / "qwen3_asr_encoder_frontend.onnx",
            asr_dir / "qwen3_asr_encoder_backend.onnx",
            asr_dir / "qwen3_asr_llm.gguf",
        ])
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
def require_qwen3_models(request: pytest.FixtureRequest) -> None:
    """执行期校验 Qwen3 ASR + diarize 全部模型权重。"""
    ensure_qwen3_models_ready(
        include_diarize=True,
        explicit_qwen3_target=_args_target_qwen3_explicitly(
            request.config.args, request.config.rootpath
        ),
    )


@pytest.fixture(scope="session")
def require_qwen3_asr_models(request: pytest.FixtureRequest) -> None:
    """执行期校验 Qwen3 ASR 核心模型权重（不含 diarize 模型）。"""
    ensure_qwen3_models_ready(
        include_diarize=False,
        explicit_qwen3_target=_args_target_qwen3_explicitly(
            request.config.args, request.config.rootpath
        ),
    )
