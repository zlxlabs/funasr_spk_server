"""GGUF 后端安全出口契约单测。"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

# vendor encoder 在真实部署依赖 onnxruntime；本文件只测包装层，避免加载原生推理库。
sys.modules.setdefault("onnxruntime", types.ModuleType("onnxruntime"))
sys.modules.setdefault(
    "src.core.vendor.qwen_asr_gguf.inference.llama",
    types.ModuleType("src.core.vendor.qwen_asr_gguf.inference.llama"),
)

from src.core.qwen3.asr import _run_asr_loaded_audio
from src.core.vendor.qwen_asr_gguf.inference.asr import QwenASREngine
from src.core.vendor.qwen_asr_gguf.inference.schema import ASREngineConfig, DecodeResult, TranscribeResult


class _EngineConfig:
    chunk_size = 40.0
    memory_num = 1


class _FakeEngine:
    config = _EngineConfig()

    def __init__(self):
        self.calls = []

    def asr(self, **kwargs):
        self.calls.append(kwargs)
        return TranscribeResult(text="正常正文", alignment=None, chunks=[])


def test_gguf_service_wrapper_disables_streaming_and_normalizes_auto():
    engine = _FakeEngine()
    result = _run_asr_loaded_audio(
        np.zeros(16000, dtype=np.float32), engine, language="auto", context=None
    )

    assert result.text == "正常正文"
    assert engine.calls[0]["streaming"] is False
    assert engine.calls[0]["language"] is None


def test_gguf_safe_decode_raises_after_four_aborts_without_print(capsys):
    engine = object.__new__(QwenASREngine)
    calls = 0

    def aborted_decode(*args, **kwargs):
        nonlocal calls
        calls += 1
        return DecodeResult(text="脏正文", is_aborted=True)

    engine._decode = aborted_decode
    with pytest.raises(RuntimeError, match=r"QWEN3-GGUF-DECODE-ABORTED:.*4"):
        engine._safe_decode(
            np.zeros((1, 1), dtype=np.float32), "", 5, True, 0.4, streaming=False
        )

    captured = capsys.readouterr()
    assert calls == 4
    assert "脏正文" not in captured.out
    assert "脏正文" not in captured.err


def test_gguf_prefill_nonzero_decode_code_fails_loud(monkeypatch):
    import src.core.vendor.qwen_asr_gguf.inference.asr as asr_module

    class _Batch:
        def __init__(self, *args):
            pass

        def set_embd(self, *args, **kwargs):
            pass

    class _Context:
        ptr = object()

        def clear_kv_cache(self):
            pass

        def decode(self, _batch):
            return 7

    engine = object.__new__(QwenASREngine)
    engine.ctx = _Context()
    engine.model = type("Model", (), {"n_embd": 2})()
    monkeypatch.setattr(asr_module.llama, "LlamaBatch", _Batch, raising=False)

    with pytest.raises(RuntimeError, match="QWEN3-GGUF-DECODE-FAILED"):
        engine._decode(
            np.zeros((1, 2), dtype=np.float32), "", 0, True, streaming=False
        )


def test_gguf_rejects_retired_aligner_before_loading_models(monkeypatch):
    import src.core.vendor.qwen_asr_gguf.inference.asr as asr_module

    def unexpected_encoder(**kwargs):
        pytest.fail("unsupported aligner option must fail before loading models")

    monkeypatch.setattr(asr_module, "QwenAudioEncoder", unexpected_encoder)
    with pytest.raises(ValueError, match="QWEN3-GGUF-ALIGNER-REMOVED"):
        QwenASREngine(ASREngineConfig(model_dir="unused", enable_aligner=True))


def test_gguf_abort_result_is_not_a_successful_transcribe_result():
    engine = object.__new__(QwenASREngine)
    engine._safe_decode = lambda *args, **kwargs: DecodeResult(
        text="====解码有误，强制熔断====", is_aborted=True
    )
    engine.encoder = type("Encoder", (), {"encode": lambda self, chunk: (np.zeros((1, 2)), 0.0)})()
    engine.config = _EngineConfig()
    engine.verbose = False
    engine._build_prompt_embd = lambda *args, **kwargs: np.zeros((1, 2), dtype=np.float32)

    with pytest.raises(RuntimeError, match="QWEN3-GGUF-DECODE-ABORTED"):
        # 该测试明确要求包装层在最终熔断时抛错，而不是把标记文本交付。
        engine.asr(
            np.zeros(16000, dtype=np.float32), None, None, chunk_size_sec=40.0
        )
