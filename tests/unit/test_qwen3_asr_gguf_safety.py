"""GGUF 后端安全出口契约单测。"""
from __future__ import annotations

import numpy as np
import pytest

from src.core.qwen3.asr import _run_asr_loaded_audio


@pytest.fixture
def gguf_asr_module(mock_vendor_llama_native_module):
    """Import the wrapper after isolating only the llama native binding for this test."""
    from src.core.vendor.qwen_asr_gguf.inference import asr

    return asr


class _EngineConfig:
    chunk_size = 40.0
    memory_num = 1


class _FakeEngine:
    config = _EngineConfig()

    def __init__(self, result):
        self.calls = []
        self.result = result

    def asr(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def test_gguf_service_wrapper_disables_streaming_and_normalizes_auto(gguf_asr_module):
    engine = _FakeEngine(gguf_asr_module.TranscribeResult(text="正常正文", alignment=None, chunks=[]))
    result = _run_asr_loaded_audio(
        np.zeros(16000, dtype=np.float32), engine, language="auto", context=None
    )

    assert result.text == "正常正文"
    assert engine.calls[0]["streaming"] is False
    assert engine.calls[0]["language"] is None


def test_gguf_safe_decode_raises_after_four_aborts_without_print(capsys, gguf_asr_module):
    engine = object.__new__(gguf_asr_module.QwenASREngine)
    calls = 0

    def aborted_decode(*args, **kwargs):
        nonlocal calls
        calls += 1
        return gguf_asr_module.DecodeResult(text="脏正文", is_aborted=True)

    engine._decode = aborted_decode
    with pytest.raises(RuntimeError, match=r"QWEN3-GGUF-DECODE-ABORTED:.*4"):
        engine._safe_decode(
            np.zeros((1, 1), dtype=np.float32), "", 5, True, 0.4, streaming=False
        )

    captured = capsys.readouterr()
    assert calls == 4
    assert "脏正文" not in captured.out
    assert "脏正文" not in captured.err


def test_gguf_prefill_nonzero_decode_code_fails_loud(monkeypatch, gguf_asr_module):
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

    engine = object.__new__(gguf_asr_module.QwenASREngine)
    engine.ctx = _Context()
    engine.model = type("Model", (), {"n_embd": 2})()
    monkeypatch.setattr(gguf_asr_module.llama, "LlamaBatch", _Batch, raising=False)

    with pytest.raises(RuntimeError, match="QWEN3-GGUF-DECODE-FAILED"):
        engine._decode(
            np.zeros((1, 2), dtype=np.float32), "", 0, True, streaming=False
        )


def test_gguf_rejects_retired_aligner_before_loading_models(monkeypatch, gguf_asr_module):
    def unexpected_encoder(**kwargs):
        pytest.fail("unsupported aligner option must fail before loading models")

    monkeypatch.setattr(gguf_asr_module, "QwenAudioEncoder", unexpected_encoder)
    with pytest.raises(ValueError, match="QWEN3-GGUF-ALIGNER-REMOVED"):
        gguf_asr_module.QwenASREngine(
            gguf_asr_module.ASREngineConfig(model_dir="unused", enable_aligner=True)
        )


def test_gguf_abort_result_is_not_a_successful_transcribe_result(gguf_asr_module):
    engine = object.__new__(gguf_asr_module.QwenASREngine)
    engine._safe_decode = lambda *args, **kwargs: gguf_asr_module.DecodeResult(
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
