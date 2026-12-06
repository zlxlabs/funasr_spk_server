"""Card Q1 — Qwen3 MLX 生产准入加固单测 (TDD 先红后绿).

四组覆盖 (对应卡面「实现规格」1-4):
1. asr_mlx._normalize_forced_language: auto / 空 / none → None, 交模型自动语种检测;
   显式语种仍走上游 canonicalize_language; _build_prompt_embeddings /
   _parse_chunk_output 对 "auto" 必须把 None 传给上游 build_prompt_tokens /
   parse_asr_output。
2. diarize_clustering.fast_clustering: N <= max_exact_points 走精确路径 (逐位不变);
   N > max_exact_points 走代表点子采样 + 全量余弦最近质心归属, 打
   QWEN3-DIARIZE-CLUSTER-SUBSAMPLED 结构化日志。
3. diarize_ort._extract_titanet_embeddings_ordered: 流式按需切片 (不预物化全部段
   音频) + 并发/串行输出一致 + NaN/过短段剔除 + enable_cpu_mem_arena=False 透传。
4. audio_io.load_audio_mono_16k: 单声道零拷贝 view (3h WAV 免 691 MB 双份拷贝),
   双声道仍做均值混音。

真机依据: 生产近 31 天 621 单/710h 流量剖析 + Mac Studio 3h MP3 压测
(见 docs/开发 归档)。全部用例 hermetic: fake mlx / fake ORT session, 不加载真模型。
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf


# ==================== 1. asr_mlx 自动语种 ====================


def _install_fake_mlx_tokenizer(monkeypatch, parse_asr_output=None):
    """注入最小 mlx_qwen3_asr.tokenizer (asr_mlx 惰性导入, Linux 无真 mlx)."""
    tok = types.ModuleType("mlx_qwen3_asr.tokenizer")
    tok.canonicalize_language = lambda lang: {"Chinese": "zh", "en": "English"}.get(lang, lang)
    tok.parse_asr_output = parse_asr_output or (
        lambda raw_text, user_language: (user_language or "English", raw_text)
    )
    pkg = types.ModuleType("mlx_qwen3_asr")
    pkg.tokenizer = tok
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", pkg)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.tokenizer", tok)
    return tok


def _install_fake_mlx_core(monkeypatch):
    """注入最小 mlx.core + mlx_qwen3_asr.audio (_build_prompt_embeddings 依赖)."""
    core = types.ModuleType("mlx.core")
    core.float16 = np.float16
    core.int32 = np.int32
    core.array = lambda x, dtype=None: np.asarray(x, dtype=dtype)
    mlx = types.ModuleType("mlx")
    mlx.core = core
    audio = types.ModuleType("mlx_qwen3_asr.audio")
    audio.compute_features = lambda wave: (np.ones((4, 8), dtype=np.float32), 4)
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.audio", audio)


class _FakePromptModel:
    """_build_prompt_embeddings 用到的最小 model 表面 (audio_tower / _embed_tokens /
    _inject_audio_features / audio_token_id)."""

    audio_token_id = 10
    d = 8

    def audio_tower(self, mel, feature_lens):
        return np.ones((1, 4, self.d), dtype=np.float16), None

    def _embed_tokens(self, input_ids, validate_input_ids=False):
        return np.zeros((1, np.asarray(input_ids).shape[1], self.d), dtype=np.float16)

    def _inject_audio_features(self, embeds, audio_features, audio_mask):
        return embeds


class _FakePromptTokenizer:
    def __init__(self):
        self.calls: list[dict] = []

    def build_prompt_tokens(self, n_audio_tokens=None, language=None, context=None):
        self.calls.append(
            {"n_audio_tokens": n_audio_tokens, "language": language, "context": context}
        )
        return [1] + [10] * int(n_audio_tokens) + [3]


@pytest.mark.parametrize("raw", [None, "", "   ", "auto", "AUTO", " AuTo ", "none", " None "])
def test_normalize_forced_language_auto_like_returns_none(monkeypatch, raw):
    """None / 空串 / auto / none 一律 → None (prompt 不被 "language auto" 污染)."""
    from src.core.qwen3.asr_mlx import _normalize_forced_language

    _install_fake_mlx_tokenizer(monkeypatch)
    assert _normalize_forced_language(raw) is None


def test_normalize_forced_language_canonicalizes_explicit(monkeypatch):
    """显式语种仍走上游 canonicalize_language (既有默认 Chinese 行为不变)."""
    from src.core.qwen3.asr_mlx import _normalize_forced_language

    _install_fake_mlx_tokenizer(monkeypatch)
    assert _normalize_forced_language("Chinese") == "zh"
    assert _normalize_forced_language("en") == "English"


def test_parse_chunk_output_passes_none_user_language_for_auto(monkeypatch):
    """language="auto" → parse_asr_output(user_language=None), 由模型自报语种."""
    from src.core.qwen3.asr_mlx import _parse_chunk_output

    seen: dict = {}

    def parse(raw_text, user_language):
        seen["user_language"] = user_language
        return ("English", raw_text)

    _install_fake_mlx_tokenizer(monkeypatch, parse_asr_output=parse)
    tokenizer = types.SimpleNamespace(decode=lambda token_ids: "hello world")

    text, lang = _parse_chunk_output([1, 2, 3], tokenizer, "auto")

    assert seen["user_language"] is None, "auto 必须透传 None 给上游 parse_asr_output"
    assert text == "hello world"
    assert lang == "English"


def test_build_prompt_embeddings_passes_none_language_for_auto(monkeypatch):
    """language="auto" → build_prompt_tokens(language=None), 不拼 "language auto"."""
    from src.core.qwen3.asr_mlx import _build_prompt_embeddings

    _install_fake_mlx_tokenizer(monkeypatch)
    _install_fake_mlx_core(monkeypatch)
    tokenizer = _FakePromptTokenizer()
    engine = types.SimpleNamespace(model=_FakePromptModel(), tokenizer=tokenizer)

    _build_prompt_embeddings(engine, np.zeros(16000, dtype=np.float32), "auto", None)

    assert tokenizer.calls[0]["language"] is None, "auto 必须透传 None 给 build_prompt_tokens"


def test_build_prompt_embeddings_keeps_canonical_language_for_explicit(monkeypatch):
    """显式语种路径不回归: "Chinese" → 上游规范化后的 "zh"."""
    from src.core.qwen3.asr_mlx import _build_prompt_embeddings

    _install_fake_mlx_tokenizer(monkeypatch)
    _install_fake_mlx_core(monkeypatch)
    tokenizer = _FakePromptTokenizer()
    engine = types.SimpleNamespace(model=_FakePromptModel(), tokenizer=tokenizer)

    _build_prompt_embeddings(engine, np.zeros(16000, dtype=np.float32), "Chinese", None)

    assert tokenizer.calls[0]["language"] == "zh"
