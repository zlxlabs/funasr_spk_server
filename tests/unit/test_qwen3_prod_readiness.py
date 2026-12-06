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


# ==================== 2. fast_clustering 代表点子采样 ====================


class _LogSpy:
    """记录模块 logger 输出 (loguru 不走 caplog, 直接替身模块级 logger)."""

    def __init__(self):
        self.messages: list[str] = []

    def _rec(self, msg, *args, **kwargs):
        self.messages.append(str(msg))

    info = warning = debug = error = _rec


def _interleaved_four_speakers(n: int = 600, dim: int = 32, seed: int = 0):
    """4 个明确分离的说话人簇 (正交中心 + 小噪声), 说话人按时间轴交错出现.

    Returns: (embeddings (n, dim) float32, truth (n,) int32).
    """
    rng = np.random.RandomState(seed)
    centers = np.eye(4, dim, dtype=np.float64)
    truth = np.asarray([i % 4 for i in range(n)], dtype=np.int32)
    emb = centers[truth] + 0.05 * rng.randn(n, dim)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb.astype(np.float32), truth


def _exact_reference(embeddings, num_clusters=None, threshold=0.9, method="complete"):
    """卡面既有精确路径参考实现 (pdist cosine + linkage + fcluster + 连续 remap)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    dist = pdist(embeddings.astype(np.float64), metric="cosine")
    Z = linkage(dist, method=method)
    if num_clusters is not None:
        labels = fcluster(Z, t=num_clusters, criterion="maxclust")
    else:
        labels = fcluster(Z, t=threshold, criterion="distance")
    uniq = np.unique(labels)
    remap = {old: new for new, old in enumerate(uniq)}
    return np.array([remap[v] for v in labels], dtype=np.int32)


def test_diarize_ort_reexports_fast_clustering():
    """既有 `from src.core.qwen3.diarize_ort import fast_clustering` 导入零破坏."""
    from src.core.qwen3.diarize_clustering import fast_clustering as from_module
    from src.core.qwen3.diarize_ort import fast_clustering as from_ort

    assert from_ort is from_module


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"num_clusters": 3}, {"threshold": 0.5}, {"max_exact_points": 8000}, {"max_exact_points": 0}],
)
def test_fast_clustering_exact_path_bitwise_identical_to_reference(kwargs):
    """N <= max_exact_points (或 <=0 关闭子采样) 必须与既有精确路径逐位一致."""
    from src.core.qwen3.diarize_clustering import fast_clustering

    rng = np.random.RandomState(3)
    emb = rng.randn(60, 16).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    reference_kwargs = {k: v for k, v in kwargs.items() if k != "max_exact_points"}
    np.testing.assert_array_equal(
        fast_clustering(emb, **kwargs), _exact_reference(emb, **reference_kwargs)
    )


def test_fast_clustering_subsamples_large_n_with_high_purity(monkeypatch):
    """N=600 > max_exact_points=200: 4 簇精准分开、0-based 连续 int32、纯度 >= 99%."""
    from src.core.qwen3 import diarize_clustering

    spy = _LogSpy()
    monkeypatch.setattr(diarize_clustering, "logger", spy)
    emb, truth = _interleaved_four_speakers(n=600, dim=32)

    labels = diarize_clustering.fast_clustering(emb, max_exact_points=200)

    assert labels.shape == (600,)
    assert labels.dtype == np.int32
    assert set(labels.tolist()) == {0, 1, 2, 3}, f"应精准聚出 4 簇, got {sorted(set(labels.tolist()))}"
    # 纯度: 每个预测簇内占多数的真实说话人样本数之和 / N
    purity = sum(
        int(np.bincount(truth[labels == k]).max()) for k in range(4)
    ) / emb.shape[0]
    assert purity >= 0.99, f"代表点子采样聚类纯度不足: {purity:.4f}"
    # 失败可见性: 结构化日志可 grep
    subsampled = [m for m in spy.messages if "QWEN3-DIARIZE-CLUSTER-SUBSAMPLED" in m]
    assert len(subsampled) == 1, f"应恰好打一条子采样日志, got {spy.messages}"
    assert "n=600" in subsampled[0] and "max_exact=200" in subsampled[0] and "clusters=4" in subsampled[0]


def test_fast_clustering_subsampled_path_respects_fixed_num_clusters():
    """子采样路径下 num_clusters 仍生效 (显式簇数不被 threshold 覆盖)."""
    from src.core.qwen3.diarize_clustering import fast_clustering

    emb, _truth = _interleaved_four_speakers(n=600, dim=32, seed=1)
    labels = fast_clustering(emb, num_clusters=2, max_exact_points=200)

    assert labels.shape == (600,)
    assert labels.dtype == np.int32
    assert set(labels.tolist()) == {0, 1}
