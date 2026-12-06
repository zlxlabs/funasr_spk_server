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
import weakref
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


def test_fast_clustering_subsampling_recovers_rare_speaker_missed_by_stride(monkeypatch):
    """未被等距采样命中的短暂说话人仍应形成独立簇。"""
    from src.core.qwen3 import diarize_clustering

    spy = _LogSpy()
    monkeypatch.setattr(diarize_clustering, "logger", spy)
    emb, truth = _interleaved_four_speakers()
    rare_idx = np.array([2, 3, 4])
    assert set(rare_idx).isdisjoint(set(np.linspace(0, 599, 100, dtype=np.int64)))
    emb[rare_idx] = np.eye(1, 32, 4, dtype=np.float32)

    labels = diarize_clustering.fast_clustering(emb, max_exact_points=100)

    assert len(set(labels)) == 5
    assert len(set(labels[rare_idx])) == 1
    main_idx = np.setdiff1d(np.arange(600), rare_idx)
    assert len({labels[main_idx[truth[main_idx] == k][0]] for k in range(4)}) == 4
    assert labels[rare_idx[0]] not in set(labels[main_idx])
    assert any("clusters=5" in msg and "micro=" in msg for msg in spy.messages)



def test_fast_clustering_rare_speaker_near_centroid_but_far_from_member():
    """稀有样本靠近质心，仍须遵守完整链接的最远成员距离。"""
    from src.core.qwen3.diarize_clustering import fast_clustering

    angle = np.deg2rad(20)
    left = np.array([np.cos(angle), np.sin(angle), 0], dtype=np.float32)
    right = np.array([np.cos(angle), -np.sin(angle), 0], dtype=np.float32)
    rare = np.array([0.35, 0.7, np.sqrt(1 - 0.35**2 - 0.7**2)], dtype=np.float32)
    emb = np.tile(np.stack([left, right]), (100, 1))
    emb[[2, 3]] = rare
    assert 1 - rare[0] < 0.9
    assert 1 - np.dot(rare, right) > 0.9
    assert set([2, 3]).isdisjoint(np.linspace(0, 199, 30, dtype=np.int64))

    exact = fast_clustering(emb, max_exact_points=0)
    labels = fast_clustering(emb, max_exact_points=30)
    main = np.setdiff1d(np.arange(len(emb)), [2, 3])
    assert len(set(exact)) == 2
    assert len(set(labels)) == 2
    assert len(set(labels[main])) == 1
    assert labels[2] == labels[3] != labels[main[0]]
    np.testing.assert_array_equal(labels[:, None] == labels, exact[:, None] == exact)


def test_fast_clustering_caps_micro_clusters_for_orthogonal_inputs(monkeypatch):
    """极端离散输入也须限制精确聚类规模，并稳定返回全量标签。"""
    from src.core.qwen3 import diarize_clustering

    spy = _LogSpy()
    monkeypatch.setattr(diarize_clustering, "logger", spy)
    emb = np.eye(80, dtype=np.float32)
    labels = diarize_clustering.fast_clustering(emb, max_exact_points=10)
    repeated = diarize_clustering.fast_clustering(emb, max_exact_points=10)
    assert labels.shape == (80,)
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, repeated)
    assert len(set(labels)) == 10
    assert all("micro=10" in message for message in spy.messages)

def test_fast_clustering_subsampled_path_respects_fixed_num_clusters():
    """子采样路径下 num_clusters 仍生效 (显式簇数不被 threshold 覆盖)."""
    from src.core.qwen3.diarize_clustering import fast_clustering

    emb, _truth = _interleaved_four_speakers(n=600, dim=32, seed=1)
    labels = fast_clustering(emb, num_clusters=2, max_exact_points=200)

    assert labels.shape == (600,)
    assert labels.dtype == np.int32
    assert set(labels.tolist()) == {0, 1}


# ==================== 3. TitaNet 流式按需切片 + ORT arena ====================


def _ordered_fixture():
    """覆盖过短 / clamp / 多段拼接 / NaN 四类语义 (min_samples=250, 采样数=4000).

    Returns: (audio, pairs, sample_ranges, 期望 valid_pairs, 期望各段样本数).
    """
    audio = np.arange(4000, dtype=np.float32)
    pairs = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
    sample_ranges = [
        [(0, 600)],
        [(0, 700)],
        [(0, 200)],  # 总采样数 < min_samples → 跳过
        [(0, 800), (900, 1000)],  # 多段拼接 → 900
        [(3900, 5000)],  # clamp 到 num_audio_samples → 100 < 250 → 跳过
        [(0, 950)],  # NaN embedding → 剔除
    ]
    return audio, pairs, sample_ranges, [(0, 0), (0, 1), (1, 1)], [600, 700, 900]


def _fake_embedding_factory(refs=None, alive_at_call=None):
    """返回 fake compute_titanet_embedding: 值 = 段长, 950 段吐 NaN; 可选记录弱引用."""

    def fake_embedding(seg_audio, _sess, **_kwargs):
        if refs is not None:
            alive_at_call.append(sum(1 for ref in refs if ref() is not None))
            refs.append(weakref.ref(seg_audio))
        emb = np.full(192, float(seg_audio.shape[0]), dtype=np.float32)
        if seg_audio.shape[0] == 950:
            emb[0] = np.nan
        return emb

    return fake_embedding


def test_extract_titanet_embeddings_ordered_concurrent_matches_serial(monkeypatch):
    """并发 (max_workers=4) 与串行 (1) 输出完全一致: 保序 + 剔过短段/NaN."""
    import src.core.qwen3.diarize_ort as diarize_ort

    audio, pairs, sample_ranges, want_pairs, want_lengths = _ordered_fixture()
    monkeypatch.setattr(
        diarize_ort, "compute_titanet_embedding", _fake_embedding_factory()
    )

    def run(max_workers: int):
        return diarize_ort._extract_titanet_embeddings_ordered(
            audio, pairs, sample_ranges, MagicMock(),
            min_samples=250, num_audio_samples=4000, max_workers=max_workers,
        )

    serial_embs, serial_pairs = run(1)
    concurrent_embs, concurrent_pairs = run(4)

    assert serial_pairs == want_pairs
    assert [int(e[0]) for e in serial_embs] == want_lengths
    assert concurrent_pairs == serial_pairs, "并发必须保序 (pool.map)"
    assert len(concurrent_embs) == len(serial_embs)
    for serial_emb, concurrent_emb in zip(serial_embs, concurrent_embs):
        np.testing.assert_array_equal(serial_emb, concurrent_emb)


def test_extract_titanet_embeddings_ordered_releases_segment_audio(monkeypatch):
    """流式按需切片: 串行提取时此前切片的段音频必须已释放 (禁止预物化 candidates)."""
    import src.core.qwen3.diarize_ort as diarize_ort

    audio, pairs, sample_ranges, _want_pairs, _want_lengths = _ordered_fixture()
    refs: list = []
    alive_at_call: list[int] = []
    monkeypatch.setattr(
        diarize_ort, "compute_titanet_embedding",
        _fake_embedding_factory(refs=refs, alive_at_call=alive_at_call),
    )

    diarize_ort._extract_titanet_embeddings_ordered(
        audio, pairs, sample_ranges, MagicMock(),
        min_samples=250, num_audio_samples=4000, max_workers=1,
    )

    assert len(refs) == 4, f"应只对 4 个够长项提 embedding (NaN 项也在提取后才剔), got {len(refs)}"
    assert max(alive_at_call) == 0, (
        f"提取第 k 项时前 k-1 项的段音频必须已释放, 实测同时存活 {alive_at_call}"
    )
    assert all(ref() is None for ref in refs), "返回后不得残留任何段音频引用"


def test_extract_titanet_embeddings_ordered_concurrent_holds_at_most_worker_slices(monkeypatch):
    """并发提取: 同一时刻存活的段音频不超过 max_workers-1 个其他在途项."""
    import src.core.qwen3.diarize_ort as diarize_ort

    audio = np.arange(20000, dtype=np.float32)
    pairs = [(i, 0) for i in range(8)]
    sample_ranges = [[(i * 100, i * 100 + 900)] for i in range(8)]
    refs: list = []
    alive_at_call: list[int] = []
    monkeypatch.setattr(
        diarize_ort, "compute_titanet_embedding",
        _fake_embedding_factory(refs=refs, alive_at_call=alive_at_call),
    )

    max_workers = 4
    diarize_ort._extract_titanet_embeddings_ordered(
        audio, pairs, sample_ranges, MagicMock(),
        min_samples=250, num_audio_samples=20000, max_workers=max_workers,
    )

    assert len(refs) == 8
    assert max(alive_at_call) <= max_workers - 1, (
        f"并发时在途段音频超过 max_workers: {alive_at_call}"
    )
    assert all(ref() is None for ref in refs)


def test_get_titanet_session_disables_cpu_mem_arena(monkeypatch):
    """enable_cpu_mem_arena=False 透传到 ORT SessionOptions, 且纳入 cache key."""
    import onnxruntime

    import src.core.qwen3.diarize_ort as diarize_ort

    captured: list = []

    def fake_init(model_path, sess_options=None, providers=None):
        captured.append(sess_options)
        return MagicMock()

    monkeypatch.setattr(onnxruntime, "InferenceSession", fake_init)
    diarize_ort.reset_session_cache()

    diarize_ort._get_titanet_session(
        "/arena.onnx", providers=["CPUExecutionProvider"],
        intra_threads=1, inter_threads=1, enable_cpu_mem_arena=False,
    )
    diarize_ort._get_titanet_session(
        "/arena.onnx", providers=["CPUExecutionProvider"],
        intra_threads=1, inter_threads=1,
    )

    assert captured[0].enable_cpu_mem_arena is False, "arena 必须显式关闭"
    assert captured[1].enable_cpu_mem_arena is True, "默认 None 不得改 ORT 默认行为"
    assert len(captured) == 2, "arena 取值必须纳入 cache key (否则复用错 session)"


@pytest.mark.parametrize("workers,expected", [(4, False), (1, None)])
def test_run_diarization_ort_cuda_passes_arena_flag(tmp_path, monkeypatch, workers, expected):
    """titanet_embed_workers>1 时关 arena (多线程变长输入不再无限囤积堆内存)."""
    import src.core.qwen3.diarize_ort as diarize_ort

    wav = tmp_path / "tiny.wav"
    sf.write(str(wav), np.zeros(16000 * 5, dtype=np.float32), 16000)
    captured: dict = {}

    def spy_titanet(*args, **kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(diarize_ort, "_get_pyannote_session", lambda *a, **k: MagicMock())
    monkeypatch.setattr(diarize_ort, "_get_titanet_session", spy_titanet)
    # 单 chunk 特例: 分段后直接返回, 不跑 embedding (只验 session 构造实参)
    monkeypatch.setattr(
        diarize_ort, "run_segmentation_chunks",
        lambda *a, **k: ([0], [np.zeros((589, 3), dtype=np.int8)]),
    )

    diarize_ort.run_diarization_ort_cuda(
        str(wav), "/fake/seg.onnx", "/fake/emb.onnx", titanet_embed_workers=workers,
    )

    assert captured["enable_cpu_mem_arena"] is expected


# ==================== 4. audio_io 单声道零拷贝 ====================


def test_load_audio_mono_16k_mono_is_zero_copy_view(tmp_path):
    """单声道 WAV: 返回 1D float32 视图, 不额外拷贝一份 (3h WAV 省 691 MB)."""
    from src.core.qwen3.audio_io import load_audio_mono_16k

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    mono = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    path = tmp_path / "mono.wav"
    sf.write(str(path), mono.reshape(-1, 1), sr, subtype="FLOAT")

    audio, out_sr = load_audio_mono_16k(str(path))

    assert out_sr == sr
    assert audio.ndim == 1
    assert audio.dtype == np.float32
    np.testing.assert_array_equal(audio, mono)
    assert audio.base is not None, "单声道必须零拷贝 view, 不得 mean(axis=1) 再拷一份"


def test_load_audio_mono_16k_stereo_still_averages_channels(tmp_path):
    """双声道仍做均值混音 (右声道说话人不得丢)."""
    from src.core.qwen3.audio_io import load_audio_mono_16k

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    left = np.zeros(sr, dtype=np.float32)
    right = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), np.stack([left, right], axis=1), sr, subtype="FLOAT")

    audio, out_sr = load_audio_mono_16k(str(path))

    assert out_sr == sr
    assert audio.ndim == 1
    np.testing.assert_allclose(audio, (left + right) / 2, atol=1e-6)
    assert float(np.sqrt(np.mean(audio**2))) > 0, "右声道信号丢失"
