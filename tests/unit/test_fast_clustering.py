"""Python FastClustering + TitaNet ORT embedding 单测.

FastClustering: sherpa-onnx 兼容 — cosine distance + average linkage agglomerative,
两种 cut 模式: 固定 num_clusters 或 threshold cut.

TitaNet ORT embedding: log-mel (commit 6 实现) + ORT inference + L2 normalize.
mock ORT session, 不真实加载模型.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest


# ==================== fast_clustering ====================


def test_fast_clustering_empty_embeddings_returns_empty_labels():
    from src.core.qwen3.diarize_ort import fast_clustering

    labels = fast_clustering(np.zeros((0, 192), dtype=np.float32))
    assert labels.shape == (0,)


def test_fast_clustering_single_embedding_returns_single_zero_label():
    from src.core.qwen3.diarize_ort import fast_clustering

    emb = np.zeros((1, 192), dtype=np.float32)
    emb[0, 0] = 1.0
    labels = fast_clustering(emb)
    assert labels.tolist() == [0]


def test_fast_clustering_two_orthogonal_embeddings_returns_two_distinct_labels():
    """两正交 (cosine dist=1) embeddings → 距离 > threshold → 2 clusters."""
    from src.core.qwen3.diarize_ort import fast_clustering

    emb = np.zeros((2, 4), dtype=np.float32)
    emb[0, 0] = 1.0
    emb[1, 1] = 1.0
    labels = fast_clustering(emb, threshold=0.5)
    assert len(set(labels.tolist())) == 2


def test_fast_clustering_three_close_embeddings_collapse_to_one():
    """三 embedding 几乎同向 (cosine dist ~0) → 1 cluster."""
    from src.core.qwen3.diarize_ort import fast_clustering

    rng = np.random.RandomState(0)
    base = rng.randn(192).astype(np.float32)
    base /= np.linalg.norm(base)
    emb = np.stack([base, base + 0.01 * rng.randn(192), base + 0.01 * rng.randn(192)])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    labels = fast_clustering(emb.astype(np.float32), threshold=0.5)
    assert len(set(labels.tolist())) == 1


def test_fast_clustering_num_clusters_overrides_threshold():
    """显式 num_clusters=2 强制 2 簇, 即使 threshold 会判 4 簇."""
    from src.core.qwen3.diarize_ort import fast_clustering

    rng = np.random.RandomState(1)
    emb = rng.randn(8, 16).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = fast_clustering(emb, num_clusters=2)
    assert len(set(labels.tolist())) == 2


def test_fast_clustering_labels_are_zero_based_contiguous():
    """labels 应该是 0..K-1 连续 int, 不留间隙."""
    from src.core.qwen3.diarize_ort import fast_clustering

    rng = np.random.RandomState(2)
    emb = rng.randn(5, 8).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = fast_clustering(emb, num_clusters=3)
    s = set(labels.tolist())
    assert s == set(range(len(s)))


# ==================== 固定簇数: 超长音频微簇压缩不得压掉请求的簇数 ====================


def _two_speaker_embeddings(
    n_per: int, sep_cos_dist: float, spread: float, seed: int = 0
) -> np.ndarray:
    """两个说话人簇: 簇间余弦距离 sep_cos_dist, 簇内按 spread 扰动."""
    rng = np.random.RandomState(seed)
    dim = 8
    first = np.zeros(dim)
    first[0] = 1.0
    theta = np.arccos(1.0 - sep_cos_dist)
    second = np.zeros(dim)
    second[0] = np.cos(theta)
    second[1] = np.sin(theta)
    points = []
    for center in (first, second):
        for _ in range(n_per):
            vec = center + rng.randn(dim) * spread
            points.append(vec / np.linalg.norm(vec))
    return np.asarray(points, dtype=np.float32)


def test_fixed_num_clusters_survives_tight_initial_micro_cover():
    """两位说话人比初始紧半径更近时, 微簇压缩不得合并成 1 个代表点再静默塌成 1 簇."""
    from src.core.qwen3.diarize_clustering import fast_clustering

    emb = _two_speaker_embeddings(n_per=30, sep_cos_dist=0.02, spread=0.005)
    labels = fast_clustering(emb, num_clusters=2, threshold=0.9, max_exact_points=8)

    assert len(set(labels.tolist())) == 2
    assert len(set(labels[:30].tolist())) == 1
    assert len(set(labels[30:].tolist())) == 1
    assert labels[0] != labels[30]


def test_fixed_num_clusters_survives_eps_expansion():
    """n > max_exact_points 且簇间距离 < threshold*0.5 时, 扩半径不得把代表点降到簇数以下."""
    from src.core.qwen3.diarize_clustering import _micro_cluster_compress, fast_clustering

    emb = _two_speaker_embeddings(n_per=60, sep_cos_dist=0.2, spread=0.12)
    normed = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    centers, mapping, _eps = _micro_cluster_compress(
        normed, max_points=2, threshold=0.9, min_centers=2
    )
    assert len(centers) >= 2
    assert mapping.shape == (120,)

    labels = fast_clustering(emb, num_clusters=2, threshold=0.9, max_exact_points=2)
    assert len(set(labels.tolist())) == 2
    assert labels[0] != labels[60]


def test_exact_cluster_fixed_num_clusters_survives_distance_ties():
    """4 个两两等距 (余弦距离恒为 1) 的 embedding: 距离平局不得把它们并成 1 簇."""
    from src.core.qwen3.diarize_clustering import _exact_cluster, fast_clustering

    emb = np.eye(4, 8, dtype=np.float32)
    for requested in (2, 3, 4):
        labels = _exact_cluster(emb, requested, threshold=0.9, method="complete")
        assert len(set(labels.tolist())) == requested, (requested, labels)
        assert labels.dtype == np.int32

    labels = fast_clustering(emb, num_clusters=2)
    assert len(set(labels.tolist())) == 2
    # 请求簇数超出样本数/为 1 时按样本数封顶，不抛错也不多簇。
    assert len(set(fast_clustering(emb, num_clusters=10).tolist())) == 4
    assert len(set(fast_clustering(emb, num_clusters=1).tolist())) == 1


# ==================== compute_titanet_embedding ====================


def _make_titanet_session(out_dim: int = 192, expects_length: bool = False):
    sess = MagicMock()
    in_audio = MagicMock()
    in_audio.name = "audio_signal"
    inputs = [in_audio]
    if expects_length:
        in_len = MagicMock()
        in_len.name = "length"
        inputs.append(in_len)
    sess.get_inputs.return_value = inputs

    def fake_run(_, feed):
        mel = feed["audio_signal"]
        assert mel.dtype == np.float32
        assert mel.ndim == 3
        assert mel.shape[1] == 80
        # 输出 (1, out_dim) 全 1
        return [np.ones((1, out_dim), dtype=np.float32)]

    sess.run.side_effect = fake_run
    return sess


def test_compute_titanet_embedding_returns_192_dim_normalized():
    from src.core.qwen3.diarize_ort import compute_titanet_embedding

    sess = _make_titanet_session(out_dim=192)
    audio = np.random.RandomState(0).randn(16000).astype(np.float32) * 0.1
    emb = compute_titanet_embedding(audio, sess)
    assert emb.shape == (192,)
    assert emb.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(emb), 1.0, atol=1e-5)


def test_compute_titanet_embedding_handles_length_input():
    """sherpa nemo-titanet ONNX 有 2 inputs (mel + length), 我们要喂 length tensor."""
    from src.core.qwen3.diarize_ort import compute_titanet_embedding

    sess = _make_titanet_session(expects_length=True)

    captured: dict[str, np.ndarray] = {}

    def capture_run(_, feed):
        captured.update(feed)
        return [np.ones((1, 192), dtype=np.float32)]

    sess.run.side_effect = capture_run
    audio = np.random.RandomState(1).randn(8000).astype(np.float32) * 0.1
    _ = compute_titanet_embedding(audio, sess)
    # 至少要喂 audio_signal + length
    assert "audio_signal" in captured
    assert "length" in captured
    assert captured["length"].dtype == np.int64
    # length 值 = mel T_mel
    assert captured["length"].shape == (1,)
    assert captured["length"][0] == captured["audio_signal"].shape[-1]


def test_compute_titanet_embedding_zero_audio_returns_zero_safe():
    """全 0 audio: 不 NaN, embedding 也能合理 normalize (或者全 0)."""
    from src.core.qwen3.diarize_ort import compute_titanet_embedding

    sess = _make_titanet_session(out_dim=192)
    audio = np.zeros(16000, dtype=np.float32)
    emb = compute_titanet_embedding(audio, sess)
    assert emb.shape == (192,)
    assert np.isfinite(emb).all()


# ==================== 固定簇数: 压缩上限 / 重复 embedding / 最远点采样 ====================


def test_fixed_num_clusters_above_max_exact_points_not_truncated():
    """固定簇数超过 max_exact_points 时直接精确聚类, 不得把上限截断成 max_exact_points."""
    from src.core.qwen3.diarize_clustering import fast_clustering

    emb = np.eye(10, 16, dtype=np.float32)
    labels = fast_clustering(emb, num_clusters=6, threshold=0.9, max_exact_points=4)

    assert len(set(labels.tolist())) == 6
    assert labels.dtype == np.int32


def test_fixed_num_clusters_with_many_duplicate_embeddings_preserves_clusters():
    """18 行重复 speaker A + 2 行 speaker B (与 A 距离 < 初始 eps): 仍须切出 2 簇."""
    from src.core.qwen3.diarize_clustering import fast_clustering

    a = np.zeros(8, dtype=np.float32)
    a[0] = 1.0
    theta = np.arccos(0.98)  # cos distance 0.02, 落在初始紧半径 eps=0.05 内
    b = np.zeros(8, dtype=np.float32)
    b[0] = np.cos(theta)
    b[1] = np.sin(theta)
    emb = np.vstack([np.tile(a, (18, 1)), np.tile(b, (2, 1))])

    labels = fast_clustering(emb, num_clusters=2, threshold=0.9, max_exact_points=5)

    assert len(set(labels.tolist())) == 2
    assert len(set(labels[:18].tolist())) == 1
    assert len(set(labels[18:].tolist())) == 1
    assert labels[0] != labels[18]


def test_fixed_num_clusters_farthest_point_never_selects_duplicate_indices():
    """最远点采样遇到近重复输入时不得重复选中同一索引或把两说话人塌成一簇."""
    from src.core.qwen3.diarize_clustering import _micro_cluster_compress, fast_clustering

    dim = 16
    points = []
    # 两个正交说话人方向, 每个方向 10 个近重复变体 (角度 0.05 rad, 距离 > eps=0.001)
    for speaker in range(2):
        for j in range(1, 11):
            vec = np.zeros(dim, dtype=np.float32)
            vec[speaker] = 1.0
            vec[2 + speaker] = j * 0.05
            points.append(vec / np.linalg.norm(vec))
    emb = np.asarray(points, dtype=np.float32)

    centers, mapping, eps = _micro_cluster_compress(
        emb, max_points=4, threshold=0.001, min_centers=2
    )
    assert len(centers) == 4
    assert np.unique(centers, axis=0).shape[0] == 4
    assert mapping.shape == (20,)
    assert eps == 0.001

    labels = fast_clustering(
        emb, num_clusters=2, threshold=0.001, max_exact_points=4
    )
    assert len(set(labels.tolist())) == 2
    assert labels[0] != labels[10]
