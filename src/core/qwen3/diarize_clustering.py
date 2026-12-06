"""Qwen3 diarize 聚类 — sherpa-onnx FastClustering 兼容 + 超长音频代表点子采样.

从 src/core/qwen3/diarize_ort.py 抽出 (Card Q1):
1. diarize_ort.py 必须压在 800 行红线内;
2. 6-9h 极端超长音频 (生产 Max=9.1h) 的 O(N^2) pdist 距离矩阵把进程 RSS 推到
   PM2 8G 红线之外 — 真机 N=22,500 (约 9h): pdist(float64) + linkage 耗时
   44.14s 且新增 +4,106 MB RSS。

两条路径:
1. 精确路径 (n <= max_exact_points 或 max_exact_points <= 0): cosine pdist +
   linkage + fcluster, 与抽出前的实现逐位一致 — 全部既有单测与 <= 3h 音频不受影响。
2. 代表点路径 (n > max_exact_points): 等距索引覆盖全时间轴抽代表点 → 精确聚类定
   簇数与 L2 归一化质心 → 全量样本分块做余弦最近质心归属 (不物化全量距离矩阵)。

diarize_ort.py 保留 `from src.core.qwen3.diarize_clustering import fast_clustering`
re-export, 既有 `from src.core.qwen3.diarize_ort import fast_clustering` 导入零破坏。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from loguru import logger

# 失败可见性 grep 锚点 (tests/unit/test_qwen3_prod_readiness.py 锁定)
SUBSAMPLED_LOG_MARKER = "QWEN3-DIARIZE-CLUSTER-SUBSAMPLED"

# 默认精确路径上限: N <= 8000 (约 <= 3h 音频) 保持逐位一致的精确聚类
DEFAULT_MAX_EXACT_POINTS = 8000

# 全量最近质心归属的分块行数 (每块 (4096, D) float32, 不物化全量相似度矩阵)
_ASSIGN_CHUNK_ROWS = 4096


def _exact_cluster(
    embeddings: np.ndarray,
    num_clusters: Optional[int],
    threshold: float,
    method: str,
) -> np.ndarray:
    """精确路径: cosine pdist + linkage + fcluster, 连续 remap 成 0..K-1 int32.

    临时距离矩阵随本函数作用域释放 (子采样路径下只有代表点规模, 不再是全量 N^2)。
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    if len(embeddings) == 1:
        return np.array([0], dtype=np.int32)
    dist = pdist(embeddings.astype(np.float64), metric="cosine")
    Z = linkage(dist, method=method)
    if num_clusters is not None:
        labels = fcluster(Z, t=num_clusters, criterion="maxclust")
    else:
        labels = fcluster(Z, t=threshold, criterion="distance")
    uniq = np.unique(labels)
    remap = {old: new for new, old in enumerate(uniq)}
    return np.array([remap[v] for v in labels], dtype=np.int32)


def _assign_nearest_centroid(
    embeddings: np.ndarray, centroids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """全量样本分块 L2 归一化后与质心做内积, argmax 取最近质心簇标.

    内积 = 余弦相似度 (两侧均 L2 归一化), argmax 即最小 cosine distance 的簇。
    """
    n = int(embeddings.shape[0])
    out = np.empty(n, dtype=np.int32)
    max_sims = np.empty(n, dtype=np.float32)
    for start in range(0, n, _ASSIGN_CHUNK_ROWS):
        block = embeddings[start : start + _ASSIGN_CHUNK_ROWS].astype(np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        block = block / np.maximum(norms, 1e-12)
        sims = block @ centroids.T
        nearest = np.argmax(sims, axis=1)
        out[start : start + block.shape[0]] = nearest
        max_sims[start : start + block.shape[0]] = sims[np.arange(block.shape[0]), nearest]
    return out, max_sims


def fast_clustering(
    embeddings: np.ndarray,
    num_clusters: Optional[int] = None,
    threshold: float = 0.9,
    method: str = "complete",
    max_exact_points: int = DEFAULT_MAX_EXACT_POINTS,
) -> np.ndarray:
    """sherpa-onnx FastClustering 兼容: cosine distance + agglomerative linkage.

    Args:
        embeddings: (N, D) float32, 建议 L2-normalized.
        num_clusters: 固定簇数; None 时按 threshold 截断.
        threshold: distance > threshold 时停止合并. cosine distance ∈ [0, 2].
        method: scipy.cluster.hierarchy.linkage method.
            - "complete" (默认): 最远距离合并, 与 sherpa HCLUST_METHOD_COMPLETE 一致
            - "average" / "single": 仅实验用
        max_exact_points: 精确路径的样本数上限; N 超过时走代表点子采样聚类.
            <= 0 表示永远走精确路径 (旧行为).

    Returns:
        (N,) int32 labels in [0, K) — 0-based 连续.
    """
    n = int(embeddings.shape[0])
    if n == 0:
        return np.array([], dtype=np.int32)
    if n == 1:
        return np.array([0], dtype=np.int32)
    if max_exact_points <= 0 or n <= max_exact_points:
        return _exact_cluster(embeddings, num_clusters, threshold, method)

    # 1. 等距索引覆盖全时间轴抽代表点 (首尾必含, 保留说话人的时间分布)
    idx = np.linspace(0, n - 1, max_exact_points, dtype=np.int64)
    sub = embeddings[idx]
    # 2. 代表点精确聚类定簇数 (距离矩阵规模从 N^2 降到 max_exact_points^2)
    sub_labels = _exact_cluster(sub, num_clusters, threshold, method)
    num_sub_clusters = int(sub_labels.max()) + 1
    # 3. 每簇 L2 归一化质心 (float32, (K, D))
    sub_f32 = sub.astype(np.float32)
    centroids = np.zeros((num_sub_clusters, sub_f32.shape[1]), dtype=np.float32)
    for k in range(num_sub_clusters):
        centroid = sub_f32[sub_labels == k].mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        centroids[k] = centroid / norm if norm > 0 else centroid
    # 4. 全量最近质心归属; 代表点保留精确聚类结果
    labels, max_sims = _assign_nearest_centroid(embeddings, centroids)
    labels[idx] = sub_labels
    orphan_count = 0
    total_clusters = num_sub_clusters
    if num_clusters is None:
        orphan_mask = 1.0 - max_sims > threshold
        orphan_mask[idx] = False
        orphan_idx = np.flatnonzero(orphan_mask)
        orphan_count = int(orphan_idx.size)
        if orphan_count:
            if orphan_count <= max_exact_points:
                orphan_labels = _exact_cluster(embeddings[orphan_idx], None, threshold, method)
            else:
                orphan_labels = fast_clustering(
                    embeddings[orphan_idx], None, threshold, method, max_exact_points
                )
            labels[orphan_idx] = num_sub_clusters + orphan_labels
            total_clusters = int(labels.max()) + 1
    logger.info(
        f"{SUBSAMPLED_LOG_MARKER} n={n} max_exact={max_exact_points} "
        f"clusters={total_clusters} orphans={orphan_count}"
    )
    return labels
