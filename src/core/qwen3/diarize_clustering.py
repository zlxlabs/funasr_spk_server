"""Qwen3 diarize 聚类 — sherpa-onnx FastClustering 兼容 + 超长音频代表点子采样.

从 src/core/qwen3/diarize_ort.py 抽出 (Card Q1):
1. diarize_ort.py 必须压在 800 行红线内;
2. 6-9h 极端超长音频 (生产 Max=9.1h) 的 O(N^2) pdist 距离矩阵把进程 RSS 推到
   PM2 8G 红线之外 — 真机 N=22,500 (约 9h): pdist(float64) + linkage 耗时
   44.14s 且新增 +4,106 MB RSS。

两条路径:
1. 精确路径 (n <= max_exact_points 或 max_exact_points <= 0): cosine pdist +
   linkage; untied cuts preserve the existing labels.
2. 超长路径: 全量紧半径微簇压缩，再对微簇中心精确聚类。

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

# 中心映射的分块行数 (每块 (4096, D) float32, 不物化全量相似度矩阵)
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
        if len(np.unique(labels)) < num_clusters:
            # Cut by merge count when a distance tie prevents a horizontal cut.
            n = len(embeddings)
            merges = n - min(num_clusters, n)
            parents = np.arange(n + merges)
            for parent, children in enumerate(Z[:merges, :2].astype(np.intp), start=n):
                parents[children] = parent
            for i in range(len(parents) - 1, -1, -1):
                parents[i] = parents[parents[i]]
            labels = parents[:n]
    else:
        labels = fcluster(Z, t=threshold, criterion="distance")
    uniq = np.unique(labels)
    remap = {old: new for new, old in enumerate(uniq)}
    return np.array([remap[v] for v in labels], dtype=np.int32)


def _micro_cluster_compress(
    embeddings: np.ndarray, max_points: int, threshold: float, *, floor: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """顺序覆盖所有样本；规模过大时逐步合并中心，最终以最远点限制规模。"""
    eps = min(0.05, max(threshold * 0.1, 1e-3))
    limit = max(eps, threshold * 0.5)

    def cover(points: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
        """按输入顺序建立固定中心，批量处理已覆盖点。"""
        centers = np.empty_like(points)
        mapping = np.empty(len(points), dtype=np.int32)
        count = 0
        for start in range(0, len(points), 256):
            block = points[start : start + 256]
            if count:
                sims = np.einsum("ij,kj->ik", block, centers[:count], optimize=False)
                best = sims.argmax(axis=1)
                covered = sims[np.arange(len(block)), best] >= 1 - radius
            else:
                best = np.zeros(len(block), dtype=np.int32)
                covered = np.zeros(len(block), dtype=bool)
            for j in range(len(block)):
                # 新中心可能比块开始时已有的中心更接近当前点。
                if not covered[j]:
                    sim = centers[:count] @ block[j]
                    if count and sim.max() >= 1 - radius:
                        best[j] = int(sim.argmax())
                    else:
                        best[j] = count
                        centers[count] = block[j]
                        count += 1
            mapping[start : start + len(block)] = best
        return centers[:count], mapping

    centers, mapping = cover(embeddings, eps)
    while len(centers) < floor and eps > 0:
        eps = eps * 0.5 if eps * 0.5 >= 1e-6 else 0.0
        centers, mapping = cover(embeddings, eps)
    if len(centers) < floor:
        # Identical directions cannot be split by radius; preserve distinct source rows.
        _, source_rows = np.unique(mapping, return_index=True)
        remaining = np.ones(len(embeddings), dtype=bool)
        remaining[source_rows] = False
        extra = np.flatnonzero(remaining)[:floor - len(centers)]
        mapping[extra] = np.arange(len(centers), floor)
        centers = np.concatenate((centers, embeddings[extra]))
    while len(centers) > max_points and 0.0 < eps < limit:
        next_eps = min(eps * 2, limit)
        merged, remap = cover(centers, next_eps)
        if len(merged) < floor:
            break
        centers, eps = merged, next_eps
        mapping = remap[mapping]
    if len(centers) > max_points:
        # 最远点采样确定性覆盖方向，再分块映射全部中心。
        chosen = np.empty(max_points, dtype=np.int32)
        chosen[0] = 0
        nearest = np.full(len(centers), -np.inf, dtype=np.float32)
        selected = np.zeros(len(centers), dtype=bool)
        for i in range(max_points):
            selected[chosen[i]] = True
            nearest = np.maximum(nearest, centers @ centers[chosen[i]])
            if i + 1 < max_points:
                chosen[i + 1] = int(np.argmin(np.where(selected, np.inf, nearest)))
        representatives = centers[chosen]
        remap = np.empty(len(centers), dtype=np.int32)
        for start in range(0, len(centers), _ASSIGN_CHUNK_ROWS):
            block = centers[start : start + _ASSIGN_CHUNK_ROWS]
            remap[start : start + len(block)] = (block @ representatives.T).argmax(axis=1)
        remap[chosen] = np.arange(max_points)
        centers = representatives
        mapping = remap[mapping]
    return centers, mapping, eps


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
        max_exact_points: 精确路径的样本数上限; N 超过时走微簇压缩聚类.
            <= 0 表示永远走精确路径 (旧行为).

    Raises:
        ValueError: Both the input size and the requested cluster count exceed the enabled cap.

    Returns:
        (N,) int32 labels in [0, K) — 0-based 连续.
    """
    n = int(embeddings.shape[0])
    if n == 0:
        return np.array([], dtype=np.int32)
    if 0 < max_exact_points < n and num_clusters is not None and num_clusters > max_exact_points:
        raise ValueError(f"num_clusters ({num_clusters}) exceeds max_exact_points ({max_exact_points}) memory cap")
    if num_clusters is not None and num_clusters >= n:
        return np.arange(n, dtype=np.int32)
    if n == 1:
        return np.array([0], dtype=np.int32)
    if max_exact_points <= 0 or n <= max_exact_points:
        return _exact_cluster(embeddings, num_clusters, threshold, method)

    normed = embeddings.astype(np.float32)
    normed /= np.maximum(np.linalg.norm(normed, axis=1, keepdims=True), 1e-12)
    centers, mapping, eps = _micro_cluster_compress(
        normed, max_exact_points, threshold, floor=num_clusters or 1,
    )
    micro_labels = _exact_cluster(centers, num_clusters, threshold, method)
    _, labels = np.unique(micro_labels[mapping], return_inverse=True)
    labels = labels.astype(np.int32)
    total_clusters = int(labels.max()) + 1
    logger.info(
        f"{SUBSAMPLED_LOG_MARKER} n={n} max_exact={max_exact_points} "
        f"micro={len(centers)} eps={eps:.4f} clusters={total_clusters}"
    )
    return labels
