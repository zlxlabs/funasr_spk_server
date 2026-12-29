"""Qwen3 diarize 聚类 — sherpa-onnx FastClustering 兼容 + 超长音频代表点子采样.

从 src/core/qwen3/diarize_ort.py 抽出 (Card Q1):
1. diarize_ort.py 必须压在 800 行红线内;
2. 6-9h 极端超长音频 (生产 Max=9.1h) 的 O(N^2) pdist 距离矩阵把进程 RSS 推到
   PM2 8G 红线之外 — 真机 N=22,500 (约 9h): pdist(float64) + linkage 耗时
   44.14s 且新增 +4,106 MB RSS。

两条路径:
1. 精确路径 (n <= max_exact_points、max_exact_points <= 0，或固定簇数
   num_clusters > max_exact_points): cosine pdist + linkage + fcluster, 与抽出
   前的实现逐位一致 — 全部既有单测与 <= 3h 音频不受影响; 固定簇数超过压缩上限
   时也走此路径, 不静默截断簇数。
2. 超长路径: 全量紧半径微簇压缩，再对微簇中心精确聚类。固定簇数时压缩保留了
   `min(num_clusters, n)` 个代表点下限 (必要时逐步收紧 eps 去重, 唯一向量不足时
   用重复行补齐)，精确切簇按 `n - k` 次合并走 linkage 行 (距离平局不会塌成更少簇)。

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


def _cut_fixed_clusters(
    linkage_matrix: np.ndarray, n: int, num_clusters: int
) -> np.ndarray:
    """Cut a linkage matrix into exactly ``min(num_clusters, n)`` flat clusters.

    ``fcluster(..., criterion="maxclust")`` picks one global distance threshold, so
    equal merge distances are all applied at once and can return fewer clusters than
    requested (e.g. four equidistant speakers collapse into one). Keep the threshold
    cut when it already yields the requested count (bit-identical to the legacy path);
    otherwise walk the linkage rows one merge at a time until ``n - k`` merges are
    applied, which always leaves exactly ``k`` clusters (ties broken by row order).
    """
    from scipy.cluster.hierarchy import fcluster

    target = max(1, min(int(num_clusters), n))
    labels = fcluster(linkage_matrix, t=target, criterion="maxclust")
    if len(np.unique(labels)) == target:
        return labels

    parent = np.arange(2 * n - 1)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row in range(n - target):
        left, right = int(linkage_matrix[row, 0]), int(linkage_matrix[row, 1])
        root = find(left)
        parent[find(right)] = root
        parent[n + row] = root
    return np.array([find(i) for i in range(n)])


def _exact_cluster(
    embeddings: np.ndarray,
    num_clusters: Optional[int],
    threshold: float,
    method: str,
) -> np.ndarray:
    """精确路径: cosine pdist + linkage + fcluster, 连续 remap 成 0..K-1 int32.

    临时距离矩阵随本函数作用域释放 (子采样路径下只有代表点规模, 不再是全量 N^2)。
    固定簇数走 :func:`_cut_fixed_clusters`, 避免距离平局时塌成少于请求的簇数。
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    if len(embeddings) == 1:
        return np.array([0], dtype=np.int32)
    dist = pdist(embeddings.astype(np.float64), metric="cosine")
    Z = linkage(dist, method=method)
    if num_clusters is not None:
        labels = _cut_fixed_clusters(Z, len(embeddings), int(num_clusters))
    else:
        labels = fcluster(Z, t=threshold, criterion="distance")
    uniq = np.unique(labels)
    remap = {old: new for new, old in enumerate(uniq)}
    return np.array([remap[v] for v in labels], dtype=np.int32)


def _micro_cluster_compress(
    embeddings: np.ndarray,
    max_points: int,
    threshold: float,
    min_centers: int = 1,
) -> tuple[np.ndarray, np.ndarray, float]:
    """顺序覆盖所有样本；规模过大时逐步合并中心，最终以最远点限制规模。

    ``min_centers`` 是固定簇数模式的代表点下限: 初始紧半径覆盖或扩半径合并一旦会
    跌破该下限就停手；若初始紧半径把不同说话人并掉, 逐步收紧半径 (直至精确去重)
    找回代表点。只有输入本身的不同向量数少于下限时才用重复行补齐, 保证下游精确
    聚类仍能切出请求的簇数。
    """
    eps = min(0.05, max(threshold * 0.1, 1e-3))
    limit = max(eps, threshold * 0.5)
    floor = max(1, min(int(min_centers), len(embeddings)))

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
    while len(centers) < floor and eps > 0.0:
        # 紧半径已把不同说话人并掉: 逐步收紧半径（最后做精确去重覆盖）找回代表点,
        # 避免把含大量重复 embedding 的原样本整批丢给最远点采样。
        next_eps = max(eps / 2, 1e-6) if eps > 1e-6 else 0.0
        merged, remap = cover(embeddings, next_eps)
        eps = next_eps
        centers, mapping = merged, remap
    if len(centers) < floor:
        # eps=0.0 仍不足 floor: 输入本身的不同向量数少于下限（存在重复 embedding）。
        # 保留全部唯一中心, 用剩余原始行补到 floor, 让下游固定簇数切分不塌缩。
        needed = min(floor, len(embeddings)) - len(centers)
        if needed > 0:
            _, first_idx = np.unique(mapping, return_index=True)
            is_representative = np.zeros(len(embeddings), dtype=bool)
            is_representative[first_idx] = True
            extra = np.flatnonzero(~is_representative)[:needed]
            old_count = len(centers)
            centers = np.concatenate([centers, embeddings[extra]], axis=0)
            mapping = mapping.copy()
            mapping[extra] = old_count + np.arange(len(extra), dtype=np.int32)
    while len(centers) > max_points and eps < limit:
        next_eps = min(eps * 2, limit)
        merged, remap = cover(centers, next_eps)
        if len(merged) < floor:
            break
        eps = next_eps
        centers, mapping = merged, remap[mapping]
    if len(centers) > max_points:
        # 最远点采样确定性覆盖方向，再分块映射全部中心；已选索引不再参与下一轮
        # argmin, 防止重复/近重复向量被同一索引反复选中而塌缩代表点集合。
        chosen = np.empty(max_points, dtype=np.int32)
        chosen[0] = 0
        selected = np.zeros(len(centers), dtype=bool)
        selected[0] = True
        nearest = np.full(len(centers), -np.inf, dtype=np.float32)
        for i in range(max_points):
            nearest = np.maximum(nearest, centers @ centers[chosen[i]])
            if i + 1 < max_points:
                masked = nearest.copy()
                masked[selected] = np.inf
                nxt = int(np.argmin(masked))
                chosen[i + 1] = nxt
                selected[nxt] = True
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
            固定时 threshold 不参与切簇: 代表点下限与切簇次数都按请求簇数算.
        threshold: distance > threshold 时停止合并. cosine distance ∈ [0, 2].
        method: scipy.cluster.hierarchy.linkage method.
            - "complete" (默认): 最远距离合并, 与 sherpa HCLUST_METHOD_COMPLETE 一致
            - "average" / "single": 仅实验用
        max_exact_points: 精确路径的样本数上限; N 超过时走微簇压缩聚类.
            <= 0 表示永远走精确路径 (旧行为). 固定簇数超过该上限时也走精确
            路径, 不把请求的簇数截断.

    Returns:
        (N,) int32 labels in [0, K) — 0-based 连续.
    """
    n = int(embeddings.shape[0])
    if n == 0:
        return np.array([], dtype=np.int32)
    if n == 1:
        return np.array([0], dtype=np.int32)
    if num_clusters is not None and int(num_clusters) >= n:
        # 每条形向量自成一簇; 固定簇数上限就是样本数, 无需压缩采样。
        return np.arange(n, dtype=np.int32)
    if (
        max_exact_points <= 0
        or n <= max_exact_points
        or (num_clusters is not None and int(num_clusters) > max_exact_points)
    ):
        # 固定簇数超过压缩上限时直接精确聚类, 不得把代表点下限截断成 max_exact_points。
        return _exact_cluster(embeddings, num_clusters, threshold, method)

    normed = embeddings.astype(np.float32)
    normed /= np.maximum(np.linalg.norm(normed, axis=1, keepdims=True), 1e-12)
    # 固定簇数模式下 threshold 本应被忽略：代表点不得被压到请求簇数以下。
    min_centers = max(1, min(int(num_clusters), n)) if num_clusters is not None else 1
    centers, mapping, eps = _micro_cluster_compress(
        normed, max_exact_points, threshold, min_centers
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
