"""MLX Q4 真批处理 Qwen3-ASR 后端 (Card A2, 0.3.5 真实签名已对齐).

两层结构:
1. 纯 NumPy / 框架无关批处理数学 (无 MLX 依赖, Linux 单测可用参考解码器直测):
   split_audio_low_energy_chunks / build_left_padded_prefill_inputs /
   build_decode_step_position_ids / build_decode_step_mask /
   detect_token_repetition / decode_batched_prompts (抽象批解码状态机,
   prefill/step 支持 logits ndarray 与 GPU tuple fast-path 两种返回形态)
2. 真实 MLX 后端适配 (严格惰性导入 — 顶层严禁 import mlx): build_mlx_engine /
   run_asr_mlx / resolve_hf_snapshot_revision / resolve_cached_mlx_revision /
   get_mlx_memory_stats

关键不变式 (卡面锁定): 解码第 t 步 position 严格按槽位 L_i + t (严禁 L_max + t
或标量 cache.offset); 左填充 pad query 行仅 attend-to-self (防 FP16 NaN),
真实 query 行严禁 attend 左 pad key; audio_tower 串行编码。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import psutil
from loguru import logger

from src.core.qwen3.asr import ASRChunkItem, ASRResult
from src.core.qwen3.audio_io import load_audio_mono_16k

# 卡面锁定的错误/日志标记字面量 (失败可见性 grep 锚点)
NONFINITE_LOGITS = "QWEN3-MLX-NONFINITE-LOGITS"
BATCH_CHUNK_FALLBACK = "QWEN3-MLX-BATCH-CHUNK-FALLBACK"

# 左填充/步进掩码加性屏蔽值: -inf 在 FP16 下整行 softmax → NaN, 用 -1e9 杜绝
NEG_INF_MASK: float = -1e9


# ==================== 1. 低能量音频切分 ====================


def _rms_best_cut(audio: np.ndarray, start: int, end: int, sr: int) -> int:
    """在 [start, end) 中段 [25%, 75%] 内找滑动窗 RMS 最低窗中心; 无候选回退中点."""
    n = end - start
    win = max(int(0.10 * sr), 1)
    hop = max(win // 2, 1)
    lo = start + int(0.25 * n)
    hi = start + int(0.75 * n)
    best_score: Optional[float] = None
    best_cut = start + n // 2
    for s in range(lo, hi - win + 1, hop):
        seg = audio[s:s + win]
        score = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        if best_score is None or score < best_score:
            best_score = score
            best_cut = s + win // 2
    # 最小长度保护: 两半都 >= min_sec 才用低能量切点, 否则等分 (切点防退化)
    return int(best_cut)


def _split_rec(
    audio: np.ndarray,
    sr: int,
    start: int,
    end: int,
    max_chunk_sec: float,
    min_chunk_sec: float,
    out: List[Tuple[np.ndarray, float]],
) -> None:
    """递归切分 [start, end) 样本区间, 结果 (波形切片, 起始秒) 顺序追加进 out."""
    n = end - start
    if n <= 1 or (end - start) / sr <= max_chunk_sec:
        out.append((audio[start:end], start / sr))
        return
    cut = _rms_best_cut(audio, start, end, sr)
    # 最小长度保护: 低能量切点致过短半段时回退等分
    if (cut - start) / sr < min_chunk_sec or (end - cut) / sr < min_chunk_sec:
        cut = start + n // 2
    cut = min(max(cut, start + 1), end - 1)
    _split_rec(audio, sr, start, cut, max_chunk_sec, min_chunk_sec, out)
    _split_rec(audio, sr, cut, end, max_chunk_sec, min_chunk_sec, out)


def split_audio_low_energy_chunks(
    audio: np.ndarray,
    sr: int = 16000,
    max_chunk_sec: float = 30.0,
    min_chunk_sec: float = 0.5,
) -> List[Tuple[np.ndarray, float]]:
    """按低能量边界递归切成 <= max_chunk_sec 片段.

    Returns: [(chunk_waveform (原数组视图), offset_sec), ...] 顺序拼接与原音频
    逐样本连续 (offset 单调且相邻 offset == 前段时长)。
    """
    if max_chunk_sec <= 0:
        raise ValueError(f"max_chunk_sec 必须 > 0, got {max_chunk_sec}")
    if min_chunk_sec <= 0:
        raise ValueError(f"min_chunk_sec 必须 > 0, got {min_chunk_sec}")
    audio = np.asarray(audio, dtype=np.float32)
    chunks: List[Tuple[np.ndarray, float]] = []
    _split_rec(audio, sr, 0, audio.shape[0], max_chunk_sec, min_chunk_sec, chunks)
    return chunks

# ==================== 2. 左填充批处理数学 ====================


def build_left_padded_prefill_inputs(
    prompt_lengths: Sequence[int],
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """构造左填充 prefill 的 (pad_lens, position_ids, attention_mask).

    pad_lens[i] = L_max - L_i; position_ids (B, 3, L_max) int32: 槽位 i 左侧
    [0, pad_i) 填 0, [pad_i, L_max) 为 0..L_i-1 (3 个 mRoPE 空间维一致);
    attention_mask (B, 1, L_max, L_max) float32 加性 (-1e9): 左 pad query 行仅
    attend-to-self (防 FP16 NaN), 真实行 attend [pad_i, q] (因果, 严禁 pad key)。
    """
    lengths = [int(x) for x in prompt_lengths]
    if not lengths:
        raise ValueError("prompt_lengths 不能为空")
    if min(lengths) <= 0:
        raise ValueError(f"prompt 长度必须 > 0, got {lengths}")
    B = len(lengths)
    L_max = max(lengths)
    pad_lens = [L_max - L for L in lengths]

    position_ids = np.zeros((B, 3, L_max), dtype=np.int32)
    idx = np.arange(L_max)
    attention_mask = np.full((B, 1, L_max, L_max), NEG_INF_MASK, dtype=np.float32)
    for i, pad_i in enumerate(pad_lens):
        position_ids[i, :, pad_i:] = idx[: L_max - pad_i]
        real_query = idx >= pad_i
        # 真实行: 因果 [pad_i, q]; pad 行: 仅 k == q (self)
        causal = real_query[None, :] & (idx[None, :] <= idx[:, None])
        self_only = (idx[:, None] == idx[None, :]) & ~real_query[None, :]
        attention_mask[i, 0] = np.where(
            causal | self_only, 0.0, NEG_INF_MASK
        ).astype(np.float32)
    return pad_lens, position_ids, attention_mask


def build_decode_step_position_ids(prompt_lengths: Sequence[int], step_idx: int) -> np.ndarray:
    """解码第 t 步的 position_ids (B, 3, 1) int32 — 槽位 i 严格为 L_i + step_idx.

    严禁用全局 L_max + step_idx 或标量 cache.offset: 短槽位 RoPE 相位被推错,
    批内变长 prompt 解码即错 (参考解码器等价测试锁定此不变式)。
    """
    lengths = [int(x) for x in prompt_lengths]
    per_slot = np.asarray(lengths, dtype=np.int32)[:, None, None] + int(step_idx)
    return np.repeat(per_slot, 3, axis=1)  # (B, 3, 1)


def build_decode_step_mask(pad_lens: Sequence[int], total_kv_len: int) -> np.ndarray:
    """解码步掩码 (B, 1, 1, total_kv_len) float32 — 槽位 i 屏蔽 k < pad_i (左 pad key)."""
    pads = np.asarray([int(x) for x in pad_lens], dtype=np.int32)[:, None]  # (B, 1)
    ks = np.arange(int(total_kv_len), dtype=np.int32)[None, :]  # (1, K)
    return np.where(ks >= pads, 0.0, NEG_INF_MASK).astype(np.float32)[:, None, None, :]

# ==================== 3. 重复检测 ====================


def detect_token_repetition(tokens: Sequence[int], threshold: int = 20) -> bool:
    """两阶段重复检测 (对齐上游 generate._detect_repetition 语义): 阶段 1 尾部单
    token 连续重复 >= threshold; 阶段 2 尾部 2..10 token 短模式连续重复 >= 2 次
    且累计覆盖长度 >= threshold。"""
    if threshold <= 0:
        return False
    toks = list(tokens)
    n = len(toks)
    if n == 0:
        return False
    # 阶段 1: 单 token 连续重复
    last = toks[-1]
    run = 0
    for t in reversed(toks):
        if t != last:
            break
        run += 1
    if run >= threshold:
        return True
    # 阶段 2: 2..10 token 短模式连续重复
    for p in range(2, 11):
        if n < 2 * p:
            continue
        block = toks[-p:]
        reps = 0
        i = n
        while i - p >= 0 and toks[i - p:i] == block:
            reps += 1
            i -= p
        if reps >= 2 and reps * p >= threshold:
            return True
    return False

# ==================== 4. 抽象批解码状态机 ====================


def _extract_active_candidates(backend_out, active_slots: Sequence[int], step_idx: Optional[int]) -> dict:
    """归一 backend 输出为 {槽位: next_token}, 仅校验活跃槽位有限性.

    两种形态: (B, V) logits ndarray (参考解码器形态, argmax+isfinite); 或
    (next_tokens (B,), finite_mask (B,)) 2-tuple (MLX GPU 已算好, 只拉回 2B 标量,
    省 (B,V) 约 9.7MB/步拷贝)。NaN/Inf 抛 QWEN3-MLX-NONFINITE-LOGITS;
    冻结槽不校验、不取 token (调用方喂 pad_token_id)。
    """
    bad: List[int] = []
    cand: dict = {}
    if isinstance(backend_out, tuple):
        next_tokens, finite_mask = backend_out
        for i in active_slots:
            if not finite_mask[i]:
                bad.append(i)
            else:
                cand[i] = int(next_tokens[i])
    else:
        logits = np.asarray(backend_out)
        for i in active_slots:
            if not np.all(np.isfinite(logits[i])):
                bad.append(i)
            else:
                cand[i] = int(np.argmax(logits[i]))
    if bad:
        raise RuntimeError(
            f"{NONFINITE_LOGITS}: 活跃槽位 logits 非有限 slots={bad} step={step_idx}"
        )
    return cand


def decode_batched_prompts(
    prompt_lengths: Sequence[int],
    *,
    prefill_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    step_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    eos_token_ids: Iterable[int],
    max_new_tokens_per_slot: "int | Sequence[int]",
    pad_token_id: int,
    repetition_threshold: int = 20,
) -> List[Tuple[List[int], str]]:
    """左填充批解码状态机 (框架无关: prefill_fn/step_fn 由后端适配注入).

    prefill_fn(position_ids, attention_mask) / step_fn(next_tokens, position_ids,
    mask) 均支持两种已物化返回形态: (B, V) 末位置 logits, 或 (next_tokens (B,),
    finite_mask (B,)) GPU fast-path 二元组; eos/pad/repetition_threshold/
    max_new_tokens_per_slot (int 或 per-slot list) 控制终止。

    Returns: [(tokens, finish_reason), ...], reason ∈ {"eos", "length", "repetition"}.

    行为契约: 每步仅校验活跃槽位有限性 (冻结槽不校验); EOS 槽位冻结 (固定喂
    pad_token_id); 单槽 repetition 熔断; 全槽结束后立刻提前终止。
    """
    lengths = [int(x) for x in prompt_lengths]
    B = len(lengths)
    if B == 0:
        raise ValueError("prompt_lengths 不能为空")
    L_max = max(lengths)
    pad_lens = [L_max - L for L in lengths]
    if isinstance(max_new_tokens_per_slot, int):
        budgets = [max_new_tokens_per_slot] * B
    else:
        budgets = [int(x) for x in max_new_tokens_per_slot]
    eos_set = {int(t) for t in eos_token_ids}

    _, position_ids, attention_mask = build_left_padded_prefill_inputs(lengths)
    backend_out = prefill_fn(position_ids, attention_mask)
    slots_out: List[List[int]] = [[] for _ in range(B)]
    finish: List[Optional[str]] = [None] * B
    step_idx = 0

    while True:
        active = [i for i in range(B) if finish[i] is None]
        if not active:
            break
        for i in active:
            if len(slots_out[i]) >= budgets[i]:
                finish[i] = "length"
        active = [i for i in active if finish[i] is None]
        if not active:
            break
        cand = _extract_active_candidates(backend_out, active, step_idx=None)
        for i in active:
            tok = cand[i]
            if tok in eos_set:
                finish[i] = "eos"
                continue
            slots_out[i].append(tok)
            if detect_token_repetition(slots_out[i], repetition_threshold):
                finish[i] = "repetition"
        if all(f is not None for f in finish):
            break
        # EOS 冻结槽固定喂 pad_token_id (KV 对齐), 其 next token 不取
        feed = np.asarray(
            [pad_token_id if finish[i] is not None else cand[i] for i in range(B)],
            dtype=np.int64,
        )
        backend_out = step_fn(
            feed,
            build_decode_step_position_ids(lengths, step_idx),
            build_decode_step_mask(pad_lens, total_kv_len=L_max + step_idx + 1),
        )
        step_idx += 1
    return [(slots_out[i], finish[i] or "length") for i in range(B)]

# ==================== 5. 真实 MLX 后端适配 ====================


@dataclass
class MlxASREngine:
    """MLX Qwen3-ASR 引擎句柄 — 模型 / tokenizer / 不可变身份 / 批处理参数."""
    model: Any
    tokenizer: Any
    session: Any
    model_id: str
    model_revision: Optional[str]
    quant_bits: int
    batch_size: int
    chunk_sec: float
    resolved_model_path: Optional[str]
    eos_token_ids: List[int]
    pad_token_id: int

    def cleanup(self) -> None:
        """释放模型引用并清 MLX 统一内存 cache (幂等; 无 mlx 环境仅安全置空引用)."""
        try:
            import mlx.core as mx
        except ImportError:  # 无 mlx 环境: 仅置空引用
            mx = None
        self.model = None
        self.tokenizer = None
        self.session = None
        # 防重新加载新版本后残留旧 revision (已加载映射只对活引擎有意义)
        _LOADED_MLX_REVISIONS.pop(self.model_id, None)
        if mx is not None:
            _clear_mlx_cache(mx)
        logger.info("MLX ASR 引擎已释放 (引用置空)")


def resolve_hf_snapshot_revision(model_path: Optional[str]) -> Optional[str]:
    """从 HF 缓存路径提取不可变 revision (snapshots/<rev> 目录名); 非 snapshots 布局 → None."""
    if not model_path:
        return None
    parts = Path(str(model_path)).parts
    if "snapshots" in parts:
        i = parts.index("snapshots")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


# 进程级「已实际加载」revision 映射: model_id → 本次 build_mlx_engine 解析出的 revision
_LOADED_MLX_REVISIONS: dict = {}


def reset_loaded_mlx_revisions() -> None:
    """清空已加载 revision 映射 (测试隔离用; 生产进程内单例池无需调用)."""
    _LOADED_MLX_REVISIONS.clear()


def resolve_cached_mlx_revision(model_id: str) -> Optional[str]:
    """解析 MLX 模型的权威 revision (缓存配方摘要用); 无权威真源 → None.

    四层权威真源 (严禁按 snapshots/ 目录名字典序猜选 —— 会静默缓存错配):
    1. 进程内已加载模型的实际 revision (_LOADED_MLX_REVISIONS);
    2. model_id 本身是 snapshots/<rev> 本地路径;
    3. HF 缓存 refs/main 指针 (指向的 snapshot 目录须存在, 否则 None);
    4. 无 refs/main 且仅 1 个 snapshot → 取该唯一目录; >=2 个 → None + 告警.
    """
    if model_id in _LOADED_MLX_REVISIONS:
        return _LOADED_MLX_REVISIONS[model_id]
    if "snapshots" in Path(model_id).parts:
        return resolve_hf_snapshot_revision(model_id)
    base = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    repo = Path(base) / "hub" / ("models--" + model_id.replace("/", "--"))
    ref_main = repo / "refs" / "main"
    if ref_main.is_file():
        ref_rev = ref_main.read_text(encoding="utf-8").strip()
        return ref_rev if ref_rev and (repo / "snapshots" / ref_rev).is_dir() else None
    snapshots = repo / "snapshots"
    revs = sorted(p.name for p in snapshots.iterdir() if p.is_dir()) if snapshots.is_dir() else []
    if len(revs) == 1:
        return revs[0]
    if len(revs) >= 2:
        logger.warning(
            f"QWEN3-MLX-REVISION-AMBIGUOUS: {model_id} 有 {len(revs)} 个 snapshot 且无 refs/main, 拒绝猜选"
        )
    return None


def _resolve_session_model_path(session: Any, model: Any, model_id: str) -> str:
    """提取已解析模型路径 (0.3.5: session.model_info dict 与 model._resolved_model_path 优先)."""
    info = getattr(session, "model_info", None)
    if isinstance(info, dict):
        value = info.get("resolved_model_path")
        if isinstance(value, str) and value:
            return value
    for obj, attr in (
        (model, "_resolved_model_path"),
        (session, "resolved_model_path"),
        (session, "model_path"),
        (model, "model_path"),
        (model, "name_or_path"),
    ):
        value = getattr(obj, attr, None)
        if isinstance(value, str) and value:
            return value
    return model_id


def _resolve_eos_token_ids(tokenizer: Any) -> List[int]:
    """合并 GenerationConfig().eos_token_ids 与 tokenizer.eos_token_id (去重保序).

    上游 0.3.5 默认 [151643, 151645] (<|endoftext|> + <|im_end|>, 缺 151645 会
    永不 EOS); 读取失败或结果为空时兜底 [151643, 151645].
    """
    try:
        from mlx_qwen3_asr.generate import GenerationConfig
        upstream = [int(t) for t in GenerationConfig().eos_token_ids]
    except ImportError:
        upstream = []
    merged: List[int] = list(upstream)
    tok = getattr(tokenizer, "eos_token_id", None)
    if tok is not None and int(tok) not in merged:
        merged.append(int(tok))
    return merged or [151643, 151645]


def build_mlx_engine(
    model_id: str,
    quant_bits: int = 4,
    batch_size: int = 16,
    chunk_sec: float = 30.0,
) -> MlxASREngine:
    """加载 MLX 模型 + tokenizer, 按需 Q4/Q8 量化, 提取不可变 revision (惰性 import)."""
    import mlx.core as mx
    import mlx.nn as mlx_nn
    import mlx_qwen3_asr

    logger.info(f"加载 MLX Qwen3-ASR 引擎: model_id={model_id} quant={quant_bits} batch={batch_size} chunk={chunk_sec}s")
    session = mlx_qwen3_asr.Session(model=model_id, dtype=mx.float16)
    model = session.model
    tokenizer = session.tokenizer
    resolved = _resolve_session_model_path(session, model, model_id)
    revision = resolve_hf_snapshot_revision(resolved)
    _LOADED_MLX_REVISIONS[model_id] = revision  # 记录实际加载的 revision (配方真源)
    if quant_bits in (4, 8) and not getattr(model, "quantized", False):
        mlx_nn.quantize(model, bits=quant_bits, group_size=64)
        # Card A3 P1: 量化是惰性图, 必须 eval 物化到当前线程 Metal stream, 否则
        # transcribe 落另一线程触发 'There is no Stream(gpu, N)' SIGABRT;
        # 同时清掉未量化 FP16 原始权重 cache (真机 RSS 4773MB → 493MB).
        if hasattr(model, "parameters") and hasattr(mx, "eval"):
            mx.eval(model.parameters())
        _clear_mlx_cache(mx)
        logger.info(f"MLX 模型已量化: bits={quant_bits} group_size=64")
    eos_token_ids = _resolve_eos_token_ids(tokenizer)
    pad = getattr(tokenizer, "pad_token_id", None)
    engine = MlxASREngine(
        model=model,
        tokenizer=tokenizer,
        session=session,
        model_id=model_id,
        model_revision=revision,
        quant_bits=quant_bits,
        batch_size=batch_size,
        chunk_sec=chunk_sec,
        resolved_model_path=resolved,
        eos_token_ids=eos_token_ids,
        pad_token_id=pad if pad is not None else eos_token_ids[0],
    )
    logger.success(
        f"MLX 引擎加载完成: revision={revision} eos={engine.eos_token_ids} pad={engine.pad_token_id}"
    )
    return engine


def _clear_mlx_cache(mx) -> None:
    """清 MLX 统一内存 cache — 新版 mx.clear_cache 优先, 旧版回退 mx.metal.clear_cache."""
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
        return
    metal = getattr(mx, "metal", None)
    if metal is not None and hasattr(metal, "clear_cache"):
        metal.clear_cache()


_mlx_stats_degraded_warned = False


def _read_memory_mb(primary, fallback) -> Optional[float]:
    """读单个内存指标 (bytes → MB), mx.get_* 优先、mx.metal.* 回退."""
    for reader in (primary, fallback):
        if reader is None:
            continue
        value = reader()
        if isinstance(value, (int, float)):
            return round(value / (1024 * 1024), 1)
    return None


def get_mlx_memory_stats() -> dict:
    """MLX 统一内存遥测 (active/cache/peak MB): 新版 mx.get_*_memory 优先,
    mx.metal.* 回退; 无 mlx 环境降级全 None 不抛错 (一次性降级日志,
    grep 锚点 QWEN3-MLX-MEMORY-STATS-UNAVAILABLE)。"""
    global _mlx_stats_degraded_warned
    stats: dict = {"active_mb": None, "cache_mb": None, "peak_mb": None}
    try:
        import mlx.core as mx
    except ImportError:
        if not _mlx_stats_degraded_warned:
            _mlx_stats_degraded_warned = True
            logger.warning(
                "QWEN3-MLX-MEMORY-STATS-UNAVAILABLE: mlx.core 不可导入, 遥测降级全 None"
            )
        return stats
    metal = getattr(mx, "metal", None)
    for key, name in (
        ("active_mb", "get_active_memory"),
        ("cache_mb", "get_cache_memory"),
        ("peak_mb", "get_peak_memory"),
    ):
        stats[key] = _read_memory_mb(getattr(mx, name, None), getattr(metal, name, None))
    return stats


def _max_new_tokens(chunk_sec: float) -> int:
    """单 chunk 解码预算: 8 token/s 覆盖最快语速, 截到 [64, 768] 防极端退化."""
    return max(64, min(768, int(chunk_sec * 8)))


def _normalize_forced_language(language: Optional[str]) -> Optional[str]:
    """强制语种归一: auto / 空 / none → None (交模型自动语种检测), 其余走上游规范化.

    上游 canonicalize_language("auto") 会原样返回 "auto", 把 prompt 污染成
    "language auto<asr_text>"; 而 build_prompt_tokens(language=None) +
    parse_asr_output(user_language=None) 原生支持自动语种检测。
    """
    if language is None or str(language).strip().lower() in ("", "auto", "none"):
        return None
    from mlx_qwen3_asr.tokenizer import canonicalize_language

    return canonicalize_language(language)


def _build_prompt_token_ids(tokenizer: Any, n_audio_tokens: int, language: Optional[str], context: Optional[str]) -> List[int]:
    """上游 tokenizer.build_prompt_tokens 薄适配 (0.3.5: n_audio_tokens=, 语言先规范, context 非 None)."""
    return tokenizer.build_prompt_tokens(
        n_audio_tokens=n_audio_tokens, language=language, context=context or "",
    )


def _parse_chunk_output(token_ids: List[int], tokenizer: Any, language: Optional[str]) -> Tuple[str, str]:
    """上游 tokenizer.decode + parse_asr_output 薄适配 → (chunk 文本, 规范化语言).

    0.3.5 契约: 两函数都在 .tokenizer 子模块; parse_asr_output 输入 decode 后的
    raw 文本 + user_language=规范语言 (None = 自动语种检测), 返回 (lang, text)。
    """
    from mlx_qwen3_asr.tokenizer import canonicalize_language, parse_asr_output

    forced_lang = _normalize_forced_language(language)
    raw_text = tokenizer.decode(token_ids)
    lang, text = parse_asr_output(raw_text, user_language=forced_lang)
    return text, (canonicalize_language(lang) or lang)


def _is_cjk_char(ch: str) -> bool:
    """CJK 统一表意文字 (含扩展 A/兼容区) — 拼接空格规则用."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
    )


def _needs_join_space(a: str, b: str) -> bool:
    """块间拼接：仅在两侧都是可拼接字符时补空格；中日韩字符相接不补。"""
    if not a or not b:
        return False
    if not (_is_cjk_char(a) or a.isalnum()) or not (_is_cjk_char(b) or b.isalnum()):
        return False
    if _is_cjk_char(a) and _is_cjk_char(b):
        return False
    return True


def _join_chunk_texts(texts: List[str]) -> str:
    """把各 chunk 文本按 CJK 无空格 / 非 CJK 空格拼接成全文."""
    out = ""
    for text in texts:
        if not text:
            continue
        if out and _needs_join_space(out[-1], text[0]):
            out += " "
        out += text
    return out


def _build_prompt_embeddings(
    engine: MlxASREngine, wave: np.ndarray, language: Optional[str], context: Optional[str]
) -> np.ndarray:
    """单 chunk 串行编码 → (L_i, D) float16 prompt embeddings (audio_tower 不 batch).

    0.3.5 契约: compute_features 在 .audio 子模块返回 (mel, feature_lens);
    audio_tower(mel, feature_lens) → (audio_features (1, n_audio_tokens, D), _);
    prompt 注入用 2D input_ids + audio_mask 三参 _inject_audio_features。
    输出保持 float16 (转 float32 令 KV cache 带宽翻倍)。
    """
    import mlx.core as mx
    from mlx_qwen3_asr.audio import compute_features

    model = engine.model
    mel, feature_lens = compute_features(wave)
    audio_features, _ = model.audio_tower(mel.astype(mx.float16), feature_lens)
    n_audio = int(audio_features.shape[1])
    forced_lang = _normalize_forced_language(language)
    token_ids = _build_prompt_token_ids(engine.tokenizer, n_audio, forced_lang, context)
    input_ids = mx.array([token_ids], dtype=mx.int32)  # 2D (1, L)
    embeds = model._embed_tokens(input_ids, validate_input_ids=True)
    audio_mask = input_ids == model.audio_token_id
    prompt = model._inject_audio_features(embeds, audio_features, audio_mask)  # (1, L, D)
    return np.asarray(prompt[0].astype(mx.float16), dtype=np.float16)


def _decode_one_batch(
    engine: MlxASREngine, chunk_prompts: List[np.ndarray], max_new_tokens: int
) -> List[Tuple[List[int], str]]:
    """对同批 prompt embeddings 做左填充批解码 (批内按 L_i 预排序).

    0.3.5 契约: TextDecoder 参数名 attention_mask= (非 mask=); _embed_tokens 接
    2D (B, 1) 步进 ids + validate_input_ids=False。batch_embeds/掩码均 FP16
    (-1e9 转 FP16 溢出 -inf, 屏蔽位映射 -1e4, exp(-1e4)==0.0); GPU 端
    argmax/isfinite 每步单次 mx.eval 只拉回 2B 标量; 批结束释放大张量并清 cache。
    """
    import mlx.core as mx

    model = engine.model
    lengths = [int(p.shape[0]) for p in chunk_prompts]
    B = len(lengths)
    L_max = max(lengths)
    dim = int(chunk_prompts[0].shape[1])
    # 左填充: pad 区零向量, 掩码保证真实行不读 pad
    pad_lens, position_ids, attention_mask = build_left_padded_prefill_inputs(lengths)
    batch_embeds = np.zeros((B, L_max, dim), dtype=np.float16)
    for i, prompt in enumerate(chunk_prompts):
        arr = np.asarray(prompt, dtype=np.float16)
        batch_embeds[i, pad_lens[i]:pad_lens[i] + arr.shape[0], :] = arr
    # FP16 加性掩码: < 0 的屏蔽位 → -1e4 (-1e9 溢出 -inf)
    fp16_mask = np.where(attention_mask < 0, -1e4, 0.0).astype(np.float16)

    cache = model.create_cache(max_seq_len=L_max + max_new_tokens)

    def _gpu_next_tokens(logits):
        """GPU 端 argmax + per-slot isfinite, 每步单次 mx.eval 只拉回 2B 标量."""
        next_toks = mx.argmax(logits, axis=-1)  # (B,) int
        finite_mask = mx.all(mx.isfinite(logits), axis=-1)  # (B,) bool
        mx.eval(next_toks, finite_mask)
        return np.asarray(next_toks), np.asarray(finite_mask, dtype=bool)

    def prefill_fn(pos, mask):
        hidden = model.model(
            inputs_embeds=mx.array(batch_embeds, dtype=mx.float16),
            position_ids=mx.array(pos),
            attention_mask=mx.array(fp16_mask),
            cache=cache,
        )
        return _gpu_next_tokens(model.lm_head(hidden[:, -1, :]))

    def step_fn(next_tokens, pos, mask):
        emb = model._embed_tokens(
            mx.array(np.asarray(next_tokens, dtype=np.int32)[:, None], dtype=mx.int32),
            validate_input_ids=False,
        )  # 2D (B, 1) → (B, 1, D)
        hidden = model.model(
            inputs_embeds=emb,
            position_ids=mx.array(pos),
            attention_mask=mx.array(np.where(mask < 0, -1e4, 0.0).astype(np.float16)),
            cache=cache,
        )
        return _gpu_next_tokens(model.lm_head(hidden[:, -1, :]))

    results = decode_batched_prompts(
        lengths,
        prefill_fn=prefill_fn,
        step_fn=step_fn,
        eos_token_ids=engine.eos_token_ids,
        max_new_tokens_per_slot=max_new_tokens,
        pad_token_id=engine.pad_token_id,
    )
    del batch_embeds
    cache = None
    _clear_mlx_cache(mx)
    return results


def run_asr_mlx(
    audio_file: str,
    engine: MlxASREngine,
    language: Optional[str] = "Chinese",
    temperature: float = 0.4,
    context: Optional[str] = None,
    *,
    audio: Optional[np.ndarray] = None,
) -> ASRResult:
    """MLX 批处理 ASR; audio 未注入时自行加载，temperature 仅为接口兼容保留。"""
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    t0 = time.time()
    if audio is None:
        audio, sr = load_audio_mono_16k(audio_file)
    else:
        sr = 16000
    t_load = time.time() - t0
    duration = float(audio.shape[0]) / sr if sr else 0.0
    t1 = time.time()
    chunks = split_audio_low_energy_chunks(audio, sr=sr, max_chunk_sec=engine.chunk_sec)
    t_split = time.time() - t1

    # audio_tower 串行编码 (每 chunk 一次, 禁止 batching — 卡面锁定)
    t2 = time.time()
    prompts = [_build_prompt_embeddings(engine, wave, language, context) for wave, _ in chunks]
    t_encode = time.time() - t2

    # 按 L_i 排序分批 (同批长度相近 → pad 占比最小), 结果按原 chunk 下标写回
    order = sorted(range(len(prompts)), key=lambda i: prompts[i].shape[0])
    max_new = _max_new_tokens(engine.chunk_sec)
    results: List[Optional[Tuple[List[int], str]]] = [None] * len(prompts)
    batch_sizes: List[int] = []
    t3 = time.time()
    for start in range(0, len(order), engine.batch_size):
        batch = order[start:start + engine.batch_size]
        batch_sizes.append(len(batch))
        try:
            batch_out = _decode_one_batch(engine, [prompts[i] for i in batch], max_new)
        except RuntimeError as exc:
            # B>1 批 non-finite → 逐 chunk B=1 重试 (B=1 non-finite 继续上抛)
            if NONFINITE_LOGITS not in str(exc) or len(batch) == 1:
                raise
            logger.warning(
                f"{BATCH_CHUNK_FALLBACK}: 批内 non-finite logits (B={len(batch)}), "
                f"逐 chunk B=1 重试 chunks={batch}"
            )
            batch_out = [_decode_one_batch(engine, [prompts[i]], max_new)[0] for i in batch]
        for slot, (tokens, reason) in enumerate(batch_out):
            chunk_i = batch[slot]
            if len(batch) > 1 and (reason in ("repetition", "length") or not tokens):
                logger.warning(
                    f"{BATCH_CHUNK_FALLBACK}: chunk={chunk_i} reason={reason} "
                    f"tokens={len(tokens)} → 同模型 B=1 重试"
                )
                results[chunk_i] = _decode_one_batch(engine, [prompts[chunk_i]], max_new)[0]
            else:
                results[chunk_i] = (tokens, reason)
    t_decode = time.time() - t3

    texts: List[str] = []
    chunk_items: List[ASRChunkItem] = []
    finish_reasons: List[str] = []
    detected_langs: List[str] = []
    for i, result in enumerate(results):
        tokens, reason = result  # type: ignore[misc]
        text, lang = _parse_chunk_output(tokens, engine.tokenizer, language)
        texts.append(text)
        detected_langs.append(lang)
        finish_reasons.append(reason)
        wave, offset = chunks[i]
        chunk_items.append(
            ASRChunkItem(
                text=text,
                start=round(offset, 3),
                end=round(offset + float(wave.shape[0]) / sr, 3),
                index=i,
            )
        )

    elapsed = time.time() - t0
    rss_after = proc.memory_info().rss
    rtf = elapsed / duration if duration > 0 else 0.0
    metadata = {
        "language": next((lang for lang in detected_langs if lang), ""),
        "load_sec": round(t_load, 3), "split_sec": round(t_split, 3),
        "encode_sec": round(t_encode, 3), "decode_sec": round(t_decode, 3),
        "n_chunks": len(chunks), "batch_sizes": batch_sizes,
        "finish_reasons": finish_reasons, "decode_mode": "greedy",
    }
    logger.info(
        f"MLX ASR 完成: {audio_file} duration={duration:.2f}s elapsed={elapsed:.2f}s "
        f"RTF={rtf:.3f} chunks={len(chunks)} batches={batch_sizes}"
    )
    return ASRResult(
        text=_join_chunk_texts(texts),
        items=[],
        chunks=chunk_items,
        duration=duration,
        elapsed=elapsed,
        rtf=rtf,
        peak_rss_mb=rss_after / (1024 * 1024),
        rss_delta_mb=(rss_after - rss_before) / (1024 * 1024),
        backend="mlx",
        model_id=engine.model_id,
        model_revision=engine.model_revision,
        metadata=metadata,
    )
