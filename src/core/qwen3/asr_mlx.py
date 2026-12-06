"""MLX Q4 真批处理 Qwen3-ASR 后端 (Card A2).

两层结构:
1. 纯 NumPy / 框架无关批处理数学 (无 MLX 依赖, Linux 单测可用参考解码器直测):
   split_audio_low_energy_chunks / build_left_padded_prefill_inputs /
   build_decode_step_position_ids / build_decode_step_mask /
   detect_token_repetition / decode_batched_prompts (抽象批解码状态机)
2. 真实 MLX 后端适配 (严格惰性导入 — 顶层严禁 import mlx, Linux 无 MLX 环境
   可正常 import 本模块并跑全部单测): build_mlx_engine / run_asr_mlx /
   resolve_hf_snapshot_revision / resolve_cached_mlx_revision / get_mlx_memory_stats

关键不变式 (卡面锁定): 解码第 t 步 position 严格按槽位 L_i + t (严禁 L_max + t
或标量 cache.offset); 左填充 pad query 行仅 attend-to-self (防 FP16 整行 -inf
softmax NaN), 真实 query 行严禁 attend 左 pad key; audio_tower 串行编码;
掩码用加性 -1e9 (不用 -inf)。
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

    Returns: [(chunk_waveform (原数组视图), offset_sec (精确起始秒)), ...],
    顺序拼接与原音频逐样本连续 (offset 单调且相邻 offset == 前段时长)。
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

    - pad_lens[i] = L_max - L_i; position_ids (B, 3, L_max) int32: 槽位 i 左侧
      [0, pad_i) 填 0, [pad_i, L_max) 为 0..L_i-1 (3 个 mRoPE 空间维一致);
    - attention_mask (B, 1, L_max, L_max) float32 加性 (-1e9): 左 pad query 行仅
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


def _assert_logits_finite(
    logits: np.ndarray, active_slots: Sequence[int], step_idx: Optional[int]
) -> None:
    """校验活跃槽位 logits 有限性, NaN/Inf 抛带 QWEN3-MLX-NONFINITE-LOGITS 的 RuntimeError."""
    bad = [i for i in active_slots if not np.all(np.isfinite(logits[i]))]
    if bad:
        raise RuntimeError(
            f"{NONFINITE_LOGITS}: 活跃槽位 logits 非有限 slots={bad} step={step_idx}"
        )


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

    prefill_fn(position_ids, attention_mask) -> (B, V) 末位置 logits (已物化);
    step_fn(next_tokens, position_ids, mask) -> (B, V) 本步末位置 logits (已物化).
    eos_token_ids / pad_token_id / repetition_threshold / max_new_tokens_per_slot
    (int 或 per-slot list) 控制终止策略。

    Returns: [(tokens, finish_reason), ...], reason ∈ {"eos", "length", "repetition"}.

    行为契约: 每步校验活跃槽位 logits 有限性 (NaN/Inf → RuntimeError);
    EOS 槽位冻结 (固定喂 pad_token_id, 输出不再增长); 单槽 repetition 熔断;
    全槽结束后立刻提前终止 (不再做多余 forward)。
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
    logits = np.asarray(prefill_fn(position_ids, attention_mask))
    outputs: List[List[int]] = [[] for _ in range(B)]
    finish: List[Optional[str]] = [None] * B
    step_idx = 0

    while True:
        active = [i for i in range(B) if finish[i] is None]
        if not active:
            break
        for i in active:
            if len(outputs[i]) >= budgets[i]:
                finish[i] = "length"
        active = [i for i in active if finish[i] is None]
        if not active:
            break
        _assert_logits_finite(logits, active, step_idx=None)
        cand = {i: int(np.argmax(logits[i])) for i in active}
        for i in active:
            tok = cand[i]
            if tok in eos_set:
                finish[i] = "eos"
                continue
            outputs[i].append(tok)
            if detect_token_repetition(outputs[i], repetition_threshold):
                finish[i] = "repetition"
        if all(f is not None for f in finish):
            break
        feed = np.asarray(
            [pad_token_id if finish[i] is not None else cand[i] for i in range(B)],
            dtype=np.int64,
        )
        step_pos = build_decode_step_position_ids(lengths, step_idx)
        step_mask = build_decode_step_mask(pad_lens, total_kv_len=L_max + step_idx + 1)
        logits = np.asarray(step_fn(feed, step_pos, step_mask))
        step_idx += 1
    return [(outputs[i], finish[i] or "length") for i in range(B)]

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
        """释放模型引用并清 MLX 统一内存 cache (幂等, 供 transcriber.cleanup 调)."""
        import mlx.core as mx

        self.model = None
        self.tokenizer = None
        self.session = None
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        metal = getattr(mx, "metal", None)
        if metal is not None and hasattr(metal, "clear_cache"):
            metal.clear_cache()
        logger.info("MLX ASR 引擎已释放 (model/tokenizer 置空 + clear_cache)")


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


def resolve_cached_mlx_revision(model_id: str) -> Optional[str]:
    """探测 HF hub 缓存已下载 revision (无缓存 → None, 配方摘要写 None)."""
    base = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    snapshots = Path(base) / "hub" / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if not snapshots.is_dir():
        return None
    revs = sorted(p.name for p in snapshots.iterdir() if p.is_dir())
    return revs[-1] if revs else None


def _resolve_session_model_path(session: Any, model: Any, model_id: str) -> str:
    """提取 session/model 暴露的已解析模型路径 (属性名按上游 0.3.5 契约探测)."""
    for obj, attr in (
        (session, "resolved_model_path"),
        (session, "model_path"),
        (model, "model_path"),
        (model, "name_or_path"),
    ):
        value = getattr(obj, attr, None)
        if isinstance(value, str) and value:
            return value
    return model_id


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

    logger.info(
        f"加载 MLX Qwen3-ASR 引擎: model_id={model_id} quant={quant_bits} "
        f"batch={batch_size} chunk={chunk_sec}s"
    )
    session = mlx_qwen3_asr.Session(model=model_id, dtype=mx.float16)
    model = session.model
    tokenizer = session.tokenizer
    resolved = _resolve_session_model_path(session, model, model_id)
    revision = resolve_hf_snapshot_revision(resolved)
    if quant_bits in (4, 8) and not getattr(model, "quantized", False):
        mlx_nn.quantize(model, bits=quant_bits, group_size=64)
        logger.info(f"MLX 模型已量化: bits={quant_bits} group_size=64")
    eos = getattr(tokenizer, "eos_token_id", None)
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
        eos_token_ids=[eos] if eos is not None else [],
        pad_token_id=pad if pad is not None else (eos if eos is not None else 0),
    )
    logger.success(
        f"MLX 引擎加载完成: revision={revision} eos={engine.eos_token_ids} pad={engine.pad_token_id}"
    )
    return engine


def get_mlx_memory_stats() -> dict:
    """MLX Metal 统一内存遥测 (active/cache/peak MB) — 池调度遥测日志用."""
    import mlx.core as mx

    def _to_mb(value: Any) -> Optional[float]:
        return round(value / (1024 * 1024), 1) if value is not None else None

    stats: dict = {"active_mb": None, "cache_mb": None, "peak_mb": None}
    metal = getattr(mx, "metal", None)
    if metal is not None:
        stats["active_mb"] = _to_mb(getattr(metal, "get_active_memory", lambda: None)())
        stats["cache_mb"] = _to_mb(getattr(metal, "get_cache_memory", lambda: None)())
        stats["peak_mb"] = _to_mb(getattr(metal, "get_peak_memory", lambda: None)())
    return stats


def _max_new_tokens(chunk_sec: float) -> int:
    """单 chunk 解码预算: 8 token/s 覆盖最快语速, 截到 [64, 768] 防极端退化."""
    return max(64, min(768, int(chunk_sec * 8)))


def _build_prompt_token_ids(tokenizer: Any, audio_len: int, language: str, context: Optional[str]) -> List[int]:
    """上游 tokenizer.build_prompt_tokens 薄适配 (契约见卡面假设, A3 真机核对)."""
    return tokenizer.build_prompt_tokens(audio_len=audio_len, language=language, context=context)


def _parse_chunk_output(token_ids: List[int], tokenizer: Any, language: str) -> Tuple[str, str]:
    """上游 parse_asr_output + canonicalize_language 薄适配 → (chunk 文本, 规范化语言)."""
    from mlx_qwen3_asr import canonicalize_language, parse_asr_output

    return parse_asr_output(token_ids, tokenizer), canonicalize_language(language)


def _is_cjk_char(ch: str) -> bool:
    """CJK 统一表意文字 (含扩展 A/兼容区) — 拼接空格规则用."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
    )


def _needs_join_space(a: str, b: str) -> bool:
    """块间拼接: 两侧均词字符且任一侧非 CJK → 补空格; CJK 相接无空格."""
    if not a or not b:
        return False
    a_cjk, b_cjk = _is_cjk_char(a), _is_cjk_char(b)
    if a_cjk and b_cjk:
        return False
    if not (a_cjk or b_cjk):
        return a.isalnum() and b.isalnum()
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
    engine: MlxASREngine, wave: np.ndarray, language: str, context: Optional[str]
) -> np.ndarray:
    """单 chunk 串行编码 → (L_i, D) prompt embeddings (audio_tower 不 batch, 卡面锁定).

    prompt token 经 _embed_tokens + _inject_audio_features 拼装后单次物化.
    """
    import mlx.core as mx
    import mlx_qwen3_asr

    model = engine.model
    feats = mlx_qwen3_asr.compute_features(wave)
    audio_emb = model.audio_tower(feats)
    n_audio = int(audio_emb.shape[0])
    token_ids = _build_prompt_token_ids(engine.tokenizer, n_audio, language, context)
    embeds = model._embed_tokens(mx.array(np.asarray(token_ids, dtype=np.int32)))
    prompt = model._inject_audio_features(embeds, audio_emb)
    # np.asarray 隐式 mx.eval — 单次物化, chunk 级无 lazy graph 残留
    return np.asarray(prompt)


def _decode_one_batch(
    engine: MlxASREngine, chunk_prompts: List[np.ndarray], max_new_tokens: int
) -> List[Tuple[List[int], str]]:
    """对同批 prompt embeddings 做左填充批解码 (批内按 L_i 预排序).

    预分配 KV cache (max_seq_len = L_max + max_new); prefill/step 经 np.asarray
    单次物化 (等价把 next_tokens/有限性折进同一惰性图 eval, 防 lazy graph 爆炸);
    批结束释放大张量并清 MLX cache。
    """
    import mlx.core as mx

    model = engine.model
    lengths = [int(p.shape[0]) for p in chunk_prompts]
    B = len(lengths)
    L_max = max(lengths)
    dim = int(chunk_prompts[0].shape[1])
    # 左填充: pad 区零向量, 掩码保证真实行不读 pad
    pad_lens, position_ids, attention_mask = build_left_padded_prefill_inputs(lengths)
    batch_embeds = np.zeros((B, L_max, dim), dtype=np.float32)
    for i, prompt in enumerate(chunk_prompts):
        arr = np.asarray(prompt, dtype=np.float32)
        batch_embeds[i, pad_lens[i]:pad_lens[i] + arr.shape[0], :] = arr

    cache = model.create_cache(max_seq_len=L_max + max_new_tokens)

    def _forward(inputs_embeds, pos, mask):
        hidden = model.model(
            inputs_embeds=mx.array(inputs_embeds),
            position_ids=mx.array(pos),
            mask=mx.array(mask),
            cache=cache,
        )
        return model.lm_head(hidden[:, -1, :])

    def prefill_fn(pos, mask):
        return np.asarray(_forward(batch_embeds, pos, mask))

    def step_fn(next_tokens, pos, mask):
        emb = model._embed_tokens(mx.array(np.asarray(next_tokens, dtype=np.int32)))
        return np.asarray(_forward(emb[:, None, :], pos, mask))

    results = decode_batched_prompts(
        lengths,
        prefill_fn=prefill_fn,
        step_fn=step_fn,
        eos_token_ids=engine.eos_token_ids,
        max_new_tokens_per_slot=max_new_tokens,
        pad_token_id=engine.pad_token_id,
    )
    del batch_embeds
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return results


def run_asr_mlx(
    audio_file: str,
    engine: MlxASREngine,
    language: str = "Chinese",
    temperature: float = 0.4,
    context: Optional[str] = None,
) -> ASRResult:
    """MLX 批处理端到端 ASR: 加载 → 低能量切分 → 串行编码 → 左填充批解码 → 解析.

    temperature 仅为接口兼容保留 (固定贪心 argmax, 保证 B=1/B>1 等价可测);
    B>1 批内单槽 repetition/length/空输出/non-finite → 打 QWEN3-MLX-BATCH-CHUNK-
    FALLBACK 并仅对该 chunk B=1 重试; B=1 non-finite 直接上抛。
    """
    import mlx_qwen3_asr  # noqa: F401 — canonicalize_language 用于 metadata

    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    t0 = time.time()
    audio, sr = load_audio_mono_16k(audio_file)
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
    for i, result in enumerate(results):
        tokens, reason = result  # type: ignore[misc]
        text, lang = _parse_chunk_output(tokens, engine.tokenizer, language)
        texts.append(text)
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
        "language": mlx_qwen3_asr.canonicalize_language(language),
        "load_sec": round(t_load, 3),
        "split_sec": round(t_split, 3),
        "encode_sec": round(t_encode, 3),
        "decode_sec": round(t_decode, 3),
        "n_chunks": len(chunks),
        "batch_sizes": batch_sizes,
        "finish_reasons": finish_reasons,
        "decode_mode": "greedy",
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
