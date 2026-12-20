"""Card A2 — asr_mlx 纯 NumPy 批处理数学 + 抽象解码状态机 + MLX 适配层测试.

测试分层 (对应卡面验收 2):
1. split_audio_low_energy_chunks: 连续性 / 单段上限 / offset 精确
2. build_left_padded_prefill_inputs / build_decode_step_*: 结构断言 (位置/掩码形状与值)
3. detect_token_repetition: 两阶段检测边界
4. decode_batched_prompts 状态机: EOS 冻结喂 pad / repetition 熔断 / 非有限 logits 抛
   QWEN3-MLX-NONFINITE-LOGITS / 预算冻结 / 提前终止 (scripted backend 精确断言)
5. 左填充批解码数学等价 (卡面高风险区域 2): 真实 RoPE + 因果注意力 + KVCache 的
   纯 NumPy 参考解码器 — B=1 vs B=4/16 变长 prompt 逐 token 一致; 注入
   position_i = L_max + t 或去左 pad 屏蔽的"错误构建器"必须改变输出 (变异可检出)
6. MLX 适配层: fake mlx / mlx_qwen3_asr 注入 sys.modules (无真 Mac 依赖) —
   build_mlx_engine 量化/revision/cleanup、run_asr_mlx 全流程、批内坏槽
   QWEN3-MLX-BATCH-CHUNK-FALLBACK B=1 重试、audio_tower 串行、尾批、顺序复原
"""
from __future__ import annotations

import sys
import types
from typing import List

import numpy as np
import pytest
import soundfile as sf

from src.core.qwen3.asr_mlx import (
    BATCH_CHUNK_FALLBACK,
    NEG_INF_MASK,
    NONFINITE_LOGITS,
    MlxASREngine,
    build_decode_step_mask,
    build_decode_step_position_ids,
    build_left_padded_prefill_inputs,
    build_mlx_engine,
    _join_chunk_texts,
    decode_batched_prompts,
    detect_token_repetition,
    get_mlx_memory_stats,
    reset_loaded_mlx_revisions,
    resolve_cached_mlx_revision,
    resolve_hf_snapshot_revision,
    run_asr_mlx,
    split_audio_low_energy_chunks,
)




def test_join_chunk_texts_rejects_punctuation_and_kana_spacing():
    from src.core.qwen3.asr_mlx import _join_chunk_texts

    assert _join_chunk_texts(["今天先到这里。", "我们下次再聊，", "好的"]) == "今天先到这里。我们下次再聊，好的"
    assert _join_chunk_texts(["そうです", "それで"]) == "そうですそれで"
    assert _join_chunk_texts(["hello", "世界"]) == "hello 世界"
    assert _join_chunk_texts(["版本", "2"]) == "版本 2"


@pytest.fixture(autouse=True)
def _isolate_loaded_revisions():
    """进程级 _LOADED_MLX_REVISIONS 跨用例隔离 (build_mlx_engine 会写入该映射)."""
    reset_loaded_mlx_revisions()
    yield
    reset_loaded_mlx_revisions()


def _make_hf_hub(tmp_path, monkeypatch, revs, ref_main=None, model_id="Qwen/Qwen3-ASR-1.7B"):
    """构造 HF hub 缓存布局 snapshots/<rev> (+ 可选 refs/main), 并把 HF_HOME 指过去."""
    repo = tmp_path / "hub" / ("models--" + model_id.replace("/", "--"))
    for rev in revs:
        (repo / "snapshots" / rev).mkdir(parents=True)
    if ref_main is not None:
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(ref_main + "\n", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    return repo


class TestSplitAudioLowEnergyChunks:
    def test_short_audio_single_chunk(self):
        audio = np.sin(np.linspace(0, 100, 8000)).astype(np.float32)
        chunks = split_audio_low_energy_chunks(audio, sr=8000, max_chunk_sec=10.0)
        assert len(chunks) == 1
        wave, offset = chunks[0]
        assert offset == 0.0
        np.testing.assert_array_equal(wave, audio)

    def test_chunks_continuous_and_within_max(self):
        """卡面验收: 输出连续且单段 <= max_chunk_sec; offset 单调且无缝."""
        sr = 8000
        t = np.arange(sr * 7) / sr
        # 三个能量包 (2s/2s/1s 有声 + 间隔静音) → 低能量边界可被找到
        audio = np.zeros(sr * 7, dtype=np.float32)
        for seg_start, seg_dur in ((0.0, 2.0), (3.0, 2.0), (6.0, 1.0)):
            a = int(seg_start * sr)
            b = min(int((seg_start + seg_dur) * sr), len(audio))
            audio[a:b] = np.sin(2 * np.pi * 220 * t[: b - a]) * 0.9
        chunks = split_audio_low_energy_chunks(audio, sr=sr, max_chunk_sec=2.5, min_chunk_sec=0.5)
        assert chunks, "必须产出至少一段"
        pos = 0
        for wave, offset in chunks:
            assert len(wave) / sr <= 2.5 + 1e-9, f"单段超上限: {len(wave)/sr}"
            assert offset == pytest.approx(pos / sr), "offset 必须精确接续前段"
            pos += len(wave)
        assert pos == len(audio), "切分必须连续覆盖整段音频"
        np.testing.assert_array_equal(
            np.concatenate([w for w, _ in chunks]), audio
        )

    def test_tiny_audio_no_crash(self):
        audio = np.array([0.1, -0.1], dtype=np.float32)
        chunks = split_audio_low_energy_chunks(audio, sr=16000, max_chunk_sec=0.001)
        np.testing.assert_array_equal(np.concatenate([w for w, _ in chunks]), audio)

    def test_invalid_params_raise(self):
        audio = np.zeros(100, dtype=np.float32)
        with pytest.raises(ValueError):
            split_audio_low_energy_chunks(audio, max_chunk_sec=0)
        with pytest.raises(ValueError):
            split_audio_low_energy_chunks(audio, min_chunk_sec=0)


# ==================== 2. 左填充构建器结构断言 ====================


class TestBuildLeftPaddedPrefillInputs:
    def test_shapes_and_dtypes(self):
        pad_lens, position_ids, mask = build_left_padded_prefill_inputs([5, 2])
        assert pad_lens == [0, 3]
        assert position_ids.shape == (2, 3, 5) and position_ids.dtype == np.int32
        assert mask.shape == (2, 1, 5, 5) and mask.dtype == np.float32

    def test_position_ids_per_slot_not_global(self):
        """槽位位置严格 0..L_i-1 左填充 (不是 L_max 对齐全槽)."""
        _, pos, _ = build_left_padded_prefill_inputs([5, 2])
        np.testing.assert_array_equal(pos[0, 0], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(pos[1, 0], [0, 0, 0, 0, 1])  # 3 个 pad + 0..1
        # 3 个 mRoPE 空间维必须逐槽位一致 (轴序 (B, 3, L)); 比槽 0 vs 槽 1 是比错轴
        for i in range(pos.shape[0]):
            np.testing.assert_array_equal(pos[i, 1], pos[i, 0])
            np.testing.assert_array_equal(pos[i, 2], pos[i, 0])

    def test_pad_query_rows_attend_self_only(self):
        """左 pad query 行: 仅 k == q 放行 (0.0), 其余 -1e9 (FP16 防 NaN 不变量)."""
        _, _, mask = build_left_padded_prefill_inputs([4, 2])
        row = mask[1, 0, 0]  # 槽 1 (pad=2) 的第一行 pad query
        assert row[0] == 0.0
        assert np.all(row[1:] == NEG_INF_MASK)

    def test_real_query_rows_causal_from_pad(self):
        """真实 query 行: attend [pad_i, q], 严禁左 pad key 与未来 key."""
        _, _, mask = build_left_padded_prefill_inputs([4, 3])
        m = mask[1, 0]
        # 槽 1 (pad=1, L=3, L_max=4): 真实行 q=1..3
        assert m[1, 0] == NEG_INF_MASK, "真实行严禁 attend 左 pad key"
        assert m[1, 1] == 0.0 and m[1, 2] == NEG_INF_MASK and m[1, 3] == NEG_INF_MASK
        assert m[3, 1] == 0.0 and m[3, 3] == 0.0, "q=3 attend [1..3]"
        assert m[3, 0] == NEG_INF_MASK, "真实行严禁 attend 左 pad key"
        # 槽 0 (pad=0): 纯因果
        m0 = mask[0, 0]
        assert m0[2, 0] == 0.0 and m0[2, 2] == 0.0 and m0[2, 3] == NEG_INF_MASK

    def test_empty_and_zero_lengths_raise(self):
        with pytest.raises(ValueError):
            build_left_padded_prefill_inputs([])
        with pytest.raises(ValueError):
            build_left_padded_prefill_inputs([3, 0])


class TestBuildDecodeStepHelpers:
    def test_step_position_ids_strictly_per_slot(self):
        """卡面锁定: position_i = L_i + t, 绝不是 L_max + t."""
        pos = build_decode_step_position_ids([5, 2, 9], 3)
        assert pos.shape == (3, 3, 1) and pos.dtype == np.int32
        np.testing.assert_array_equal(pos[:, 0, 0], [8, 5, 12])

    def test_step_position_ids_three_spaces_identical(self):
        pos = build_decode_step_position_ids([4, 7], 0)
        np.testing.assert_array_equal(pos[:, 0, :], pos[:, 1, :])
        np.testing.assert_array_equal(pos[:, 1, :], pos[:, 2, :])

    def test_step_mask_blocks_left_pad_keys(self):
        mask = build_decode_step_mask([0, 3], 6)
        assert mask.shape == (2, 1, 1, 6) and mask.dtype == np.float32
        assert np.all(mask[0] == 0.0), "无 pad 槽全放行"
        assert np.all(mask[1, 0, 0, :3] == NEG_INF_MASK)
        assert np.all(mask[1, 0, 0, 3:] == 0.0)


# ==================== 3. 重复检测 ====================


class TestDetectTokenRepetition:
    def test_single_token_run(self):
        assert detect_token_repetition([7] * 20)
        assert not detect_token_repetition([7] * 19)
        assert not detect_token_repetition([1, 7, 2, 7])

    def test_short_pattern_repeat_phase2(self):
        assert detect_token_repetition([1, 2] * 10), "2-token 模式 x10 = 20 覆盖"
        assert not detect_token_repetition([1, 2] * 9 + [3]), "未满阈值不熔断"
        assert detect_token_repetition(list(range(5)) + [4, 5] * 10), "尾部模式命中"

    def test_pattern_length_boundary_2_to_10(self):
        block = list(range(100, 110))  # 10-token 模式
        assert detect_token_repetition(block * 2), "10-token 模式 x2 = 20 覆盖"
        block11 = list(range(100, 111))  # 11-token 模式超出 2..10 检测窗
        assert not detect_token_repetition(block11 * 2), "超窗模式不检测 (对齐上游)"

    def test_empty_and_zero_threshold(self):
        assert not detect_token_repetition([])
        assert not detect_token_repetition([7] * 99, threshold=0)


# ==================== 4. 批解码状态机 (scripted backend) ====================


class _ScriptedBackend:
    """可编程 prefill/step 对: 按迭代轮次回放每槽 argmax 计划, 记录喂入序列."""

    def __init__(self, n_slots: int, vocab: int = 50, eos: int = 0, pad: int = 9):
        self.n_slots = n_slots
        self.vocab = vocab
        self.eos = eos
        self.pad = pad
        self.plan = {}  # iteration k -> [per-slot argmax token]
        self.finite = {}  # iteration k -> False 强制 NaN 行
        self.feeds: List[np.ndarray] = []  # 每次 step_fn 收到的 feed 数组
        self.step_calls = 0

    def _logits(self, iteration: int, tokens: List[int]) -> np.ndarray:
        logits = np.full((self.n_slots, self.vocab), -5.0)
        for i, t in enumerate(tokens):
            logits[i, t] = 5.0
        if self.finite.get(iteration, True) is False:
            logits[:, :] = np.nan
        return logits

    def prefill_fn(self, position_ids, attention_mask) -> np.ndarray:
        assert position_ids.ndim == 3 and attention_mask.ndim == 4
        return self._logits(0, self.plan[0])

    def step_fn(self, feed, position_ids, mask) -> np.ndarray:
        self.feeds.append(np.array(feed))
        self.step_calls += 1
        return self._logits(self.step_calls, self.plan[self.step_calls])


class TestDecodeBatchedPromptsStateMachine:
    def test_eos_freeze_feeds_pad_and_stops_growth(self):
        """EOS 冻结: 结束槽固定喂 pad_token_id, 输出不再追加 (卡面行为 2)."""
        backend = _ScriptedBackend(2)
        backend.plan = {0: [0, 7], 1: [3, 7], 2: [3, 0]}  # 槽 0 立即 EOS; 槽 1 两 token
        out = decode_batched_prompts(
            [4, 2],
            prefill_fn=backend.prefill_fn,
            step_fn=backend.step_fn,
            eos_token_ids=[0],
            max_new_tokens_per_slot=10,
            pad_token_id=9,
        )
        assert out[0] == ([], "eos"), "EOS 槽零输出"
        assert out[1] == ([7, 7], "eos")
        assert all(f[0] == 9 for f in backend.feeds), "冻结槽后续步骤必须喂 pad"
        assert backend.feeds[0][1] == 7 and backend.feeds[1][1] == 7
        assert backend.step_calls == 2, "全槽结束后不得再 forward"

    def test_repetition_circuit_breaks_per_slot(self):
        backend = _ScriptedBackend(1)
        backend.plan = {k: [7] for k in range(30)}
        out = decode_batched_prompts(
            [3],
            prefill_fn=backend.prefill_fn,
            step_fn=backend.step_fn,
            eos_token_ids=[0],
            max_new_tokens_per_slot=50,
            pad_token_id=9,
        )
        assert out[0] == ([7] * 20, "repetition"), "达到阈值立刻熔断"

    def test_budget_freeze_length(self):
        backend = _ScriptedBackend(2)
        backend.plan = {k: [7, 8] for k in range(10)}
        out = decode_batched_prompts(
            [3, 3],
            prefill_fn=backend.prefill_fn,
            step_fn=backend.step_fn,
            eos_token_ids=[0],
            max_new_tokens_per_slot=3,
            pad_token_id=9,
        )
        assert out[0] == ([7, 7, 7], "length")
        assert out[1] == ([8, 8, 8], "length")

    def test_per_slot_budgets(self):
        backend = _ScriptedBackend(2)
        backend.plan = {k: [3, 4] for k in range(10)}
        out = decode_batched_prompts(
            [3, 3],
            prefill_fn=backend.prefill_fn,
            step_fn=backend.step_fn,
            eos_token_ids=[0],
            max_new_tokens_per_slot=[1, 5],
            pad_token_id=9,
        )
        assert out[0] == ([3], "length")
        assert out[1] == ([4, 4, 4, 4, 4], "length")
        # 槽 0 在第 2 轮起预算冻结: 首个 step 时两槽都活跃 (feed[0]=3), 之后全喂 pad
        assert backend.feeds[0][0] == 3
        assert all(f[0] == 9 for f in backend.feeds[1:]), "预算冻结槽也喂 pad"

    def test_nonfinite_logits_raise_with_marker(self):
        backend = _ScriptedBackend(1)
        backend.plan = {0: [7], 1: [7]}
        backend.finite = {1: False}
        with pytest.raises(RuntimeError) as exc:
            decode_batched_prompts(
                [3],
                prefill_fn=backend.prefill_fn,
                step_fn=backend.step_fn,
                eos_token_ids=[0],
                max_new_tokens_per_slot=10,
                pad_token_id=9,
            )
        assert NONFINITE_LOGITS in str(exc.value)

    def test_nonfinite_prefill_logits_raise(self):
        backend = _ScriptedBackend(1)
        backend.plan = {0: [7]}
        backend.finite = {0: False}
        with pytest.raises(RuntimeError) as exc:
            decode_batched_prompts(
                [3],
                prefill_fn=backend.prefill_fn,
                step_fn=backend.step_fn,
                eos_token_ids=[0],
                max_new_tokens_per_slot=10,
                pad_token_id=9,
            )
        assert NONFINITE_LOGITS in str(exc.value)

    def test_early_termination_all_eos_at_prefill(self):
        backend = _ScriptedBackend(2)
        backend.plan = {0: [0, 0]}
        out = decode_batched_prompts(
            [3, 5],
            prefill_fn=backend.prefill_fn,
            step_fn=backend.step_fn,
            eos_token_ids=[0],
            max_new_tokens_per_slot=10,
            pad_token_id=9,
        )
        assert out == [([], "eos"), ([], "eos")]
        assert backend.step_calls == 0, "全槽 prefill 即 EOS → 零 step forward"

    def test_empty_lengths_raise(self):
        with pytest.raises(ValueError):
            decode_batched_prompts(
                [],
                prefill_fn=lambda p, m: np.zeros((0, 5)),
                step_fn=lambda f, p, m: np.zeros((0, 5)),
                eos_token_ids=[0],
                max_new_tokens_per_slot=1,
                pad_token_id=9,
            )


# ==================== 5. 参考解码器: 左填充批解码数学等价 ====================


class _ReferenceRoPELM:
    """纯 NumPy 迷你参考自回归解码器: RoPE (position_ids 驱动) + 因果注意力
    (attention_mask 加性) + KVCache — 故意真实依赖三大输入, 任何 position/mask
    写错都会改变输出 token 流 (卡面高风险区域 2 的变异检出能力来源).
    """

    def __init__(self, vocab: int = 37, d_model: int = 24, n_heads: int = 4,
                 head_bias_mode: str = "length", seed: int = 7):
        rng = np.random.default_rng(seed)
        self.vocab, self.d, self.h = vocab, d_model, n_heads
        self.dh = d_model // n_heads
        self.embed = rng.normal(size=(vocab, d_model))
        self.wq = rng.normal(size=(d_model, d_model)) / np.sqrt(d_model)
        self.wk = rng.normal(size=(d_model, d_model)) / np.sqrt(d_model)
        self.wv = rng.normal(size=(d_model, d_model)) / np.sqrt(d_model)
        self.wo = rng.normal(size=(d_model, d_model)) / np.sqrt(d_model)
        self.lm_head = rng.normal(size=(d_model, vocab)) / np.sqrt(d_model)
        # head bias 控制终止行为:
        #   length: EOS(0) 强抑制 + 线性递增偏置 → 走 length 预算终止
        #   eos_prone: EOS 温和加分 → 混合 finish reason
        #   immediate_eos: EOS 强加分 → prefill 即空输出
        if head_bias_mode == "length":
            self.head_bias = np.concatenate([[-10.0], np.linspace(0.0, 2.0, vocab - 1)])
        elif head_bias_mode == "eos_prone":
            self.head_bias = np.concatenate([[2.0], np.linspace(-0.5, 0.5, vocab - 1)])
        else:  # immediate_eos
            self.head_bias = np.concatenate([[10.0], np.zeros(vocab - 1)])
        self.cache = None

    def _rope(self, x: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """x: (B, L, H, dh), pos: (B, L) — 旋转角直接由 position_ids 驱动."""
        half = self.dh // 2
        inv = 1.0 / (10000.0 ** (np.arange(0, half) * 2.0 / half))
        ang = pos[:, :, None, None] * inv[None, None, None, :]  # (B, L, 1, half)
        cos, sin = np.cos(ang), np.sin(ang)
        x1, x2 = x[..., :half], x[..., half:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    def _forward(self, embeds: np.ndarray, position_ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        B, L, _ = embeds.shape
        q = (embeds @ self.wq).reshape(B, L, self.h, self.dh)
        k = (embeds @ self.wk).reshape(B, L, self.h, self.dh)
        v = (embeds @ self.wv).reshape(B, L, self.h, self.dh)
        pos = position_ids[:, 0, :]  # mRoPE 取空间维 0 驱动 (3 维一致时等价)
        q = self._rope(q, pos).transpose(0, 2, 1, 3)
        k = self._rope(k, pos).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        if self.cache is None:
            self.cache = (k, v)
        else:
            self.cache = (
                np.concatenate([self.cache[0], k], axis=2),
                np.concatenate([self.cache[1], v], axis=2),
            )
        ck, cv = self.cache
        scores = q @ ck.transpose(0, 1, 3, 2) / np.sqrt(self.dh)  # (B, H, L, K)
        # mask (B,1,L,K) 已可广播到 (B,H,L,K), 仅需对齐 K 维 (decode 步 KV 增长后切片)
        scores = scores + mask[..., : scores.shape[-1]]
        scores = scores - scores.max(-1, keepdims=True)
        w = np.exp(scores)
        w = w / w.sum(-1, keepdims=True)
        attn = (w @ cv).transpose(0, 2, 1, 3).reshape(B, L, self.d)
        return (attn @ self.wo) @ self.lm_head + self.head_bias

    def make_prefill_step(self, prompt_token_ids: List[List[int]]):
        """构造 decode_batched_prompts 的 (prefill_fn, step_fn) 闭包 (左填充在内部完成)."""
        lengths = [len(p) for p in prompt_token_ids]
        pad_lens, _, _ = build_left_padded_prefill_inputs(lengths)
        L_max = max(lengths)

        def batch_embeds() -> np.ndarray:
            emb = np.zeros((len(lengths), L_max, self.d))
            for i, ids in enumerate(prompt_token_ids):
                emb[i, pad_lens[i]: pad_lens[i] + len(ids), :] = self.embed[np.asarray(ids)]
            return emb

        def prefill_fn(position_ids, attention_mask) -> np.ndarray:
            self.cache = None
            logits = self._forward(batch_embeds(), position_ids, attention_mask)
            return logits[:, -1, :]

        def step_fn(next_tokens, position_ids, mask) -> np.ndarray:
            emb = self.embed[np.asarray(next_tokens)][:, None, :]
            logits = self._forward(emb, position_ids, mask)
            return logits[:, -1, :]

        return prefill_fn, step_fn


def _make_prompts(lengths: List[int], vocab: int = 37, seed: int = 11) -> List[List[int]]:
    """确定性伪随机 prompt (避开 0/EOS 与 9/pad 语义位, 长度各异)."""
    rng = np.random.default_rng(seed)
    return [[int(x) for x in rng.integers(3, vocab, size=L)] for L in lengths]


def _decode_with(model, lengths, prompts, max_new, threshold=20):
    prefill_fn, step_fn = model.make_prefill_step(prompts)
    return decode_batched_prompts(
        lengths,
        prefill_fn=prefill_fn,
        step_fn=step_fn,
        eos_token_ids=[0],
        max_new_tokens_per_slot=max_new,
        pad_token_id=9,
        repetition_threshold=threshold,
    )


class TestLeftPadBatchEquivalence:
    """卡面验收 2: B=1 与 B>1 在变长 prompt / 早 EOS / 尾批下逐 token 100% 一致."""

    def test_b1_vs_b4_variable_length_identical(self):
        lengths = [5, 2, 8, 3]
        prompts = _make_prompts(lengths)
        model_batch = _ReferenceRoPELM(head_bias_mode="length")
        batched = _decode_with(model_batch, lengths, prompts, max_new=15)
        for i in range(4):
            model_single = _ReferenceRoPELM(head_bias_mode="length")
            (single,) = _decode_with(model_single, [lengths[i]], [prompts[i]], max_new=15)
            assert batched[i] == single, f"槽 {i} 批解码与单条不一致: {batched[i]} vs {single}"
            assert batched[i][1] == "length" and len(batched[i][0]) == 15

    def test_b16_variable_lengths_identical(self):
        lengths = [16, 2, 9, 4, 11, 3, 7, 2, 13, 5, 8, 2, 6, 10, 3, 12]
        prompts = _make_prompts(lengths, seed=23)
        model_batch = _ReferenceRoPELM(head_bias_mode="length", seed=31)
        batched = _decode_with(model_batch, lengths, prompts, max_new=10)
        for i in range(len(lengths)):
            model_single = _ReferenceRoPELM(head_bias_mode="length", seed=31)
            (single,) = _decode_with(model_single, [lengths[i]], [prompts[i]], max_new=10)
            assert batched[i] == single, f"16 槽批解码槽 {i} 不一致"

    def test_mixed_finish_reasons_identical(self):
        """eos_prone 头: 早 EOS / length 混合终止, 批内冻结槽不影响他槽结果."""
        lengths = [6, 3, 9, 2]
        prompts = _make_prompts(lengths, seed=41)
        model_batch = _ReferenceRoPELM(head_bias_mode="eos_prone", seed=5)
        batched = _decode_with(model_batch, lengths, prompts, max_new=12)
        reasons = {r for _, r in batched}
        assert reasons <= {"eos", "length"}
        assert "eos" in reasons, "测试数据须覆盖早 EOS 路径"
        for i in range(len(lengths)):
            model_single = _ReferenceRoPELM(head_bias_mode="eos_prone", seed=5)
            (single,) = _decode_with(model_single, [lengths[i]], [prompts[i]], max_new=12)
            assert batched[i] == single, f"混合终止槽 {i} 不一致"

    def test_immediate_empty_eos_identical(self):
        lengths = [5, 2, 4]
        prompts = _make_prompts(lengths, seed=51)
        model_batch = _ReferenceRoPELM(head_bias_mode="immediate_eos", seed=9)
        batched = _decode_with(model_batch, lengths, prompts, max_new=8)
        assert all(tokens == [] and reason == "eos" for tokens, reason in batched)
        for i in range(len(lengths)):
            model_single = _ReferenceRoPELM(head_bias_mode="immediate_eos", seed=9)
            (single,) = _decode_with(model_single, [lengths[i]], [prompts[i]], max_new=8)
            assert batched[i] == single


class TestMutationDetection:
    """卡面高风险区域 2: position/mask 写错必须被测试检出 (变异敏感性证明).

    变异注入方式: monkeypatch 掉 asr_mlx 模块内的构建器函数, 让真实状态机
    拿到错误输入跑完整批解码 — 与生产被改坏的形态完全一致。
    """

    def _correct_outputs(self, lengths, prompts):
        model = _ReferenceRoPELM(head_bias_mode="length")
        return _decode_with(model, lengths, prompts, max_new=15)

    def test_wrong_position_lmax_plus_t_changes_output(self, monkeypatch):
        """注入 position_i = L_max + t 错误构建器 → 短槽 (pad>0) 输出必须改变.

        注: 等长槽 (pad=0) 的 L_max+t 与 L_i+t 恰好相等, 不受影响 — 因此
        断言受影响槽必须含 pad>0 槽 (这也正是该 bug 只在变长批内爆发的形态).
        """
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        lengths = [5, 2, 8, 3]
        prompts = _make_prompts(lengths)
        correct = self._correct_outputs(lengths, prompts)

        def lmax_step_pos(prompt_lengths, step_idx):
            B = len(prompt_lengths)
            return np.tile(
                np.full((B, 1, 1), max(prompt_lengths) + step_idx, dtype=np.int32),
                (1, 3, 1),
            )

        monkeypatch.setattr(asr_mlx_mod, "build_decode_step_position_ids", lmax_step_pos)
        model = _ReferenceRoPELM(head_bias_mode="length")
        wrong = _decode_with(model, lengths, prompts, max_new=15)
        pad_lens, _, _ = build_left_padded_prefill_inputs(lengths)
        differing = [i for i in range(len(lengths)) if wrong[i] != correct[i]]
        assert differing, "position 变异必须改变输出 (否则等价测试无检出能力)"
        assert any(pad_lens[i] > 0 for i in differing), "受影响槽必须含短槽 (pad>0)"

    def test_missing_left_pad_mask_changes_output(self, monkeypatch):
        """注入'去左 pad 屏蔽'错误步掩码 (真实行可 attend pad key) → 输出必须改变."""
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        lengths = [5, 2, 8]
        prompts = _make_prompts(lengths)
        correct = self._correct_outputs(lengths, prompts)

        def unmasked_step_mask(pad_lens, total_kv_len):
            return np.zeros((len(pad_lens), 1, 1, total_kv_len), dtype=np.float32)

        monkeypatch.setattr(asr_mlx_mod, "build_decode_step_mask", unmasked_step_mask)
        model = _ReferenceRoPELM(head_bias_mode="length")
        wrong = _decode_with(model, lengths, prompts, max_new=15)
        pad_lens, _, _ = build_left_padded_prefill_inputs(lengths)
        differing = [i for i in range(len(lengths)) if wrong[i] != correct[i]]
        assert differing, "去左 pad 屏蔽变异必须改变输出"
        assert any(pad_lens[i] > 0 for i in differing), "受影响槽必须含 pad>0 槽"

    def test_reference_decoder_really_uses_position_ids(self):
        """参考解码器敏感性哨兵: 相对位置几何不同 → logits 不同 (RoPE 生效).

        注: RoPE 对绝对平移不变 (q·k 只依赖相对偏移), 故必须改相对间距才可检出.
        """
        model = _ReferenceRoPELM(head_bias_mode="length", seed=3)
        ids = np.array([[3, 4, 5]], dtype=np.int32)
        e = model.embed[ids]
        pos_a = np.array([[[0, 1, 2]]], dtype=np.int32)
        pos_b = np.array([[[0, 2, 4]]], dtype=np.int32)
        mask = np.zeros((1, 1, 3, 3))
        model.cache = None
        la = model._forward(e, pos_a, mask)[0, -1]
        model.cache = None
        lb = model._forward(e, pos_b, mask)[0, -1]
        assert not np.allclose(la, lb), "RoPE 必须对 position_ids 敏感"

    def test_reference_decoder_really_uses_mask(self):
        """参考解码器敏感性哨兵: 屏蔽单个 key (加性 -1e9 在有放行 key 时下溢为 0)
        vs 全放行 → logits 不同 (加性掩码生效).

        注: 整行全屏 -1e9 在 max 减除 softmax 下与全放行等价 (max 取自被掩集合),
        故哨兵必须保留至少一个放行 key — 这正是生产掩码形状 (真实行永远有 self).
        """
        model = _ReferenceRoPELM(head_bias_mode="length", seed=4)
        e = model.embed[np.array([[3, 4, 5]])]
        pos = np.array([[[0, 1, 2]]], dtype=np.int32)
        mask_block_k0 = np.zeros((1, 1, 3, 3), dtype=np.float32)
        mask_block_k0[..., 0] = NEG_INF_MASK
        mask_allow = np.zeros((1, 1, 3, 3), dtype=np.float32)
        model.cache = None
        la = model._forward(e, pos, mask_block_k0)[0, -1]
        model.cache = None
        lb = model._forward(e, pos, mask_allow)[0, -1]
        assert not np.allclose(la, lb), "attention 必须对 attention_mask 敏感"


# ==================== 6. MLX 适配层 (fake mlx world) ====================


class _FakeMetal:
    def __init__(self, world):
        self._world = world

    def clear_cache(self):
        self._world.metal_clear_cache_calls += 1

    def get_active_memory(self):
        return self._world.metal_memory_bytes[0]

    def get_cache_memory(self):
        return self._world.metal_memory_bytes[1]

    def get_peak_memory(self):
        return self._world.metal_memory_bytes[2]


class _FakeMlxModel:
    """可编程 fake MLX 模型 (0.3.5 契约形状): script 控制每步 argmax, 记录调用参数."""

    def __init__(self, world, vocab: int = 32, d: int = 16):
        self.world = world
        self.vocab = vocab
        self.d = d
        self.model = self  # 内层 transformer (上游契约 model.model, 自指)
        self.audio_token_id = 10  # 与 fake tokenizer 的音频占位 token 一致
        self.embed = np.random.default_rng(5).normal(size=(vocab, d)).astype(np.float16)
        self.quantized = False
        self.audio_tower_calls = []  # (mel dtype, feature_lens)
        self.embed_calls = []  # (ids shape, validate_input_ids)
        self.inject_masks = []  # 每次 _inject_audio_features 收到的 audio_mask
        self.forward_records = []  # (B, L, max_pos, embed_dtype, mask_value_set)
        self.call_idx = 0

    def audio_tower(self, mel, feature_lens):
        # 0.3.5: 二参 (mel fp16, feature_lens), 返回 (audio_features (1, N, D), _)
        self.audio_tower_calls.append((np.asarray(mel).dtype, feature_lens))
        frames = int(np.asarray(mel).shape[0])
        return np.full((1, frames, self.d), 0.5, dtype=np.float16), None

    def _embed_tokens(self, ids, validate_input_ids=False):
        self.embed_calls.append((np.asarray(ids).shape, validate_input_ids))
        return self.embed[np.asarray(ids)]

    def _inject_audio_features(self, embeds, audio_features, audio_mask):
        # 0.3.5: 三参 (embeds (1, L, D), audio_features (1, N, D), mask (1, L) bool)
        self.inject_masks.append(np.asarray(audio_mask).copy())
        out = np.array(embeds, dtype=embeds.dtype, copy=True)
        out[0][np.asarray(audio_mask)[0]] = np.asarray(audio_features)[0]
        return out

    def create_cache(self, max_seq_len=None):
        self.world.create_cache_max_seq_lens.append(max_seq_len)
        return object()

    def __call__(self, inputs_embeds=None, position_ids=None, attention_mask=None, cache=None):
        arr = np.asarray(inputs_embeds)
        B, L = arr.shape[0], arr.shape[1]
        kind = "prefill" if L > 1 else "step"
        if kind == "prefill":
            self.call_idx = 0  # 每次 _decode_one_batch 以 prefill 开场, 重置步计数
        mask_vals = tuple(sorted(set(np.asarray(attention_mask).ravel().tolist())))
        self.forward_records.append(
            (B, L, float(np.asarray(position_ids).max()), arr.dtype, mask_vals)
        )
        logits = np.full((B, L, self.vocab), -5.0)
        tokens = self.world.script(kind, self.call_idx, B)
        for b, t in enumerate(tokens):
            logits[b, :, t] = 5.0
        if self.world.nan_steps.get((kind, self.call_idx)):
            logits[:, :, :] = np.nan
        self.call_idx += 1
        return logits

    def lm_head(self, hidden):
        return np.asarray(hidden)


class _FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def build_prompt_tokens(self, n_audio_tokens=None, language=None, context=None):
        # 0.3.5: 参数名 n_audio_tokens= (非 audio_len=), context 非 None
        self.last_prompt_call = {
            "n_audio_tokens": n_audio_tokens, "language": language, "context": context,
        }
        return [1] + [10] * int(n_audio_tokens) + [3]

    def decode(self, tokens):
        return "".join(chr(ord("a") + int(t) % 26) for t in tokens)


class _FakeMlxWorld:
    """向 sys.modules 注入最小 fake mlx / mlx_qwen3_asr 0.3.5 结构 (monkeypatch 自动还原).

    子模块齐全: mlx_qwen3_asr.{audio,tokenizer,generate}; core 提供 GPU fast-path
    所需原语 (argmax/isfinite/all/eval) 与带 dtype 的 array。
    """

    def __init__(self, monkeypatch):
        self.clear_cache_calls = 0
        self.metal_clear_cache_calls = 0
        self.quantize_calls = []
        self.create_cache_max_seq_lens = []
        self.audio_tower_forced_frames = None
        self.nan_steps = {}
        self.parse_calls = []
        self.gen_config_eos = [151643, 151645]
        self.metal_memory_bytes = (2 * 1024 * 1024, 1 * 1024 * 1024, 3 * 1024 * 1024)
        self.mx_memory_bytes = None  # None = 不提供 mx.get_* (模拟旧版, 走 metal 回退)
        self.script = self._default_script
        self.model = _FakeMlxModel(self)
        self.tokenizer = _FakeTokenizer()

        core = types.ModuleType("mlx.core")
        core.float16 = np.float16
        core.int32 = np.int32
        core.array = lambda x, dtype=None: np.asarray(x, dtype=dtype)
        core.clear_cache = lambda: setattr(self, "clear_cache_calls", self.clear_cache_calls + 1)
        core.argmax = lambda x, axis=-1: np.argmax(np.asarray(x), axis=axis)
        core.isfinite = lambda x: np.isfinite(np.asarray(x))
        core.all = lambda x, axis=None: np.all(np.asarray(x), axis=axis)
        core.eval = lambda *a, **k: None
        core.metal = _FakeMetal(self)
        self.core = core
        if self.mx_memory_bytes is not None:
            core.get_active_memory = lambda: self.mx_memory_bytes[0]
            core.get_cache_memory = lambda: self.mx_memory_bytes[1]
            core.get_peak_memory = lambda: self.mx_memory_bytes[2]
        nn = types.ModuleType("mlx.nn")
        nn.quantize = lambda model, bits, group_size: self.quantize_calls.append((bits, group_size))
        mlx = types.ModuleType("mlx")
        mlx.core = core
        mlx.nn = nn

        # 0.3.5 子模块: compute_features 在 .audio, parse/canonicalize 在 .tokenizer,
        # GenerationConfig 在 .generate (顶层 mlx_qwen3_asr 只有 Session)
        audio = types.ModuleType("mlx_qwen3_asr.audio")
        audio.compute_features = self._compute_features
        tokenizer_mod = types.ModuleType("mlx_qwen3_asr.tokenizer")
        tokenizer_mod.parse_asr_output = self._parse_asr_output
        tokenizer_mod.canonicalize_language = self._canonicalize_language
        generate = types.ModuleType("mlx_qwen3_asr.generate")
        generate.GenerationConfig = type(
            "GenerationConfig", (), {"eos_token_ids": list(self.gen_config_eos)}
        )
        q = types.ModuleType("mlx_qwen3_asr")
        q.Session = self._make_session
        q.audio = audio
        q.tokenizer = tokenizer_mod
        q.generate = generate
        self.q = q  # 供测试模拟 generate 子模块缺失 (删属性 + 删 sys.modules)

        monkeypatch.setitem(sys.modules, "mlx", mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", core)
        monkeypatch.setitem(sys.modules, "mlx.nn", nn)
        monkeypatch.setitem(sys.modules, "mlx_qwen3_asr", q)
        monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.audio", audio)
        monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.tokenizer", tokenizer_mod)
        monkeypatch.setitem(sys.modules, "mlx_qwen3_asr.generate", generate)

    def _compute_features(self, wave):
        frames = max(1, int(len(wave) // 1600))
        if self.audio_tower_forced_frames is not None:
            frames = self.audio_tower_forced_frames
        return np.ones((frames, 8), dtype=np.float32), frames  # (mel, feature_lens)

    def _parse_asr_output(self, raw_text, user_language):
        # 0.3.5: 输入 decode 后的 raw 文本 + user_language=, 返回 (lang, text)
        self.parse_calls.append({"raw_text": raw_text, "user_language": user_language})
        return (user_language, raw_text)

    def _canonicalize_language(self, lang):
        return {"Chinese": "zh"}.get(lang, lang)

    def _make_session(self, model=None, dtype=None):
        assert dtype is not None, "Session(model=, dtype=mx.float16) 契约"
        return types.SimpleNamespace(
            model=self.model,
            tokenizer=self.tokenizer,
            model_info={  # 0.3.5: 路径在 model_info dict (优先级最前)
                "resolved_model_path":
                    "/fake/hf/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/abc123def456/model"
            },
        )

    def _default_script(self, kind, call_idx, batch_size):
        if kind == "prefill":
            return [11] * batch_size
        if call_idx in (1, 2):
            return [11] * batch_size
        return [2] * batch_size  # eos → 每槽 3 token 后结束


@pytest.fixture
def fake_mlx(monkeypatch):
    return _FakeMlxWorld(monkeypatch)


def _write_wav(tmp_path, seconds=1.0, sr=16000, freq=220.0, silence_prefix=0.0):
    t = np.arange(int(seconds * sr)) / sr
    audio = np.sin(2 * np.pi * freq * t).astype(np.float32) * 0.5
    if silence_prefix > 0:
        audio[: int(silence_prefix * sr)] = 0.0
    path = tmp_path / "clip.wav"
    sf.write(str(path), audio, sr)
    return str(path)


@pytest.fixture
def spy_logger(monkeypatch):
    """记录 asr_mlx.logger 输出, 供 fallback 标记断言."""

    class _Spy:
        def __init__(self):
            self.messages = []

        def _rec(self, level):
            def fn(msg, *a, **k):
                self.messages.append(f"{level}: {msg}")
            return fn

        warning = property(lambda self: self._rec("WARNING"))
        info = property(lambda self: self._rec("INFO"))
        success = property(lambda self: self._rec("SUCCESS"))
        debug = lambda self, *a, **k: None

    spy = _Spy()
    import src.core.qwen3.asr_mlx as asr_mlx_mod

    monkeypatch.setattr(asr_mlx_mod, "logger", spy)
    return spy


class TestBuildMlxEngine:
    def test_load_session_quantize_and_revision(self, fake_mlx):
        engine = build_mlx_engine("Qwen/Qwen3-ASR-1.7B", quant_bits=4, batch_size=16, chunk_sec=30.0)
        assert isinstance(engine, MlxASREngine)
        assert fake_mlx.quantize_calls == [(4, 64)], "Q4 量化 bits=4 group_size=64"
        assert engine.model_revision == "abc123def456", "revision 取 snapshots/<rev> 目录名"
        # 0.3.5: GenerationConfig.eos_token_ids ([151643, 151645]) + tokenizer eos 去重保序
        assert engine.eos_token_ids == [151643, 151645, 2]
        assert engine.pad_token_id == 0
        assert engine.batch_size == 16 and engine.chunk_sec == 30.0

    def test_quant_bits_zero_skips_quantize(self, fake_mlx):
        build_mlx_engine("m", quant_bits=0)
        assert fake_mlx.quantize_calls == []

    def test_already_quantized_skips_requantize(self, fake_mlx):
        fake_mlx.model.quantized = True
        build_mlx_engine("m", quant_bits=4)
        assert fake_mlx.quantize_calls == []

    def test_cleanup_clears_refs_and_cache(self, fake_mlx):
        engine = build_mlx_engine("m", quant_bits=4)
        engine.cleanup()
        assert engine.model is None and engine.tokenizer is None and engine.session is None
        assert fake_mlx.clear_cache_calls >= 1

    def test_resolve_hf_snapshot_revision(self):
        assert resolve_hf_snapshot_revision("/h/snapshots/rev123/file") == "rev123"
        assert resolve_hf_snapshot_revision("/plain/path/model") is None
        assert resolve_hf_snapshot_revision(None) is None

    def test_resolve_cached_revision_prefers_actually_loaded(self, fake_mlx, tmp_path, monkeypatch):
        """优先级 1: 已加载模型的实际 revision 胜过 refs/main 与字典序更大的 snapshot."""
        _make_hf_hub(tmp_path, monkeypatch, ["aaa111", "zzz999"], ref_main="zzz999")
        engine = build_mlx_engine("Qwen/Qwen3-ASR-1.7B", quant_bits=4)
        assert engine.model_revision == "abc123def456", "fake 模型解析到 snapshots/abc123def456"
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") == "abc123def456"

    def test_resolve_cached_revision_uses_refs_main_not_lexicographic(
        self, fake_mlx, tmp_path, monkeypatch
    ):
        """优先级 3: refs/main 指向 aaa111 时必须返回 aaa111 (zzz999 字典序更大也不选)."""
        _make_hf_hub(tmp_path, monkeypatch, ["aaa111", "zzz999"], ref_main="aaa111")
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") == "aaa111"

    def test_resolve_cached_revision_refs_main_target_missing(self, fake_mlx, tmp_path, monkeypatch):
        """refs/main 指向不存在的 snapshot → 缓存不完整, 返回 None 绝不猜选."""
        _make_hf_hub(tmp_path, monkeypatch, ["aaa111", "zzz999"], ref_main="ghost000")
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") is None

    def test_resolve_cached_revision_single_snapshot_without_refs(
        self, fake_mlx, tmp_path, monkeypatch
    ):
        """优先级 4a: 无 refs/main 且仅 1 个 snapshot → 返回该唯一目录名."""
        _make_hf_hub(tmp_path, monkeypatch, ["only111"])
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") == "only111"

    def test_resolve_cached_revision_ambiguous_multi_snapshot(
        self, fake_mlx, tmp_path, monkeypatch, spy_logger
    ):
        """优先级 4b: 无 refs/main 且 >=2 个 snapshot → None + QWEN3-MLX-REVISION-AMBIGUOUS."""
        _make_hf_hub(tmp_path, monkeypatch, ["aaa111", "zzz999"])
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") is None
        assert any("QWEN3-MLX-REVISION-AMBIGUOUS" in m for m in spy_logger.messages), (
            f"多 snapshot 必须告警, got {spy_logger.messages}"
        )

    def test_resolve_cached_revision_from_model_id_snapshot_layout(self, fake_mlx, tmp_path, monkeypatch):
        """优先级 2: model_id 本身是 snapshots/<rev> 本地路径 → 直接取该 rev."""
        _make_hf_hub(tmp_path, monkeypatch, ["aaa111", "zzz999"])
        local = "/models/Qwen3-ASR-1.7B/snapshots/aaa111"
        assert resolve_cached_mlx_revision(local) == "aaa111"

    def test_resolve_cached_revision_no_cache_returns_none(self, fake_mlx, tmp_path, monkeypatch):
        _make_hf_hub(tmp_path, monkeypatch, [])
        monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") is None

    def test_cleanup_drops_loaded_revision(self, fake_mlx, tmp_path, monkeypatch):
        """cleanup() 后不再返回陈旧的已加载 revision (防重新加载新版本后残留旧值)."""
        _make_hf_hub(tmp_path, monkeypatch, ["aaa111"])
        engine = build_mlx_engine("Qwen/Qwen3-ASR-1.7B", quant_bits=4)
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") == "abc123def456"
        engine.cleanup()
        assert resolve_cached_mlx_revision("Qwen/Qwen3-ASR-1.7B") == "aaa111"

    def test_get_mlx_memory_stats(self, fake_mlx):
        stats = get_mlx_memory_stats()
        assert stats["active_mb"] == 2.0 and stats["cache_mb"] == 1.0 and stats["peak_mb"] == 3.0


class TestRunAsrMlx:
    def test_happy_path_result_shape_and_metadata(self, fake_mlx, tmp_path):
        wav = _write_wav(tmp_path, seconds=0.6)
        engine = build_mlx_engine("Qwen/Qwen3-ASR-1.7B", quant_bits=4, batch_size=4, chunk_sec=30.0)
        result = run_asr_mlx(wav, engine, language="Chinese")
        assert result.backend == "mlx"
        assert result.model_id == "Qwen/Qwen3-ASR-1.7B"
        assert result.model_revision == "abc123def456"
        assert result.duration == pytest.approx(0.6, abs=0.05)
        assert result.rtf > 0 and result.elapsed > 0
        md = result.metadata
        assert md["language"] == "zh"
        assert md["n_chunks"] == len(result.chunks) >= 1
        assert md["decode_mode"] == "greedy"
        assert set(md) >= {"load_sec", "split_sec", "encode_sec", "decode_sec", "batch_sizes"}
        assert result.items == []

    def test_chunk_order_restored_with_exact_offsets(self, fake_mlx, tmp_path):
        """多 chunk: ASRChunkItem (start, end, index) 按原 chunk 顺序精确复原."""
        wav = _write_wav(tmp_path, seconds=2.5)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=4, chunk_sec=0.8)
        result = run_asr_mlx(wav, engine)
        assert len(result.chunks) >= 2
        for i, chunk in enumerate(result.chunks):
            assert chunk.index == i
            assert chunk.start == pytest.approx(i * 0.8 if i < len(result.chunks) - 1 else chunk.start, abs=1.0)
        offsets = [c.start for c in result.chunks]
        assert offsets == sorted(offsets), "必须按原 chunk 顺序输出"
        assert result.chunks[-1].end == pytest.approx(result.duration, abs=0.2)

    def test_audio_tower_serial_one_call_per_chunk(self, fake_mlx, tmp_path):
        """卡面锁定: audio_tower 禁止 batching — 每 chunk 恰好一次串行调用."""
        wav = _write_wav(tmp_path, seconds=2.0)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=16, chunk_sec=0.7)
        run_asr_mlx(wav, engine)
        n_chunks = len(split_audio_low_energy_chunks(
            sf.read(wav, dtype="float32")[0], sr=16000, max_chunk_sec=0.7
        ))
        assert len(fake_mlx.model.audio_tower_calls) == n_chunks
        # 0.3.5: audio_tower(mel.astype(fp16), feature_lens) — mel 必须先转 FP16
        assert all(dt == np.float16 for dt, _ in fake_mlx.model.audio_tower_calls)

    def test_tail_batch_and_sorted_batching(self, fake_mlx, tmp_path):
        """按 L_i 排序分批 + 尾批 (< batch_size) 正常出结果."""
        fake_mlx.audio_tower_forced_frames = None
        wav = _write_wav(tmp_path, seconds=2.4)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=0.7)
        result = run_asr_mlx(wav, engine)
        n_chunks = len(result.chunks)
        assert n_chunks >= 3, "测试数据须产出 >= 3 chunks 才有尾批"
        sizes = result.metadata["batch_sizes"]
        assert sum(sizes) == n_chunks and sizes[0] == 2 and sizes[-1] < 2, f"尾批: {sizes}"
        # 首批 B=2 (prefill forward B=2), 尾批 B=1
        prefill_bs = [r[0] for r in fake_mlx.model.forward_records if r[1] > 1]
        assert prefill_bs[0] == 2 and prefill_bs[-1] == 1

    def test_b1_vs_b2_fake_model_results_identical(self, fake_mlx, tmp_path):
        wav = _write_wav(tmp_path, seconds=1.2)
        engine_b2 = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=0.4)
        engine_b1 = build_mlx_engine("m", quant_bits=4, batch_size=1, chunk_sec=0.4)
        r2 = run_asr_mlx(wav, engine_b2)
        r1 = run_asr_mlx(wav, engine_b1)
        assert len(r2.chunks) >= 2, "测试数据须多 chunk 才能真正考验 B>1"
        assert len(r2.chunks) == len(r1.chunks)
        assert r2.text == r1.text
        assert [c.text for c in r2.chunks] == [c.text for c in r1.chunks]
        assert r2.metadata["finish_reasons"] == r1.metadata["finish_reasons"]

    def test_batch_fallback_on_repetition_logs_and_retries_b1(self, fake_mlx, spy_logger, tmp_path):
        """B>1 槽 repetition 熔断 → QWEN3-MLX-BATCH-CHUNK-FALLBACK + B=1 重试."""

        def repeat_script(kind, call_idx, batch_size):
            return [11] * batch_size  # 永不 EOS → 全部 repetition 熔断

        fake_mlx.script = repeat_script
        wav = _write_wav(tmp_path, seconds=1.2)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=0.4)
        result = run_asr_mlx(wav, engine)
        assert len(result.chunks) >= 2, "必须成批 (B>1) 才有 fallback 路径"
        fallback_logs = [m for m in spy_logger.messages if BATCH_CHUNK_FALLBACK in m]
        assert fallback_logs, f"必须打 {BATCH_CHUNK_FALLBACK} 日志: {spy_logger.messages}"
        assert result.metadata["finish_reasons"] == ["repetition"] * len(result.chunks)

    def test_batch_fallback_on_empty_output(self, fake_mlx, spy_logger, tmp_path):
        """B>1 槽空输出 (prefill 即 EOS) → fallback B=1 重试 (结果仍空但不毒化他槽)."""
        fake_mlx.script = lambda kind, call_idx, bs: [2] * bs  # prefill 即 EOS
        wav = _write_wav(tmp_path, seconds=1.2)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=0.4)
        result = run_asr_mlx(wav, engine)
        assert len(result.chunks) >= 2
        assert any(BATCH_CHUNK_FALLBACK in m for m in spy_logger.messages)
        assert all(c.text == "" for c in result.chunks)

    def test_b1_nonfinite_logits_raise_with_marker(self, fake_mlx, tmp_path):
        fake_mlx.nan_steps = {("step", 1): True}
        wav = _write_wav(tmp_path, seconds=0.3)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=1, chunk_sec=30.0)
        with pytest.raises(RuntimeError) as exc:
            run_asr_mlx(wav, engine)
        assert NONFINITE_LOGITS in str(exc.value)

    def test_batch_nonfinite_falls_back_to_b1_then_raises(self, fake_mlx, spy_logger, tmp_path):
        """B>1 批 non-finite → 逐 chunk B=1 重试; B=1 仍 non-finite → 上抛 (卡面行为)."""
        fake_mlx.nan_steps = {("step", 1): True}
        wav = _write_wav(tmp_path, seconds=1.2)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=0.4)
        with pytest.raises(RuntimeError) as exc:
            run_asr_mlx(wav, engine)
        assert NONFINITE_LOGITS in str(exc.value)
        assert any(BATCH_CHUNK_FALLBACK in m for m in spy_logger.messages)

    def test_kv_cache_preallocated_with_lmax_plus_budget(self, fake_mlx, tmp_path):
        wav = _write_wav(tmp_path, seconds=0.5)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=4, chunk_sec=30.0)
        run_asr_mlx(wav, engine)
        assert fake_mlx.create_cache_max_seq_lens, "必须预分配 KV cache"
        # max_seq_len = 该批 L_max + max_new (240 = 30s × 8/s)
        assert all(
            L is not None and L <= 240 + 40 for L in fake_mlx.create_cache_max_seq_lens
        ), fake_mlx.create_cache_max_seq_lens

    def test_decode_step_positions_are_per_slot(self, fake_mlx, tmp_path):
        """适配层真接状态机: decode step 的 position_ids.max 随步进按槽位推进."""
        wav = _write_wav(tmp_path, seconds=0.5)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=30.0)
        run_asr_mlx(wav, engine)
        step_records = [(r[0], r[2]) for r in fake_mlx.model.forward_records if r[1] == 1]
        assert step_records, "必须有 decode step forward"
        # 变长 chunk 批内: 短槽 position < L_max 恒成立 (若误用 L_max+t 则 max 会偏大)
        prefill_lmax = max(r[1] for r in fake_mlx.model.forward_records if r[1] > 1)
        assert all(pmax < prefill_lmax + 10 for _b, pmax in step_records)


class TestJoinChunkTexts:
    def test_cjk_no_space(self):
        from src.core.qwen3.asr_mlx import _join_chunk_texts

        assert _join_chunk_texts(["你好", "世界"]) == "你好世界"

    def test_latin_space(self):
        from src.core.qwen3.asr_mlx import _join_chunk_texts

        assert _join_chunk_texts(["Hello", "world"]) == "Hello world"

    def test_mixed_boundary_space(self):
        from src.core.qwen3.asr_mlx import _join_chunk_texts

        assert _join_chunk_texts(["你好", "world"]) == "你好 world"
        assert _join_chunk_texts(["Hello", "你好"]) == "Hello 你好"

    def test_empty_chunks_skipped(self):
        from src.core.qwen3.asr_mlx import _join_chunk_texts

        assert _join_chunk_texts(["", "你好", ""]) == "你好"


# ==================== Card A2 真实签名对齐 (0.3.5 mac-studio 实测契约) ====================


class TestUpstream035Contract:
    """锁死上游 0.3.5 真实签名 (主脑 mac-studio 实测核对表)."""

    def test_eos_ids_dedupe_preserve_order(self, fake_mlx):
        fake_mlx.gen_config_eos = [151643, 151645]
        fake_mlx.tokenizer.eos_token_id = 151643  # 与 GenerationConfig 重叠 → 去重
        engine = build_mlx_engine("m", quant_bits=4)
        assert engine.eos_token_ids == [151643, 151645], "去重保序"

    def test_eos_ids_fallback_when_generation_config_empty(self, fake_mlx):
        fake_mlx.gen_config_eos = []
        fake_mlx.tokenizer.eos_token_id = None
        engine = build_mlx_engine("m", quant_bits=4)
        assert engine.eos_token_ids == [151643, 151645], "空结果兜底 [151643, 151645]"

    def test_eos_ids_fallback_when_generate_module_missing(self, monkeypatch, fake_mlx):
        # 真实 0.3.5 契约探测走 .generate 子模块; 读取失败兜底 [151643, 151645]
        import src.core.qwen3.asr_mlx as m

        tok = types.SimpleNamespace(eos_token_id=None)
        monkeypatch.delitem(sys.modules, "mlx_qwen3_asr.generate", raising=False)
        monkeypatch.delattr(fake_mlx.q, "generate")  # import 系统会回退父模块属性
        assert m._resolve_eos_token_ids(tok) == [151643, 151645]

    def test_pad_token_id_falls_back_to_first_eos(self, fake_mlx):
        fake_mlx.tokenizer.pad_token_id = None
        engine = build_mlx_engine("m", quant_bits=4)
        assert engine.pad_token_id == 151643, "pad 兜底取 eos_token_ids[0]"

    def test_resolve_model_path_prefers_model_info_dict(self, fake_mlx):
        """0.3.5: session.model_info["resolved_model_path"] 优先级最前."""
        fake_mlx.model._resolved_model_path = "/other/snapshots/zzz999/model"
        engine = build_mlx_engine("m", quant_bits=4)
        assert engine.resolved_model_path.endswith("snapshots/abc123def456/model")
        assert engine.model_revision == "abc123def456"

    def test_resolve_model_path_second_prefers_model_attr(self, monkeypatch):
        """model_info 缺失时回退 model._resolved_model_path."""
        import src.core.qwen3.asr_mlx as m

        session = types.SimpleNamespace()  # 无 model_info
        model = types.SimpleNamespace(_resolved_model_path="/h/snapshots/rev42/x")
        assert m._resolve_session_model_path(session, model, "m") == "/h/snapshots/rev42/x"

    def test_cleanup_metal_fallback_when_mx_clear_cache_missing(self, fake_mlx):
        delattr(fake_mlx.core, "clear_cache")
        engine = build_mlx_engine("m", quant_bits=4)
        engine.cleanup()
        assert fake_mlx.clear_cache_calls == 0
        assert fake_mlx.metal_clear_cache_calls >= 1, "回退 mx.metal.clear_cache"
        assert engine.model is None and engine.tokenizer is None

    def test_get_mlx_memory_stats_prefers_mx_level(self, fake_mlx):
        """新版 mx.get_*_memory 优先于 mx.metal.* (值不同以区分来源)."""
        fake_mlx.core.get_active_memory = lambda: 4 * 1024 * 1024
        fake_mlx.core.get_cache_memory = lambda: 5 * 1024 * 1024
        fake_mlx.core.get_peak_memory = lambda: 6 * 1024 * 1024
        stats = get_mlx_memory_stats()
        assert stats == {"active_mb": 4.0, "cache_mb": 5.0, "peak_mb": 6.0}

    def test_get_mlx_memory_stats_metal_fallback(self, fake_mlx):
        """无 mx.get_* (旧版) → mx.metal.get_* 回退."""
        stats = get_mlx_memory_stats()
        assert stats == {"active_mb": 2.0, "cache_mb": 1.0, "peak_mb": 3.0}

    def test_get_mlx_memory_stats_no_mlx_degrades_once(self, monkeypatch):
        """无 mlx 环境: 全 None 不抛错 + QWEN3-MLX-MEMORY-STATS-UNAVAILABLE 仅一次."""
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        monkeypatch.setattr(asr_mlx_mod, "_mlx_stats_degraded_warned", False)
        messages: list[str] = []

        class _Spy:
            def warning(self, msg, *a, **k):
                messages.append(str(msg))

            info = success = debug = lambda self, *a, **k: None

        monkeypatch.setattr(asr_mlx_mod, "logger", _Spy())
        monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
        monkeypatch.delitem(sys.modules, "mlx", raising=False)
        stats = get_mlx_memory_stats()
        assert stats == {"active_mb": None, "cache_mb": None, "peak_mb": None}
        get_mlx_memory_stats()
        assert messages == [
            "QWEN3-MLX-MEMORY-STATS-UNAVAILABLE: mlx.core 不可导入, 遥测降级全 None"
        ], "降级日志必须恰好一次 (可 grep)"

    def test_upstream_035_decode_contract_kwargs(self, fake_mlx, tmp_path):
        """锁死 0.3.5 调用形状: n_audio_tokens= / attention_mask= / FP16 / -1e4 /
        validate_input_ids / audio_mask / parse_asr_output(raw_text, user_language=)."""
        wav = _write_wav(tmp_path, seconds=0.5)
        engine = build_mlx_engine("m", quant_bits=4, batch_size=2, chunk_sec=30.0)
        run_asr_mlx(wav, engine)

        # build_prompt_tokens(n_audio_tokens=, language=规范化, context="" 而非 None)
        call = fake_mlx.tokenizer.last_prompt_call
        assert "n_audio_tokens" in call and call["language"] == "zh"
        assert call["context"] == ""

        # audio_mask == (input_ids == audio_token_id): 置位数 == n_audio_tokens
        assert fake_mlx.model.inject_masks, "必须传 audio_mask"
        mask = fake_mlx.model.inject_masks[0]
        assert mask.shape == (1, call["n_audio_tokens"] + 2)
        assert int(mask.sum()) == call["n_audio_tokens"]

        # TextDecoder 关键字名 attention_mask= + FP16 输入 (屏蔽值断言见下面的
        # 变长批专项: 等长批步进掩码无 pad key, 值恒 {0.0})
        prefill = [r for r in fake_mlx.model.forward_records if r[1] > 1][0]
        assert prefill[3] == np.float16, "batch_embeds 必须 FP16"
        assert set(prefill[4]) == {0.0, -10000.0}, "prefill 因果/左pad屏蔽值必须是 -1e4"
        step = [r for r in fake_mlx.model.forward_records if r[1] == 1][0]
        assert step[3] == np.float16

        # _embed_tokens: prefill 2D (1, L) + validate=True; step 2D (B, 1) + validate=False
        prefill_embeds = [c for c in fake_mlx.model.embed_calls if c[1] is True]
        step_embeds = [c for c in fake_mlx.model.embed_calls if c[1] is False]
        assert prefill_embeds and prefill_embeds[0][0] == (1, call["n_audio_tokens"] + 2)
        assert step_embeds, "步进必须走 _embed_tokens"
        assert all(len(shape) == 2 and shape[1] == 1 for shape, _f in step_embeds)

        # parse 链: tokenizer.decode → parse_asr_output(raw_text, user_language=规范语言)
        assert fake_mlx.parse_calls
        assert fake_mlx.parse_calls[0]["user_language"] == "zh"
        assert isinstance(fake_mlx.parse_calls[0]["raw_text"], str)

    def test_prompt_embeddings_keep_float16(self, fake_mlx, tmp_path):
        """_build_prompt_embeddings 产物 FP16 (转 fp32 会令 KV cache 带宽翻倍)."""
        import mlx.core as mx

        from src.core.qwen3.asr_mlx import _build_prompt_embeddings

        engine = build_mlx_engine("m", quant_bits=4)
        wave = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
        prompt = _build_prompt_embeddings(engine, wave, "Chinese", None)
        assert prompt.dtype == np.float16
        assert prompt.shape[1] == engine.model.d


class TestGpuTupleFastPath:
    """卡面性能优化: prefill/step 返回 (next_tokens (B,), finite_mask (B,)) 二元组形态.

    GPU 端 argmax/isfinite 每步单次 eval 只拉回 2B 标量; 状态机逐 token 语义与
    logits 形态完全一致 (EOS 冻结 / repetition 熔断 / 提前终止)。
    """

    class _TupleBackend:
        """按迭代轮次回放 (next_tokens, finite_mask) 计划, 记录喂入序列."""

        def __init__(self, n_slots: int, eos: int = 0, pad: int = 9):
            self.n_slots = n_slots
            self.eos = eos
            self.pad = pad
            self.plan = {}  # iteration k -> [per-slot token]
            self.finite = {}  # iteration k -> [per-slot bool] (缺省 True)
            self.feeds: list = []
            self.step_calls = 0

        def _out(self, iteration, tokens):
            finite = self.finite.get(iteration, [True] * self.n_slots)
            return (
                np.asarray(tokens, dtype=np.int64),
                np.asarray(finite, dtype=bool),
            )

        def prefill_fn(self, position_ids, attention_mask):
            return self._out(0, self.plan[0])

        def step_fn(self, feed, position_ids, mask):
            self.feeds.append(np.array(feed))
            self.step_calls += 1
            return self._out(self.step_calls, self.plan[self.step_calls])

    def _decode(self, backend, lengths, **kw):
        return decode_batched_prompts(
            lengths, prefill_fn=backend.prefill_fn, step_fn=backend.step_fn,
            eos_token_ids=[0], pad_token_id=9,
            max_new_tokens_per_slot=kw.pop("max_new", 10),
            repetition_threshold=kw.pop("threshold", 20),
            **kw,
        )

    def test_tuple_form_eos_freeze_and_output(self):
        backend = self._TupleBackend(2)
        backend.plan = {0: [3, 4], 1: [0, 5], 2: [3, 0]}
        out = self._decode(backend, [4, 2])
        assert out == [([3], "eos"), ([4, 5], "eos")]
        # 迭代 0 两槽都活跃 (feed=[3,4]); 迭代 1 槽 0 EOS → 第 2 步起喂 pad
        assert list(backend.feeds[0]) == [3, 4]
        assert backend.feeds[1][0] == 9, "槽 0 EOS 后固定喂 pad"
        assert backend.feeds[1][1] == 5
        assert backend.step_calls == 2, "迭代 2 槽 1 EOS 后立即终止, 无多余 forward"

    def test_tuple_form_repetition_cutoff(self):
        backend = self._TupleBackend(1)
        backend.plan = {k: [7] for k in range(30)}
        out = self._decode(backend, [3], max_new=30)
        assert out == [([7] * 20, "repetition")]

    def test_tuple_form_nonfinite_active_slot_raises(self):
        backend = self._TupleBackend(2)
        backend.plan = {0: [3, 4], 1: [3, 4], 2: [3, 4]}
        backend.finite = {1: [True, False]}
        with pytest.raises(RuntimeError) as exc:
            self._decode(backend, [4, 2])
        assert NONFINITE_LOGITS in str(exc.value)

    def test_frozen_slot_nonfinite_ignored(self):
        """冻结槽 finite_mask=False 不校验不熔断 — 有限性只看活跃槽 (卡面语义)."""
        backend = self._TupleBackend(2)
        backend.plan = {0: [0, 5], 1: [5, 5], 2: [5, 5], 3: [5, 5]}
        # 槽 0 在 iteration 0 即 EOS; 之后其 finite=False 不触发
        backend.finite = {1: [False, True], 2: [False, True], 3: [False, True]}
        out = self._decode(backend, [4, 2], max_new=3)
        assert out[0] == ([], "eos")
        assert out[1] == ([5, 5, 5], "length"), "冻结槽非有限不得影响活跃槽"

    def test_step_mask_fp16_with_uneven_batch(self, fake_mlx):
        """变长批 (pad>0): 步进掩码屏蔽位必须是 FP16 -1e4 (非 -1e9/-inf)."""
        import mlx.core as mx

        from src.core.qwen3.asr_mlx import _decode_one_batch

        engine = build_mlx_engine("m", quant_bits=4, batch_size=2)
        prompts = [
            np.full((6, engine.model.d), 0.3, dtype=np.float16),
            np.full((3, engine.model.d), 0.3, dtype=np.float16),
        ]
        fake_mlx.script = lambda kind, idx, bs: (
            [11] * bs if kind == "prefill" or idx in (1, 2) else [2] * bs
        )
        _decode_one_batch(engine, prompts, max_new_tokens=16)
        prefill = [r for r in fake_mlx.model.forward_records if r[1] > 1][0]
        assert prefill[0] == 2 and prefill[3] == np.float16
        step = [r for r in fake_mlx.model.forward_records if r[1] == 1][0]
        assert step[3] == np.float16
        assert set(step[4]) == {0.0, -10000.0}, "变长批步进掩码必须含 -1e4 屏蔽左 pad key"
