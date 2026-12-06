"""qwen3 缓存 run 配方维 (Card A1 目标3) — `+run:<recipe-id>` 隔离与默认路径兼容.

- build_qwen3_run_recipe: 纯函数, 默认旧路径 (gguf + runtime 默认 backend + step 1s)
  返回 None 保裸 qwen3 老键 100% 兼容; 非默认 (显式 ort_cpu / asr=mlx / 非默认 step)
  返回确定性 `<asr_backend>-<sha256[:12]>`; diarize=False 时 diarize 参数不进摘要
- compute_cache_engine: run_recipe 非空插入 `+run:` (固定顺序 run → wa → nospk);
  None/空串输出与既有完全一致; 非 qwen3 引擎免折维
- cache_params / cache_params_for 自动透传当前有效配置对应的 recipe
  (FUNASR_QWEN3_DIARIZE_BACKEND 显式覆盖 → 非默认配方)
- +run: 行 strict 隔离 (真实 DatabaseManager): 查询侧 allow_cross_engine=False,
  跨引擎回退排除带 + 的行; nospk 投影回退只剥 +nospk, 不跨配方
"""
from __future__ import annotations

import re
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from src.core.database import (
    build_qwen3_run_recipe,
    cache_allowed_for,
    cache_lookup_params,
    cache_params,
    cache_params_for,
    compute_cache_engine,
)
from src.models.schemas import TranscribeOptions, TranscriptionResult, TranscriptionTask


def _delenv_diarize_backend(monkeypatch):
    monkeypatch.delenv("FUNASR_QWEN3_DIARIZE_BACKEND", raising=False)


# ==================== build_qwen3_run_recipe 纯函数 ====================


class TestBuildQwen3RunRecipe:
    def test_default_gguf_path_returns_none(self):
        """默认旧路径: gguf + runtime 默认 backend (None) + step 1.0 → None (裸 qwen3 老键)."""
        assert build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=1.0
        ) is None

    def test_default_with_diarize_false_returns_none(self):
        assert build_qwen3_run_recipe(
            asr_backend="gguf", diarize=False, diarize_backend=None, step_sec=1.0
        ) is None

    def test_mlx_backend_returns_deterministic_id(self):
        id1 = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
            mlx_revision="rev1",
        )
        id2 = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
            mlx_revision="rev1",
        )
        assert id1 is not None and id1 == id2, "同输入必须产出相同 recipe id (确定性)"
        assert re.fullmatch(r"mlx-[0-9a-f]{12}", id1), f"形态应为 <backend>-<sha256[:12]>: {id1}"

    def test_explicit_diarize_backend_returns_recipe(self):
        recipe = build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend="ort_cpu", step_sec=1.0
        )
        assert recipe is not None
        assert re.fullmatch(r"gguf-[0-9a-f]{12}", recipe)

    def test_non_default_step_sec_returns_recipe(self):
        """gguf 但 step 非 1s → 非默认配方 (Card A2 调步长前置隔离)."""
        assert build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=2.0
        ) is not None

    def test_diarize_false_excludes_diarize_params_from_digest(self):
        """diarize=False: backend/step 不影响输出, 不纳入摘要 (卡面锁定决策)."""
        a = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=False, diarize_backend="ort_cpu", step_sec=2.0,
            mlx_revision="rev1",
        )
        b = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=False, diarize_backend=None, step_sec=1.0,
            mlx_revision="rev1",
        )
        assert a is not None and a == b

    def test_diarize_true_different_inputs_differ(self):
        ids = {
            build_qwen3_run_recipe(asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0, mlx_revision="rev1"),
            build_qwen3_run_recipe(asr_backend="mlx", diarize=True, diarize_backend="ort_cpu", step_sec=1.0, mlx_revision="rev1"),
            build_qwen3_run_recipe(asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=2.0, mlx_revision="rev1"),
            build_qwen3_run_recipe(asr_backend="mlx", diarize=False, diarize_backend=None, step_sec=1.0, mlx_revision="rev1"),
        }
        assert len(ids) == 4, f"不同有效配置必须产出不同 recipe id, got {ids}"


# ==================== compute_cache_engine 折维 ====================


class TestComputeCacheEngineRunRecipe:
    def test_run_recipe_none_output_identical_to_legacy(self):
        """run_recipe=None/空串 → 与既有 4 形态输出完全一致 (100% 向后兼容)."""
        assert compute_cache_engine(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True,
        ) == "qwen3"
        assert compute_cache_engine(
            "qwen3", word_align_enabled=True, language="eng",
            word_align_language="chi", diarize=True,
        ) == "qwen3+wa:eng"
        assert compute_cache_engine(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=False,
        ) == "qwen3+nospk"
        assert compute_cache_engine(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True, run_recipe=None,
        ) == "qwen3"
        assert compute_cache_engine(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True, run_recipe="",
        ) == "qwen3"

    def test_run_recipe_inserted_right_after_engine(self):
        tag = compute_cache_engine(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True, run_recipe="mlx-abc123def456",
        )
        assert tag == "qwen3+run:mlx-abc123def456"

    def test_order_fixed_run_then_wa_then_nospk(self):
        tag = compute_cache_engine(
            "qwen3", word_align_enabled=True, language="eng",
            word_align_language="chi", diarize=False, run_recipe="mlx-abc123def456",
        )
        assert tag == "qwen3+run:mlx-abc123def456+wa:eng+nospk"

    def test_funasr_ignores_run_recipe(self):
        """非 qwen3 引擎免折维 (D4), run_recipe 一并忽略."""
        tag = compute_cache_engine(
            "funasr", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True, run_recipe="mlx-abc123def456",
        )
        assert tag == "funasr"


# ==================== cache_lookup_params strict ====================


class TestCacheLookupParamsRunRecipe:
    def test_run_recipe_tag_forces_strict_cross_engine(self):
        engine, allow_cross = cache_lookup_params(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True, run_recipe="mlx-abc123def456",
        )
        assert engine == "qwen3+run:mlx-abc123def456"
        assert allow_cross is False, "带 +run: 配方 tag 必须 strict (严禁跨引擎回退)"

    def test_plain_tag_keeps_config_default(self):
        engine, allow_cross = cache_lookup_params(
            "qwen3", word_align_enabled=False, language=None,
            word_align_language="chi", diarize=True,
        )
        assert engine == "qwen3"
        assert allow_cross is None


# ==================== cache_params / cache_params_for 自动透传 ====================


class TestCacheParamsAutoRecipe:
    def test_default_env_yields_bare_tag(self, monkeypatch):
        _delenv_diarize_backend(monkeypatch)
        opts = TranscribeOptions(language=None, diarize=True, word_align=False)
        engine, allow_cross = cache_params("qwen3", opts)
        assert engine == "qwen3"
        assert allow_cross is None

    def test_env_override_ort_cpu_yields_run_tag(self, monkeypatch):
        """FUNASR_QWEN3_DIARIZE_BACKEND=ort_cpu → 非默认配方 qwen3+run:gguf-<sha12>."""
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
        opts = TranscribeOptions(language=None, diarize=True, word_align=False)
        engine, allow_cross = cache_params("qwen3", opts)
        assert re.fullmatch(r"qwen3\+run:gguf-[0-9a-f]{12}", engine), f"got {engine}"
        assert allow_cross is False

    def test_env_override_keeps_wa_dim_in_order(self, monkeypatch):
        """diarize=True + wa: 顺序固定 run → wa (env 覆盖下非默认配方)."""
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
        opts = TranscribeOptions(language="eng", diarize=True, word_align=True)
        engine, _allow = cache_params("qwen3", opts)
        assert re.fullmatch(
            r"qwen3\+run:gguf-[0-9a-f]{12}\+wa:eng", engine
        ), f"run → wa 顺序固定, got {engine}"

    def test_nospk_with_gguf_stays_bare_even_with_env(self, monkeypatch):
        """diarize=False 时 diarize 参数不影响输出 (卡面锁定决策): gguf 无论 env
        覆盖与否输出相同 → 配方保持默认, tag 仍是裸 qwen3+nospk (不无谓切分缓存)."""
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
        opts = TranscribeOptions(language=None, diarize=False, word_align=False)
        engine, allow_cross = cache_params("qwen3", opts)
        assert engine == "qwen3+nospk"
        assert allow_cross is False

    def test_funasr_never_recipe_even_with_env(self, monkeypatch):
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
        engine, allow_cross = cache_params("funasr", TranscribeOptions())
        assert engine == "funasr"
        assert allow_cross is None

    def test_cache_params_for_auto_recipe(self, monkeypatch):
        """cache_params_for 走 cache_params, 自动透传 recipe (任务级入口)."""
        _delenv_diarize_backend(monkeypatch)
        task = TranscriptionTask(
            task_id="t", file_name="a.wav", file_path="", file_size=1,
            file_hash="h", engine="qwen3",
            options=TranscribeOptions(language=None, diarize=True, word_align=False),
        )
        tag, allow_cross = cache_params_for(task)
        assert tag == "qwen3"
        assert allow_cross is None

    def test_cache_params_for_with_env_override(self, monkeypatch):
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
        task = TranscriptionTask(
            task_id="t", file_name="a.wav", file_path="", file_size=1,
            file_hash="h", engine="qwen3",
            options=TranscribeOptions(language=None, diarize=True, word_align=False),
        )
        tag, allow_cross = cache_params_for(task)
        assert re.fullmatch(r"qwen3\+run:gguf-[0-9a-f]{12}", tag)
        assert allow_cross is False


class TestCacheSaveEngineForKeepsRun:
    """决策 B 降 +wa 时必须保留 +run 维 (不毒化同配方缓存)."""

    def _task(self, word_align=True, diarize=True, language="chi"):
        return TranscriptionTask(
            task_id="t", file_name="a.wav", file_path="", file_size=1,
            file_hash="h", engine="qwen3",
            options=TranscribeOptions(language=language, diarize=diarize, word_align=word_align),
        )

    def test_demote_wa_keeps_run_tag(self, monkeypatch):
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
        from src.core.database import cache_save_engine_for

        demoted = cache_save_engine_for(self._task(), has_words=False)
        assert re.fullmatch(r"qwen3\+run:gguf-[0-9a-f]{12}", demoted), (
            f"降 +wa 后必须保留 +run 维, got {demoted}"
        )


# ==================== 真实 DatabaseManager: +run 行写入与查询隔离 ====================


def _make_result(file_hash: str, text: str = "hi") -> TranscriptionResult:
    from src.models.schemas import TranscriptionSegment

    return TranscriptionResult(
        task_id="t", file_name="a.wav", file_hash=file_hash, duration=1.0,
        segments=[TranscriptionSegment(start_time=0, end_time=1, text=text, speaker="Speaker1")],
        speakers=["Speaker1"], processing_time=0.1,
    )


class TestRunRecipeRowsStrictIsolation:
    """跨发布边界: 真实 SQLite 库断言 +run 行写入与查询隔离 (卡面跨发布边界验收)."""

    @pytest.fixture
    def cross_engine_on(self):
        from src.core.config import config

        original = config.transcription.cache_cross_engine
        config.transcription.cache_cross_engine = True
        yield config
        config.transcription.cache_cross_engine = original

    @pytest.mark.asyncio
    async def test_run_row_exact_hit_and_bare_query_never_cross_hits(self, tmp_path, cross_engine_on):
        from src.core.database import DatabaseManager

        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        recipe = "gguf-abc123def456"
        await db.save_result(
            _make_result("hR"), raw_result={"engine": "qwen3"},
            engine=f"qwen3+run:{recipe}",
        )

        # 精确命中 (strict, 生产路径经 cache_lookup_params → allow_cross=False)
        hit = await db.get_cached_result(
            "hR", "json", engine=f"qwen3+run:{recipe}",
            allow_cross_engine=False, options=TranscribeOptions(),
        )
        assert hit is not None and hit.file_hash == "hR"

        # 裸 qwen3 请求 (即使 cross 开启) 不得命中 +run 行 (折维行被回退查询排除)
        miss = await db.get_cached_result(
            "hR", "json", engine="qwen3", allow_cross_engine=True,
            options=TranscribeOptions(),
        )
        assert miss is None, "裸请求不得跨引擎命中 +run: 行"

    @pytest.mark.asyncio
    async def test_run_query_never_falls_back_to_bare_row(self, tmp_path, cross_engine_on):
        from src.core.database import DatabaseManager

        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        await db.save_result(
            _make_result("hS"), raw_result={"engine": "qwen3"}, engine="qwen3"
        )

        hit = await db.get_cached_result(
            "hS", "json", engine="qwen3+run:gguf-abc123def456",
            allow_cross_engine=False, options=TranscribeOptions(),
        )
        assert hit is None, "+run: 请求 strict, miss 不得回退裸行"

    @pytest.mark.asyncio
    async def test_different_recipe_ids_isolated(self, tmp_path, cross_engine_on):
        from src.core.database import DatabaseManager

        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        await db.save_result(
            _make_result("hT"), raw_result={"engine": "qwen3"},
            engine="qwen3+run:gguf-aaaa11111111",
        )
        hit = await db.get_cached_result(
            "hT", "json", engine="qwen3+run:gguf-bbbb22222222",
            allow_cross_engine=False, options=TranscribeOptions(),
        )
        assert hit is None, "不同配方 id 之间必须隔离"

    @pytest.mark.asyncio
    async def test_nospk_projection_fallback_stays_within_recipe(self, tmp_path, cross_engine_on):
        """nospk 出口投影回退只剥 +nospk: 同配方同 wa-tag 的 diarized 行可投影,
        不同配方的行不得命中 (投影不回写, E1+T2)."""
        from src.core.database import DatabaseManager

        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        recipe = "gguf-abc123def456"
        await db.save_result(
            _make_result("hN", text="带词"), raw_result=None,
            engine=f"qwen3+run:{recipe}+wa:chi",
        )

        # 同配方 +nospk 查询 → 投影回退命中同配方 diarized 行
        hit = await db.get_cached_result(
            "hN", "json", engine=f"qwen3+run:{recipe}+wa:chi+nospk",
            allow_cross_engine=False, options=TranscribeOptions(diarize=False, word_align=True),
        )
        assert hit is not None, "nospk 投影回退应命中同配方 diarized 行"
        assert hit.speakers in (None, []), "投影行应抹 speaker"

        # 不同配方 +nospk 查询 → miss
        miss = await db.get_cached_result(
            "hN", "json", engine="qwen3+run:gguf-bbbb22222222+nospk",
            allow_cross_engine=False, options=TranscribeOptions(diarize=False),
        )
        assert miss is None, "不同配方的 nospk 查询不得命中他配方行"


# ==================== Card A2: MLX 配方维 (模型/revision/量化/chunk 入摘要) ====================


class TestMlxRecipeParams:
    def test_mlx_recipe_includes_model_and_params(self):
        id1 = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
            mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="abc123def456",
            mlx_quant_bits=4, mlx_chunk_sec=30.0,
        )
        assert re.fullmatch(r"mlx-[0-9a-f]{12}", id1)
        # 同参数确定性
        id2 = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
            mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="abc123def456",
            mlx_quant_bits=4, mlx_chunk_sec=30.0,
        )
        assert id1 == id2

    def test_mlx_recipe_different_params_differ(self):
        ids = {
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="aaa",
                mlx_quant_bits=4, mlx_chunk_sec=30.0,
            ),
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="org/other", mlx_revision="aaa",
                mlx_quant_bits=4, mlx_chunk_sec=30.0,
            ),
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="bbb",
                mlx_quant_bits=4, mlx_chunk_sec=30.0,
            ),
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="aaa",
                mlx_quant_bits=8, mlx_chunk_sec=30.0,
            ),
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="aaa",
                mlx_quant_bits=4, mlx_chunk_sec=20.0,
            ),
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision="aaa",
                mlx_quant_bits=4, mlx_chunk_sec=20.0,
            ),
        }
        assert len(ids) == 5, f"不同 MLX 参数必须产出不同配方, got {ids}"

    @pytest.mark.parametrize("bad_rev", [None, "", "   "])
    def test_mlx_recipe_requires_determined_revision(self, bad_rev):
        """成对不变式: revision 不确定时严禁生成可复用配方键 (也不得退回裸 qwen3)."""
        with pytest.raises(ValueError, match="QWEN3-MLX-REVISION-REQUIRED"):
            build_qwen3_run_recipe(
                asr_backend="mlx", diarize=True, diarize_backend=None, step_sec=1.0,
                mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_revision=bad_rev,
                mlx_quant_bits=4, mlx_chunk_sec=30.0,
            )

    def test_mlx_recipe_nospk_excludes_diarize_params(self):
        """diarize=False: MLX 参数入摘要, diarize 参数不入 (卡面锁定)."""
        a = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=False, diarize_backend="ort_cpu", step_sec=2.0,
            mlx_model_id="m", mlx_revision="r", mlx_quant_bits=4, mlx_chunk_sec=30.0,
        )
        b = build_qwen3_run_recipe(
            asr_backend="mlx", diarize=False, diarize_backend=None, step_sec=1.0,
            mlx_model_id="m", mlx_revision="r", mlx_quant_bits=4, mlx_chunk_sec=30.0,
        )
        assert a == b

    def test_gguf_path_ignores_mlx_kwargs(self):
        """gguf 路径 100% 不变: 传 MLX kwargs 也按老逻辑 (默认 → None, 不进摘要)."""
        assert build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=1.0,
            mlx_model_id="m", mlx_revision="r", mlx_quant_bits=4, mlx_chunk_sec=30.0,
        ) is None
        legacy = build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend="ort_cpu", step_sec=1.0
        )
        with_kwargs = build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend="ort_cpu", step_sec=1.0,
            mlx_model_id="m", mlx_revision="r", mlx_quant_bits=4, mlx_chunk_sec=30.0,
        )
        assert legacy == with_kwargs


class TestCacheParamsAutoMlxRecipe:
    def test_config_mlx_yields_run_tag_with_wa_order(self, monkeypatch):
        """config.qwen3.asr_backend=mlx → cache_params 自动折 qwen3+run:mlx-<sha12>+wa 维."""
        _delenv_diarize_backend(monkeypatch)
        from src.core.config import config
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        monkeypatch.setattr(config.qwen3, "asr_backend", "mlx")
        monkeypatch.setattr(asr_mlx_mod, "resolve_cached_mlx_revision", lambda mid: "abc123def456")
        opts = TranscribeOptions(language="eng", diarize=True, word_align=True)
        engine, allow_cross = cache_params("qwen3", opts)
        assert re.fullmatch(
            r"qwen3\+run:mlx-[0-9a-f]{12}\+wa:eng", engine
        ), f"run → wa 顺序固定, got {engine}"
        assert allow_cross is False

    def test_config_mlx_nospk_tag(self, monkeypatch):
        _delenv_diarize_backend(monkeypatch)
        from src.core.config import config
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        monkeypatch.setattr(config.qwen3, "asr_backend", "mlx")
        monkeypatch.setattr(asr_mlx_mod, "resolve_cached_mlx_revision", lambda mid: "abc123def456")
        opts = TranscribeOptions(language=None, diarize=False, word_align=False)
        engine, allow_cross = cache_params("qwen3", opts)
        assert re.fullmatch(r"qwen3\+run:mlx-[0-9a-f]{12}\+nospk", engine), engine
        assert allow_cross is False

    def test_config_gguf_stays_bare(self, monkeypatch):
        _delenv_diarize_backend(monkeypatch)
        from src.core.config import config

        monkeypatch.setattr(config.qwen3, "asr_backend", "gguf")
        opts = TranscribeOptions(language=None, diarize=True, word_align=False)
        engine, allow_cross = cache_params("qwen3", opts)
        assert engine == "qwen3" and allow_cross is None

    def test_funasr_engine_ignores_mlx_config(self, monkeypatch):
        from src.core.config import config

        monkeypatch.setattr(config.qwen3, "asr_backend", "mlx")
        engine, _ = cache_params("funasr", TranscribeOptions())
        assert engine == "funasr"

    @pytest.mark.asyncio
    async def test_mlx_rows_strict_isolation_real_db(self, tmp_path):
        """真实 SQLite: qwen3+run:mlx-* 行写入后, 裸 qwen3 与他配方查询互不命中."""
        from src.core.database import DatabaseManager

        db = DatabaseManager(db_path=str(tmp_path / "mlx.db"))
        await db.init_db()
        recipe = "mlx-abc123def456"
        await db.save_result(
            _make_result("hM"), raw_result={"engine": "qwen3", "asr_backend": "mlx"},
            engine=f"qwen3+run:{recipe}",
        )
        hit = await db.get_cached_result(
            "hM", "json", engine=f"qwen3+run:{recipe}",
            allow_cross_engine=False, options=TranscribeOptions(),
        )
        assert hit is not None and hit.file_hash == "hM"
        miss_bare = await db.get_cached_result(
            "hM", "json", engine="qwen3", allow_cross_engine=True,
            options=TranscribeOptions(),
        )
        assert miss_bare is None, "裸请求不得命中 +run:mlx 行"
        miss_other = await db.get_cached_result(
            "hM", "json", engine="qwen3+run:mlx-000000000000",
            allow_cross_engine=False, options=TranscribeOptions(),
        )
        assert miss_other is None, "不同 MLX 配方之间必须隔离"


# ==================== R2: revision 不确定 → 禁止缓存读写 (成对不变式) ====================


def _install_fake_mlx(monkeypatch, resolved_path):
    """注入最小 fake mlx / mlx_qwen3_asr, 让真实 build_mlx_engine 在 Linux 跑通."""
    core = types.ModuleType("mlx.core")
    core.float16 = np.float16
    nn = types.ModuleType("mlx.nn")
    nn.quantize = lambda model, bits=None, group_size=None: None
    pkg = types.ModuleType("mlx")
    pkg.core, pkg.nn = core, nn
    qwen = types.ModuleType("mlx_qwen3_asr")
    loaded_model = types.SimpleNamespace(quantized=False)

    def _session(model=None, dtype=None):
        return types.SimpleNamespace(
            model=loaded_model,
            tokenizer=types.SimpleNamespace(eos_token_id=None, pad_token_id=0),
            model_info={"resolved_model_path": resolved_path},
        )

    qwen.Session = _session
    for name, mod in (
        ("mlx", pkg), ("mlx.core", core), ("mlx.nn", nn), ("mlx_qwen3_asr", qwen),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


class TestMlxRevisionCacheBypass:
    """成对不变式: 确定 revision → 可复用配方; 不确定 → 禁止读写缓存且无法生成配方键."""

    @pytest.fixture
    def mlx_cfg(self, monkeypatch):
        from src.core.config import config
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        _delenv_diarize_backend(monkeypatch)
        monkeypatch.setattr(config.qwen3, "asr_backend", "mlx")
        monkeypatch.setattr(config.qwen3, "mlx_model_id", "Qwen/Qwen3-ASR-1.7B")
        return config, asr_mlx_mod

    def test_no_revision_blocks_read_write_and_recipe(self, mlx_cfg, monkeypatch):
        """revision=None: 读写同闸 (cache_allowed_for=False) 且配方键物理不可生成."""
        config, asr_mlx_mod = mlx_cfg
        monkeypatch.setattr(asr_mlx_mod, "resolve_cached_mlx_revision", lambda mid: None)
        monkeypatch.setattr(config.transcription, "default_engine", "qwen3")

        with patch("src.core.database.logger") as mock_logger:
            assert cache_allowed_for(TranscribeOptions(), engine="qwen3") is False
            assert cache_allowed_for(TranscribeOptions()) is False, "单参取 default_engine"
        assert any(
            "QWEN3-MLX-CACHE-BYPASSED-NO-REVISION" in str(c.args[0])
            for c in mock_logger.warning.call_args_list
        ), "必须打 QWEN3-MLX-CACHE-BYPASSED-NO-REVISION 告警"

        with pytest.raises(ValueError, match="QWEN3-MLX-REVISION-REQUIRED"):
            cache_params("qwen3", TranscribeOptions())

    def test_determined_revision_allows_cache_and_recipe(self, mlx_cfg, monkeypatch):
        """确定 revision: cache_allowed_for=True 且 cache_params 产出 qwen3+run:mlx-*."""
        config, asr_mlx_mod = mlx_cfg
        monkeypatch.setattr(asr_mlx_mod, "resolve_cached_mlx_revision", lambda mid: "abc123def456")
        monkeypatch.setattr(config.transcription, "default_engine", "qwen3")

        assert cache_allowed_for(TranscribeOptions(), engine="qwen3") is True
        assert cache_allowed_for(TranscribeOptions()) is True
        tag, allow_cross = cache_params("qwen3", TranscribeOptions())
        assert re.fullmatch(r"qwen3\+run:mlx-[0-9a-f]{12}", tag), tag
        assert allow_cross is False

    def test_funasr_default_engine_not_blocked(self, mlx_cfg, monkeypatch):
        """default_engine=funasr 时即使 asr_backend=mlx 也不误伤 FunASR 缓存."""
        config, asr_mlx_mod = mlx_cfg
        monkeypatch.setattr(asr_mlx_mod, "resolve_cached_mlx_revision", lambda mid: None)
        monkeypatch.setattr(config.transcription, "default_engine", "funasr")
        assert cache_allowed_for(TranscribeOptions()) is True

    def test_gguf_backend_skips_mlx_check(self, monkeypatch):
        """asr_backend=gguf 不触发 MLX revision 探测 (gguf 路径 100% 不变)."""
        from src.core.config import config
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        _delenv_diarize_backend(monkeypatch)
        monkeypatch.setattr(config.qwen3, "asr_backend", "gguf")
        monkeypatch.setattr(config.transcription, "default_engine", "qwen3")
        monkeypatch.setattr(
            asr_mlx_mod, "resolve_cached_mlx_revision",
            lambda mid: pytest.fail("gguf 路径不得调用 MLX revision 探测"),
        )
        assert cache_allowed_for(TranscribeOptions(), engine="qwen3") is True

    @pytest.mark.asyncio
    async def test_lifecycle_cold_blocked_then_loaded_revision_binds_cache(
        self, mlx_cfg, monkeypatch, tmp_path
    ):
        """端到端生命周期: 冷态多 snapshot 无 refs/main → 禁缓存; build_mlx_engine 锁定
        真实 revision 后恢复可缓存, 且 DatabaseManager 读写精确绑定该 revision."""
        config, _ = mlx_cfg
        from src.core.database import DatabaseManager
        from src.core.qwen3.asr_mlx import build_mlx_engine, reset_loaded_mlx_revisions

        model_id = "Qwen/Qwen3-ASR-1.7B"
        repo = tmp_path / "hub" / ("models--" + model_id.replace("/", "--"))
        for rev in ("aaa111", "zzz999"):  # 多 snapshot 且无 refs/main → revision 不确定
            (repo / "snapshots" / rev).mkdir(parents=True)
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        monkeypatch.setattr(config.transcription, "default_engine", "qwen3")

        reset_loaded_mlx_revisions()
        try:
            assert cache_allowed_for(TranscribeOptions(), engine="qwen3") is False, "冷态必须禁缓存"
            with pytest.raises(ValueError, match="QWEN3-MLX-REVISION-REQUIRED"):
                cache_params("qwen3", TranscribeOptions())

            # 真实 build_mlx_engine 锁定 revision (fake mlx 注入, resolved 指向 zzz999)
            _install_fake_mlx(monkeypatch, f"{repo}/snapshots/zzz999/model")
            engine = build_mlx_engine(model_id, quant_bits=4)
            assert engine.model_revision == "zzz999"

            assert cache_allowed_for(TranscribeOptions(), engine="qwen3") is True
            tag, allow_cross = cache_params("qwen3", TranscribeOptions())
            assert re.fullmatch(r"qwen3\+run:mlx-[0-9a-f]{12}", tag), tag

            db = DatabaseManager(db_path=str(tmp_path / "life.db"))
            await db.init_db()
            await db.save_result(
                _make_result("hL"), raw_result={"engine": "qwen3", "asr_backend": "mlx"},
                engine=tag,
            )
            hit = await db.get_cached_result(
                "hL", "json", engine=tag, allow_cross_engine=allow_cross,
                options=TranscribeOptions(),
            )
            assert hit is not None and hit.file_hash == "hL", "确定 revision 后精确命中"
            other = await db.get_cached_result(
                "hL", "json", engine="qwen3+run:mlx-000000000000",
                allow_cross_engine=False, options=TranscribeOptions(),
            )
            assert other is None, "他配方不得命中"
        finally:
            reset_loaded_mlx_revisions()
