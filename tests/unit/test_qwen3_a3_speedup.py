"""Card A3 — Mac MLX 真机 P1 崩溃修复与长音频提速收口测试.

覆盖 (对应卡面 4 项实现):
1. build_mlx_engine 量化后 mx.eval(model.parameters()) + 清 cache
   (P1: 惰性量化图跨线程 Metal stream SIGABRT + 3.2GB 冷内存驻留)
2. MlxThreadExecutor 单线程亲和: executor 惰性创建 / run_and_close 同线程执行 /
   cleanup 异常传播且线程池不泄漏
3. Qwen3DiarizeTranscriber mlx 后端 initialize/transcribe/cleanup 全部钉在专职
   线程 (gguf 保持 None 默认线程池); diarize_step_sec 透传 run_diarization_dispatched
4. diarize_step_sec 配置 (env / gt=0 校验) / run recipe 缓存隔离 (非 1.0 → +run:)
   / run_diarization_dispatched step_samples ort 透传与 sherpa QWEN3-DIARIZE-STEP-IGNORED
5. cluster_merge 单人短路 (零 embedding 提取) + build_centroids max_workers 并发
   与串行结果一致 + 单段异常容错
6. build_ort_cpu_embedding_extractor_fn (session 接线 / <0.3s 过滤 / >120s 等宽
   分段平均 / NaN 过滤 / L2 归一化) + ort_cpu 自动接线 (extractor / max_workers)
"""
from __future__ import annotations

import asyncio
import threading
import types

import numpy as np
import pytest
from pydantic import ValidationError

import src.core.config as config_module
import src.core.qwen3.cluster_merge as cluster_merge_mod
import src.core.qwen3.diarize_ort as diarize_ort_mod
import src.core.qwen3.asr_mlx as asr_mlx_mod
import src.core.qwen3_transcriber as qwen3_transcriber_mod
from src.core.config import Config, Qwen3Config
from src.core.database import _qwen3_effective_run_recipe, build_qwen3_run_recipe
from src.core.qwen3.asr import ASRResult
from src.core.qwen3.asr_mlx import build_mlx_engine, reset_loaded_mlx_revisions
from src.core.qwen3.audio_io import DecodedAudio
from src.core.qwen3.cluster_merge import apply_cluster_centroid_merge, build_centroids
from src.core.qwen3.diarize import run_diarization_dispatched
from src.core.qwen3.mlx_config import (
    _MLX_ENV_FIELDS,
    MlxThreadExecutor,
    Qwen3MlxConfigMixin,
    apply_qwen3_mlx_env_overrides,
)
from src.core.qwen3_transcriber import (
    Qwen3DiarizeTranscriber,
    apply_cluster_centroid_merge_to_turns,
    get_qwen3_transcriber,
    reset_qwen3_transcriber_singleton,
)
from src.models.schemas import TranscribeOptions


# ==================== 公共 fixture / helper ====================


@pytest.fixture(autouse=True)
def _isolate_global_config(monkeypatch):
    """隔离全局 config 单例与 env (recipe / factory 测试会读改 config.qwen3)."""
    for key in list(__import__("os").environ.keys()):
        if key in ("FUNASR_QWEN3_DIARIZE_BACKEND", "FUNASR_QWEN3_DIARIZE_STEP_SEC"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        qwen3_transcriber_mod, "decode_audio_16k",
        lambda path: DecodedAudio(samples=np.zeros(16000, dtype=np.float32), source_path=path),
    )
    yield
    reset_qwen3_transcriber_singleton()


class _FakeMlxWorld:
    """注入最小 fake mlx / mlx_qwen3_asr (记录 eval / quantize / clear_cache 调用)."""

    def __init__(self):
        self.eval_args: list = []
        self.clear_cache_calls = 0
        self.metal_clear_cache_calls = 0
        self.quantize_calls: list = []
        self.model = types.SimpleNamespace(
            quantized=False,
            # 哨兵返回值: 断言 mx.eval 收到的正是 model.parameters() 的产物
            parameters=lambda: "PARAMS-SENTINEL",
        )
        self.tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0)
        self.session = types.SimpleNamespace(
            model=self.model,
            tokenizer=self.tokenizer,
            model_info={
                "resolved_model_path": "/fake/hub/models--Qwen--Qwen3-ASR-1.7B"
                                        "/snapshots/revabc123/model"
            },
        )

    def install(self, monkeypatch):
        core = types.ModuleType("mlx.core")
        core.float16 = np.float16
        core.int32 = np.int32
        core.eval = lambda *args: self.eval_args.extend(args)
        core.clear_cache = lambda: setattr(
            self, "clear_cache_calls", self.clear_cache_calls + 1
        )
        core.metal = types.SimpleNamespace(
            clear_cache=lambda: setattr(
                self, "metal_clear_cache_calls", self.metal_clear_cache_calls + 1
            )
        )
        nn = types.ModuleType("mlx.nn")
        nn.quantize = lambda model, bits, group_size: self.quantize_calls.append(
            (bits, group_size)
        )
        mlx = types.ModuleType("mlx")
        mlx.core = core
        mlx.nn = nn
        generate = types.ModuleType("mlx_qwen3_asr.generate")
        generate.GenerationConfig = type(
            "GenerationConfig", (), {"eos_token_ids": [151643]}
        )
        q = types.ModuleType("mlx_qwen3_asr")
        q.Session = lambda model, dtype=None: self.session
        q.generate = generate
        monkeypatch.setitem(__import__("sys").modules, "mlx", mlx)
        monkeypatch.setitem(__import__("sys").modules, "mlx.core", core)
        monkeypatch.setitem(__import__("sys").modules, "mlx.nn", nn)
        monkeypatch.setitem(__import__("sys").modules, "mlx_qwen3_asr", q)
        monkeypatch.setitem(__import__("sys").modules, "mlx_qwen3_asr.generate", generate)


@pytest.fixture
def fake_mlx_world(monkeypatch):
    world = _FakeMlxWorld()
    world.install(monkeypatch)
    reset_loaded_mlx_revisions()
    yield world
    reset_loaded_mlx_revisions()


def _make_tx(**overrides) -> Qwen3DiarizeTranscriber:
    """构造测试用 transcriber: 关闭 cluster_merge / silence_align / short_guard
    后处理层 (后续各测试按需开启), 保持 transcribe 全流程可 mock 穿透."""
    defaults = dict(
        asr_model_dir="/models/qwen3",
        segmentation_model="/models/seg.onnx",
        embedding_model="/models/titanet.onnx",
        cluster_merge_enabled=False,
        silence_align_enabled=False,
        short_segment_guard_enabled=False,
    )
    defaults.update(overrides)
    return Qwen3DiarizeTranscriber(**defaults)


def _fake_asr_result(backend: str = "gguf") -> ASRResult:
    return ASRResult(
        text="hello world",
        items=[],
        chunks=[],
        duration=1.0,
        elapsed=0.1,
        rtf=0.1,
        peak_rss_mb=1.0,
        rss_delta_mb=0.0,
        backend=backend,
    )


def _run_transcribe_capture_diarize(tx: Qwen3DiarizeTranscriber, monkeypatch) -> dict:
    """跑完整 transcribe(diarize=True), 捕获 diarize kwargs 与 ASR 执行线程.

    mock 点: _ensure_engine / _run_asr_for_backend / run_diarization_dispatched /
    calculate_file_hash; 其余后处理 (filter_spurious / merge / relabel) 用真实实现
    (空 turns 输入有既有兜底分支), 保证 kwargs 组装逻辑被真实 transcribe 路径执行.
    """
    captured: dict = {}

    def fake_dispatch(audio_path, **kwargs):
        captured["diarize_kwargs"] = kwargs
        return []

    def fake_asr(audio_path, engine, context, **_kwargs):
        captured["asr_thread"] = threading.get_ident()
        return _fake_asr_result(backend=tx.asr_backend)

    async def fake_hash(path):
        return "fakehash"

    monkeypatch.setattr(
        qwen3_transcriber_mod, "run_diarization_dispatched", fake_dispatch
    )
    monkeypatch.setattr(tx, "_ensure_engine", lambda: object())
    monkeypatch.setattr(tx, "_run_asr_for_backend", fake_asr)
    monkeypatch.setattr(qwen3_transcriber_mod, "calculate_file_hash", fake_hash)
    asyncio.run(tx.transcribe("/tmp/fake-a3.wav", "t-a3"))
    return captured


# ==================== 1. 量化后 mx.eval + 清 cache ====================


class TestQuantizeEvalAndCacheClear:
    def test_quantize_evals_parameters_and_clears_cache(self, fake_mlx_world):
        """卡面 P1: 量化是惰性图, 必须 eval 物化 + 清 FP16 原始权重 cache."""
        engine = build_mlx_engine("Qwen/Qwen3-ASR-1.7B", quant_bits=4)
        assert isinstance(engine, asr_mlx_mod.MlxASREngine)
        assert fake_mlx_world.quantize_calls == [(4, 64)]
        assert "PARAMS-SENTINEL" in fake_mlx_world.eval_args, (
            "量化后必须立即 mx.eval(model.parameters()) 物化量化权重 "
            "(否则惰性图绑定加载线程 Metal stream, 跨线程 SIGABRT)"
        )
        assert fake_mlx_world.clear_cache_calls >= 1, (
            "量化后必须清 MLX cache 释放未量化 FP16 原始权重 (真机 RSS 4773→493MB)"
        )

    def test_quant_bits_zero_skips_eval_and_clear(self, fake_mlx_world):
        """不量化路径 (quant_bits=0) 不得触发 eval / clear_cache (零行为变化)."""
        build_mlx_engine("m", quant_bits=0)
        assert fake_mlx_world.quantize_calls == []
        assert fake_mlx_world.eval_args == []
        assert fake_mlx_world.clear_cache_calls == 0

    def test_already_quantized_model_skips_reeval(self, fake_mlx_world):
        """已量化模型 (vendor 预量化) 不重复 quantize, 也不进 eval 分支."""
        fake_mlx_world.model.quantized = True
        build_mlx_engine("m", quant_bits=4)
        assert fake_mlx_world.quantize_calls == []
        assert fake_mlx_world.eval_args == []


# ==================== 2. MlxThreadExecutor ====================


class TestMlxThreadExecutor:
    def test_executor_lazy_created_and_singleton(self):
        exec_holder = MlxThreadExecutor()
        assert exec_holder._executor is None, "executor 必须惰性创建 (不访问不建线程)"
        pool = exec_holder.executor
        assert pool is exec_holder.executor, "重复访问返回同一执行器"
        assert pool._max_workers == 1, "单线程执行器 (Metal stream 亲和前提)"

    def test_run_and_close_executes_in_same_executor_thread(self):
        holder = MlxThreadExecutor()
        pool_thread = holder.executor.submit(threading.get_ident).result()
        seen: list = []
        holder.run_and_close(lambda: seen.append(threading.get_ident()))
        assert seen == [pool_thread], "cleanup 必须在执行器同一线程上同步执行"
        assert holder._executor is None, "run_and_close 后线程池必须释放"

    def test_run_and_close_without_executor_runs_inline(self):
        holder = MlxThreadExecutor()
        seen: list = []
        holder.run_and_close(lambda: seen.append(threading.get_ident()))
        assert seen == [threading.get_ident()], "执行器未创建时直接当前线程调用"
        assert holder._executor is None

    def test_cleanup_exception_propagates_and_pool_released(self):
        holder = MlxThreadExecutor()
        holder.executor  # 先创建线程池

        def boom():
            raise ValueError("cleanup boom")

        with pytest.raises(ValueError, match="cleanup boom"):
            holder.run_and_close(boom)
        assert holder._executor is None, "cleanup_fn 抛异常后 finally 仍释放线程池"

    def test_run_and_close_idempotent(self):
        holder = MlxThreadExecutor()
        calls: list = []
        holder.run_and_close(lambda: calls.append(1))
        holder.run_and_close(lambda: calls.append(2))  # 第二次走 inline 分支
        assert calls == [1, 2]

    def test_non_callable_cleanup_fn_releases_pool(self):
        holder = MlxThreadExecutor()
        holder.executor
        holder.run_and_close(None)
        assert holder._executor is None
        holder.run_and_close(None)  # 已释放后再调不崩
        assert holder._executor is None


# ==================== 3. transcriber mlx 线程亲和接线 ====================


class TestTranscriberMlxExecutorWiring:
    def test_mlx_backend_creates_executor_gguf_none(self):
        mlx_tx = _make_tx(asr_backend="mlx")
        assert mlx_tx._mlx_exec is not None
        assert mlx_tx._asr_executor() is mlx_tx._mlx_exec.executor
        assert mlx_tx.diarize_step_sec == 1.0, "默认步长 1.0 (禁止默认行为变化)"
        gguf_tx = _make_tx()
        assert gguf_tx._mlx_exec is None, "gguf 后端不建执行器 (默认路径零开销)"
        assert gguf_tx._asr_executor() is None

    def test_initialize_pins_engine_load_to_executor_thread(self, monkeypatch):
        tx = _make_tx(asr_backend="mlx")
        fake_rt = types.SimpleNamespace(name="cpu", validate=lambda: None)
        monkeypatch.setattr("src.core.runtime.detect_runtime", lambda: fake_rt)
        monkeypatch.setattr("src.core.runtime.describe_runtime", lambda rt: "fake")
        ident_holder: dict = {}

        def fake_ensure_engine():
            ident_holder["ensure_thread"] = threading.get_ident()
            return object()

        monkeypatch.setattr(tx, "_ensure_engine", fake_ensure_engine)
        monkeypatch.setattr(tx, "_ensure_embedding_extractor_fn", lambda: None)
        asyncio.run(tx.initialize())
        pool_thread = tx._asr_executor().submit(threading.get_ident).result()
        assert ident_holder["ensure_thread"] == pool_thread, (
            "initialize 的引擎加载必须跑在 MLX 专职单线程上 (Metal stream 亲和)"
        )
        tx._mlx_exec.run_and_close(None)  # 测试收尾释放线程

    def test_transcribe_pins_asr_to_executor_thread(self, monkeypatch):
        """mlx 后端 transcribe 中 ASR 执行线程 == 执行器线程 (卡面 P1 场景复现)."""
        tx = _make_tx(asr_backend="mlx")
        pool_thread = tx._asr_executor().submit(threading.get_ident).result()
        captured = _run_transcribe_capture_diarize(tx, monkeypatch)
        assert captured["asr_thread"] == pool_thread, (
            "transcribe 的 _run_asr_for_backend 必须钉在 MLX 专职线程, "
            "否则惰性图跨线程触发 'There is no Stream(gpu, N)' SIGABRT"
        )
        tx._mlx_exec.run_and_close(None)

    def test_gguf_transcribe_keeps_default_pool(self, monkeypatch):
        """gguf 后端 ASR 落默认线程池 (非主线程, 行为不变), 不建执行器."""
        tx = _make_tx()
        captured = _run_transcribe_capture_diarize(tx, monkeypatch)
        assert tx._mlx_exec is None
        assert captured["asr_thread"] != threading.get_ident(), (
            "gguf 路径 ASR 仍走线程池 (不阻塞 event loop)"
        )

    def test_cleanup_runs_engine_cleanup_in_executor_thread(self):
        tx = _make_tx(asr_backend="mlx")
        pool_thread = tx._asr_executor().submit(threading.get_ident).result()
        engine_state: dict = {}

        class _Engine:
            def cleanup(self):
                engine_state["thread"] = threading.get_ident()
                engine_state["calls"] = engine_state.get("calls", 0) + 1

        tx._asr_engine = _Engine()
        tx.cleanup()
        assert engine_state["calls"] == 1
        assert engine_state["thread"] == pool_thread, "mlx 引擎 cleanup 必须回专职线程跑"
        assert tx._asr_engine is None
        assert tx._mlx_exec._executor is None, "cleanup 后线程池释放 (不泄漏线程)"

    def test_cleanup_exception_propagates_and_releases_pool(self):
        tx = _make_tx(asr_backend="mlx")

        class _BadEngine:
            def cleanup(self):
                raise ValueError("engine cleanup boom")

        tx._asr_engine = _BadEngine()
        with pytest.raises(ValueError, match="engine cleanup boom"):
            tx.cleanup()
        assert tx._mlx_exec._executor is None, "cleanup 异常向上传播且线程池不泄漏"

    def test_gguf_cleanup_without_cleanup_method_unchanged(self):
        tx = _make_tx()
        tx._asr_engine = object()  # gguf 引擎无 cleanup → 原样跳过不抛
        tx.cleanup()
        assert tx._asr_engine is None


# ==================== 4a. diarize_step_sec 配置与 env ====================


class TestDiarizeStepSecConfig:
    def test_default_is_1(self):
        assert Qwen3Config().diarize_step_sec == 1.0, "默认 1.0 保零回归"
        assert issubclass(Qwen3Config, Qwen3MlxConfigMixin)

    def test_field_constraint_gt_zero(self):
        with pytest.raises(ValidationError):
            Qwen3Config(diarize_step_sec=0)
        with pytest.raises(ValidationError):
            Qwen3Config(diarize_step_sec=-2.0)

    def test_env_fields_registered(self):
        assert ("diarize_step_sec", "FUNASR_QWEN3_DIARIZE_STEP_SEC", float) in _MLX_ENV_FIELDS

    def test_env_override_injects_float(self, monkeypatch):
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_STEP_SEC", "2.0")
        data: dict = {"qwen3": {}}
        apply_qwen3_mlx_env_overrides(data["qwen3"], Config._override_if_set)
        assert data["qwen3"]["diarize_step_sec"] == 2.0
        cfg = Qwen3Config(**data["qwen3"])
        assert cfg.diarize_step_sec == 2.0

    def test_no_env_keeps_empty(self, monkeypatch):
        data: dict = {"qwen3": {}}
        apply_qwen3_mlx_env_overrides(data["qwen3"], Config._override_if_set)
        assert data["qwen3"] == {}, "无 env 时不注入任何键 (上层留空语义)"


# ==================== 4b. 缓存配方隔离 ====================


class TestRecipeStepIsolation:
    def test_step_2_gguf_recipe_not_bare(self):
        recipe = build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=2.0
        )
        assert recipe is not None and recipe.startswith("gguf-"), (
            "非默认 step 必须落 +run: 严格隔离, 不得命中裸 qwen3 老缓存"
        )
        assert build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=2.0
        ) == recipe, "同 step 配方确定性一致"

    def test_step_1_default_path_stays_bare(self):
        assert build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=1.0
        ) is None

    def test_step_changes_recipe_id(self):
        r1 = build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=1.5
        )
        r2 = build_qwen3_run_recipe(
            asr_backend="gguf", diarize=True, diarize_backend=None, step_sec=2.0
        )
        assert r1 != r2

    def test_effective_recipe_reads_config_step(self, monkeypatch):
        monkeypatch.setattr(config_module.config.qwen3, "diarize_step_sec", 2.0)
        recipe = _qwen3_effective_run_recipe(TranscribeOptions(diarize=True))
        assert recipe is not None and recipe.startswith("gguf-")

    def test_effective_recipe_default_keeps_bare_qwen3(self, monkeypatch):
        monkeypatch.setattr(config_module.config.qwen3, "diarize_step_sec", 1.0)
        assert _qwen3_effective_run_recipe(TranscribeOptions(diarize=True)) is None

    def test_effective_recipe_mlx_step_diverges(self, monkeypatch):
        """mlx 配方: diarize_step_sec 变化必须改变 recipe (不同步长严禁互中)."""
        monkeypatch.setattr(config_module.config.qwen3, "asr_backend", "mlx")
        monkeypatch.setattr(asr_mlx_mod, "resolve_cached_mlx_revision", lambda m: "rev1")
        monkeypatch.setattr(config_module.config.qwen3, "diarize_step_sec", 2.0)
        recipe_2s = _qwen3_effective_run_recipe(TranscribeOptions(diarize=True))
        monkeypatch.setattr(config_module.config.qwen3, "diarize_step_sec", 1.0)
        recipe_1s = _qwen3_effective_run_recipe(TranscribeOptions(diarize=True))
        assert recipe_2s.startswith("mlx-") and recipe_1s.startswith("mlx-")
        assert recipe_2s != recipe_1s

    def test_factory_passthrough_diarize_step_sec(self, monkeypatch):
        """inproc pool 默认 factory 透传 diarize_step_sec (字段映射与单例一致)."""
        from src.core.qwen3_inproc_pool import _default_transcriber_factory

        monkeypatch.setattr(
            config_module, "config",
            types.SimpleNamespace(qwen3=Qwen3Config(diarize_step_sec=2.0)),
        )
        assert _default_transcriber_factory().diarize_step_sec == 2.0
        monkeypatch.setattr(
            config_module, "config",
            types.SimpleNamespace(qwen3=Qwen3Config()),
        )
        assert _default_transcriber_factory().diarize_step_sec == 1.0

    def test_get_qwen3_transcriber_passthrough(self, monkeypatch):
        monkeypatch.setattr(
            config_module, "config",
            types.SimpleNamespace(qwen3=Qwen3Config(diarize_step_sec=2.5)),
        )
        tx = get_qwen3_transcriber()
        assert tx.diarize_step_sec == 2.5
        reset_qwen3_transcriber_singleton()


# ==================== 4c. run_diarization_dispatched step 透传与告警 ====================


class TestDispatchStepSamples:
    def _capture_ort(self, monkeypatch, fn_name):
        captured: dict = {}

        def fake(audio_path, **kwargs):
            captured["kwargs"] = kwargs
            return []

        monkeypatch.setattr(diarize_ort_mod, fn_name, fake)
        return captured

    def test_ort_cpu_passes_step_samples(self, monkeypatch):
        captured = self._capture_ort(monkeypatch, "run_diarization_ort_cpu")
        run_diarization_dispatched(
            "/tmp/a.wav", "seg", "emb", backend="ort_cpu", step_samples=32000
        )
        assert captured["kwargs"]["step_samples"] == 32000

    def test_ort_cuda_passes_step_samples(self, monkeypatch):
        captured = self._capture_ort(monkeypatch, "run_diarization_ort_cuda")
        run_diarization_dispatched(
            "/tmp/a.wav", "seg", "emb", backend="ort_cuda", step_samples=32000
        )
        assert captured["kwargs"]["step_samples"] == 32000

    def test_ort_cpu_none_omits_kwarg(self, monkeypatch):
        """step_samples=None 不带 kwarg (backend 函数默认 16000 生效, 测试桩兼容)."""
        captured = self._capture_ort(monkeypatch, "run_diarization_ort_cpu")
        run_diarization_dispatched("/tmp/a.wav", "seg", "emb", backend="ort_cpu")
        assert "step_samples" not in captured["kwargs"]

    def _capture_sherpa(self, monkeypatch):
        import src.core.qwen3.diarize as diarize_mod

        captured: dict = {"warnings": [], "calls": 0}

        def fake_run_diarization(audio_path, **kwargs):
            captured["calls"] += 1
            return []

        monkeypatch.setattr(diarize_mod, "run_diarization", fake_run_diarization)

        class _SpyLogger:
            def warning(self, msg, *a, **k):
                captured["warnings"].append(str(msg))

            def info(self, msg, *a, **k):
                pass

            def debug(self, msg, *a, **k):
                pass

        monkeypatch.setattr(diarize_mod, "logger", _SpyLogger())
        return captured

    def test_sherpa_non_default_step_warns_ignored(self, monkeypatch):
        captured = self._capture_sherpa(monkeypatch)
        run_diarization_dispatched(
            "/tmp/a.wav", "seg", "emb", backend="sherpa", step_samples=32000
        )
        assert captured["calls"] == 1
        assert any(
            "QWEN3-DIARIZE-STEP-IGNORED" in w and "32000" in w
            for w in captured["warnings"]
        ), "sherpa 固定 1.0s 步长, 非默认 step_samples 必须打忽略告警 (失败可见性)"

    def test_sherpa_default_step_no_warning(self, monkeypatch):
        captured = self._capture_sherpa(monkeypatch)
        run_diarization_dispatched(
            "/tmp/a.wav", "seg", "emb", backend="sherpa", step_samples=16000
        )
        assert captured["warnings"] == []

    def test_sherpa_none_step_no_warning(self, monkeypatch):
        captured = self._capture_sherpa(monkeypatch)
        run_diarization_dispatched("/tmp/a.wav", "seg", "emb", backend="sherpa")
        assert captured["warnings"] == []


# ==================== 4d. transcribe 内 diarize_step_sec → step_samples ====================


class TestTranscribeDiarizeStepKwargs:
    def test_step_1_no_step_samples_kwarg(self, monkeypatch):
        """默认 1.0 不带 kwarg (保证未声明 **kwargs 的测试桩 100% 兼容)."""
        tx = _make_tx(diarize_step_sec=1.0)
        captured = _run_transcribe_capture_diarize(tx, monkeypatch)
        assert "step_samples" not in captured["diarize_kwargs"]

    def test_step_2_passes_32000(self, monkeypatch):
        tx = _make_tx(diarize_step_sec=2.0)
        captured = _run_transcribe_capture_diarize(tx, monkeypatch)
        assert captured["diarize_kwargs"]["step_samples"] == 32000

    def test_step_half_passes_8000(self, monkeypatch):
        tx = _make_tx(diarize_step_sec=0.5)
        captured = _run_transcribe_capture_diarize(tx, monkeypatch)
        assert captured["diarize_kwargs"]["step_samples"] == 8000


# ==================== 5. cluster_merge 单人短路 + 并发 ====================


class TestClusterMergeSingleSpeakerShortCircuit:
    def test_single_speaker_skips_embedding_extraction(self):
        calls: list = []

        def extractor(audio, s, e):
            calls.append((s, e))
            return np.ones(8, dtype=np.float32)

        segments = [
            {"start": 0.0, "end": 10.0, "speaker": 0, "text": "a"},
            {"start": 10.0, "end": 20.0, "speaker": 0, "text": "b"},
        ]
        audio = np.zeros(16000 * 20, dtype=np.float32)
        out, log = apply_cluster_centroid_merge(segments, extractor, audio)
        assert calls == [], "单人输入不可能合并, 必须短路零 embedding 提取 (真机 5.5s 热点)"
        assert [dict(s) for s in out] == segments
        assert log == []

    def test_empty_input_short_circuits(self):
        calls: list = []

        def extractor(audio, s, e):
            calls.append((s, e))
            return None

        out, log = apply_cluster_centroid_merge([], extractor, np.zeros(16, dtype=np.float32))
        assert calls == [] and out == [] and log == []


class TestBuildCentroidsParallel:
    @staticmethod
    def _segment_groups():
        return {
            "0": [{"start": 0.0, "end": 3.0}, {"start": 4.0, "end": 8.0},
                  {"start": 9.0, "end": 12.0}],
            "1": [{"start": 20.0, "end": 26.0}, {"start": 27.0, "end": 31.0}],
        }

    @staticmethod
    def _deterministic_extractor(calls=None):
        def extractor(audio, s, e):
            if calls is not None:
                calls.append((round(float(s), 3), round(float(e), 3)))
            base = np.full(8, (s + e) / 2.0, dtype=np.float32)
            norm = float(np.linalg.norm(base))
            return base / norm

        return extractor

    def test_parallel_matches_serial_result_and_segment_set(self):
        groups = self._segment_groups()
        audio = np.zeros(16000 * 32, dtype=np.float32)
        serial_calls: list = []
        par_calls: list = []
        serial = build_centroids(
            self._deterministic_extractor(serial_calls), audio, groups, max_workers=1
        )
        parallel = build_centroids(
            self._deterministic_extractor(par_calls), audio, groups, max_workers=4
        )
        assert set(serial) == set(parallel) == {"0", "1"}
        for sp in serial:
            np.testing.assert_allclose(serial[sp], parallel[sp], rtol=1e-6), (
                "并发提取结果必须与串行逐段一致 (按原 (sp, chosen) 顺序归集)"
            )
        assert sorted(serial_calls) == sorted(par_calls), "并发/串行提取的段集合相同"

    def test_parallel_single_segment_stays_serial(self):
        """总段数 <=1 时走串行路径 (并发无收益不建线程池)."""
        calls: list = []
        groups = {"0": [{"start": 0.0, "end": 3.0}]}
        centroids = build_centroids(
            self._deterministic_extractor(calls), np.zeros(16, dtype=np.float32),
            groups, max_workers=4,
        )
        assert len(calls) == 1 and "0" in centroids

    def test_parallel_per_segment_exception_skipped(self):
        """并发下单段异常只跳过该段 (告警), centroid 用剩余段算."""

        def extractor(audio, s, e):
            if float(s) == 20.0:
                raise RuntimeError("embedding backend boom")
            base = np.full(8, (s + e) / 2.0, dtype=np.float32)
            return base / float(np.linalg.norm(base))

        groups = self._segment_groups()
        centroids = build_centroids(
            extractor, np.zeros(16000 * 32, dtype=np.float32), groups, max_workers=3
        )
        assert set(centroids) == {"0", "1"}, "单段失败不得阵亡整层 cluster_merge"
        assert "1" in centroids, "失败段所在 speaker 用剩余段算 centroid"

    def test_all_segments_fail_yields_no_centroid(self):
        def extractor(audio, s, e):
            raise RuntimeError("always fails")

        centroids = build_centroids(
            extractor, np.zeros(16, dtype=np.float32), self._segment_groups(),
            max_workers=4,
        )
        assert centroids == {}

    def test_none_embedding_skipped_same_as_serial(self):
        def extractor(audio, s, e):
            if float(e) - float(s) < 2.0:
                return None  # 过短段返回 None (与 sherpa extractor 契约一致)
            base = np.full(8, 1.0, dtype=np.float32)
            return base / float(np.linalg.norm(base))

        groups = self._segment_groups()
        audio = np.zeros(16000 * 32, dtype=np.float32)
        serial = build_centroids(extractor, audio, groups, max_workers=1)
        parallel = build_centroids(extractor, audio, groups, max_workers=2)
        assert set(serial) == set(parallel)
        for sp in serial:
            np.testing.assert_allclose(serial[sp], parallel[sp], rtol=1e-6)

    def test_apply_passes_max_workers_to_build_centroids(self, monkeypatch):
        captured: dict = {}

        def fake_build_centroids(extractor_fn, audio, by_spk, max_per_speaker=30,
                                 max_workers=1):
            captured["max_workers"] = max_workers
            return {"0": np.ones(4, dtype=np.float32), "1": np.ones(4, dtype=np.float32)}

        monkeypatch.setattr(cluster_merge_mod, "build_centroids", fake_build_centroids)
        segments = [
            {"start": 0.0, "end": 5.0, "speaker": 0, "text": "a"},
            {"start": 10.0, "end": 15.0, "speaker": 1, "text": "b"},
        ]
        apply_cluster_centroid_merge(
            segments, None, np.zeros(16000, dtype=np.float32), max_workers=4
        )
        assert captured["max_workers"] == 4


# ==================== 6. ort_cpu embedding extractor ====================


class TestOrtCpuEmbeddingExtractorFn:
    def _install_fake_session(self, monkeypatch):
        captured: dict = {}

        def fake_get_session(
            model_path, providers=None, intra_threads=0, inter_threads=0,
            enable_cpu_mem_arena=None,
        ):
            captured.update(
                model=model_path, providers=providers,
                intra=intra_threads, inter=inter_threads, arena=enable_cpu_mem_arena,
            )
            return "FAKE-SESSION"

        monkeypatch.setattr(diarize_ort_mod, "_get_titanet_session", fake_get_session)
        return captured

    def _install_fake_compute(self, monkeypatch, fn):
        """fn(seg_audio, session) -> np.ndarray; 同时记录每窗样本长度."""
        calls: list = []

        def wrapper(seg_audio, session):
            calls.append(int(seg_audio.shape[0]))
            return fn(seg_audio, session)

        monkeypatch.setattr(diarize_ort_mod, "compute_titanet_embedding", wrapper)
        return calls

    def test_session_wired_cpu_provider_single_thread(self, monkeypatch):
        captured = self._install_fake_session(monkeypatch)
        diarize_ort_mod.build_ort_cpu_embedding_extractor_fn("/models/titanet.onnx")
        assert captured["model"] == "/models/titanet.onnx"
        assert captured["providers"] == ["CPUExecutionProvider"]
        assert captured["intra"] == 1 and captured["inter"] == 1, (
            "必须复用 diarize 内部 intra=1/inter=1 单段 session key (进程内共享)"
        )
        assert captured["arena"] is False

    def test_short_segment_filtered(self, monkeypatch):
        self._install_fake_session(monkeypatch)
        calls = self._install_fake_compute(
            monkeypatch, lambda seg, sess: np.ones(8, dtype=np.float32)
        )
        fn = diarize_ort_mod.build_ort_cpu_embedding_extractor_fn("/models/titanet.onnx")
        audio = np.zeros(16000 * 2, dtype=np.float32)
        assert fn(audio, 0.0, 0.2) is None, "<0.3s 段必须过滤 (与 sherpa 契约一致)"
        assert calls == [], "过短段不得触发底层推理"

    def test_normal_segment_l2_normalized(self, monkeypatch):
        self._install_fake_session(monkeypatch)
        self._install_fake_compute(
            monkeypatch, lambda seg, sess: np.full(8, 3.0, dtype=np.float32)
        )
        fn = diarize_ort_mod.build_ort_cpu_embedding_extractor_fn("/models/titanet.onnx")
        audio = np.zeros(16000 * 2, dtype=np.float32)
        emb = fn(audio, 0.0, 1.0)
        assert emb is not None
        np.testing.assert_allclose(float(np.linalg.norm(emb)), 1.0, rtol=1e-6)

    def test_over_max_segment_sec_split_into_equal_windows(self, monkeypatch):
        """300s 段按 120s 上限切 3 等宽窗 (每窗 100s), 逐窗 embedding 后平均."""
        self._install_fake_session(monkeypatch)
        calls = self._install_fake_compute(
            monkeypatch, lambda seg, sess: np.full(8, 2.0, dtype=np.float32)
        )
        fn = diarize_ort_mod.build_ort_cpu_embedding_extractor_fn(
            "/models/titanet.onnx", max_segment_sec=120.0
        )
        audio = np.zeros(16000 * 300, dtype=np.float32)
        emb = fn(audio, 0.0, 300.0)
        assert len(calls) == 3, "ceil(300/120)=3 等宽窗"
        for win_samples in calls:
            assert abs(win_samples - 100 * 16000) <= 16000, (
                f"每窗必须 ≈100s (等宽), got {win_samples / 16000:.1f}s"
            )
        np.testing.assert_allclose(float(np.linalg.norm(emb)), 1.0, rtol=1e-6)

    def test_nan_windows_filtered(self, monkeypatch):
        """NaN 窗剔除, centroid 用剩余有效窗平均."""
        self._install_fake_session(monkeypatch)
        window_idx = {"i": 0}

        def fake_compute(seg, sess):
            window_idx["i"] += 1
            if window_idx["i"] == 2:
                return np.full(8, np.nan, dtype=np.float32)
            return np.full(8, 2.0, dtype=np.float32)

        self._install_fake_compute(monkeypatch, fake_compute)
        fn = diarize_ort_mod.build_ort_cpu_embedding_extractor_fn(
            "/models/titanet.onnx", max_segment_sec=100.0
        )
        audio = np.zeros(16000 * 300, dtype=np.float32)
        emb = fn(audio, 0.0, 300.0)
        assert window_idx["i"] == 3
        assert emb is not None and np.all(np.isfinite(emb)), "NaN 窗必须被过滤"

    def test_all_windows_nan_returns_none(self, monkeypatch):
        self._install_fake_session(monkeypatch)

        def fake_compute(seg, sess):
            return np.full(8, np.nan, dtype=np.float32)

        self._install_fake_compute(monkeypatch, fake_compute)
        fn = diarize_ort_mod.build_ort_cpu_embedding_extractor_fn("/models/titanet.onnx")
        audio = np.zeros(16000 * 2, dtype=np.float32)
        assert fn(audio, 0.0, 1.0) is None, "全窗无效必须返回 None (调用方跳过该段)"


# ==================== 7. ort_cpu 自动接线 (extractor / max_workers) ====================


class TestExtractorAutoWiring:
    def test_ort_cpu_backend_switches_to_ort_extractor(self, monkeypatch):
        monkeypatch.setattr(
            "src.core.runtime.detect_runtime",
            lambda: types.SimpleNamespace(recommend_diarize_backend=lambda: "ort_cpu"),
        )
        sentinel = object()
        captured: dict = {}

        monkeypatch.setattr(
            diarize_ort_mod, "build_ort_cpu_embedding_extractor_fn",
            lambda model: captured.update(model=model) or sentinel,
        )
        tx = _make_tx()
        assert tx._ensure_embedding_extractor_fn() is sentinel
        assert captured["model"] == "/models/titanet.onnx", "ort 提取器按 embedding_model 构造"
        assert tx._embedding_extractor_fn is sentinel, "per-worker singleton 缓存复用"

    def test_sherpa_backend_keeps_sherpa_extractor(self, monkeypatch):
        monkeypatch.setattr(
            "src.core.runtime.detect_runtime",
            lambda: types.SimpleNamespace(recommend_diarize_backend=lambda: "sherpa"),
        )
        sentinel = object()
        monkeypatch.setattr(
            qwen3_transcriber_mod, "build_embedding_extractor_fn", lambda cfg: sentinel
        )
        tx = _make_tx()
        assert tx._ensure_embedding_extractor_fn() is sentinel


class TestMergeToTurnsMaxWorkersAutoDetect:
    def _run(self, monkeypatch, *, recommend, num_threads, explicit=None):
        captured: dict = {}

        def fake_apply(turns, extractor_fn, audio_16k, **kwargs):
            captured["max_workers"] = kwargs.get("max_workers")
            return list(turns), []

        # apply_cluster_centroid_merge_to_turns 调用的是 transcriber 模块命名空间的引用
        monkeypatch.setattr(
            qwen3_transcriber_mod, "apply_cluster_centroid_merge", fake_apply
        )
        monkeypatch.setattr(
            qwen3_transcriber_mod, "_load_audio_mono_16k",
            lambda p: (np.zeros(1600, dtype=np.float32), 16000),
        )
        monkeypatch.setattr(
            "src.core.runtime.detect_runtime",
            lambda: types.SimpleNamespace(recommend_diarize_backend=lambda: recommend),
        )
        cfg_like = types.SimpleNamespace(
            cluster_merge_enabled=True,
            num_threads=num_threads,
            cluster_merge_min_main_share=0.03,
            cluster_merge_relabel_threshold=0.55,
            cluster_merge_main_threshold=0.78,
            cluster_merge_dominant_share=0.6,
            cluster_merge_dominant_threshold=0.6,
        )
        turns = [{"speaker": 0, "start": 0.0, "end": 1.0}]
        kwargs = {} if explicit is None else {"max_workers": explicit}
        extractor = lambda *a: None
        if recommend.startswith("ort_"):
            extractor._qwen3_ort_extractor = True
        apply_cluster_centroid_merge_to_turns(
            turns, "/tmp/a.wav", cfg_like, extractor_fn=extractor, **kwargs
        )
        return captured["max_workers"]

    def test_ort_cpu_uses_num_threads_workers(self, monkeypatch):
        assert self._run(monkeypatch, recommend="ort_cpu", num_threads=4) == 4

    def test_ort_cpu_zero_or_negative_threads_clamped_to_1(self, monkeypatch):
        assert self._run(monkeypatch, recommend="ort_cpu", num_threads=0) == 1

    def test_sherpa_stays_serial(self, monkeypatch):
        assert self._run(monkeypatch, recommend="sherpa", num_threads=4) == 1

    def test_explicit_max_workers_wins_without_detect(self, monkeypatch):
        assert self._run(
            monkeypatch, recommend="ort_cpu", num_threads=4, explicit=8
        ) == 8

    def test_disabled_zero_cost_no_detect(self, monkeypatch):
        """cluster_merge_enabled=False 零开销直接返回 (不加载 audio / 不查 runtime)."""
        cfg_like = types.SimpleNamespace(cluster_merge_enabled=False)
        out, log = apply_cluster_centroid_merge_to_turns(
            [{"speaker": 0, "start": 0.0, "end": 1.0}], "/tmp/a.wav", cfg_like
        )
        assert log == [] and len(out) == 1
