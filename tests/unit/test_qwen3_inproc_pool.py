"""Qwen3InProcPool — 单进程内 N 个 transcriber 实例 + asyncio.gather 并发池.

设计动机 (docs/开发/gpu加速/2026-05-23-CUDA并发突破.md):
- multi-process pool 在 CUDA + ort_cuda backend 上撞 CUDNN cross-process race
- 单进程内多 llama_context + 多 ORT InferenceSession 共享同一 cuda context, race-free
- 接口与 Qwen3PoolTranscriber 鸭子兼容 (async transcribe, initialize, dispatch)

测试覆盖:
1. 构造: pool_size + transcriber_factory 注入 (DI 便于测试)
2. initialize: 构造 N 个 tx, 调每个 tx.initialize()
3. transcribe: 单调用走第一个可用的 tx
4. 并发 = pool_size: N 个 task 分发到 N 个 tx, 各被调一次
5. 并发 > pool_size: 起 3 个 task in pool_size=2, 第 3 个等到前一个完成才 acquire
6. tx 用完回 pool 可复用
7. tx.transcribe 抛错时 tx 仍回 pool (不漏 slot)
8. 未 initialize 时 transcribe 自动 lazy init
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.models.schemas import TranscriptionResult, TranscriptionSegment


def _fake_json_result(task_id: str = "t"):
    tres = TranscriptionResult(
        task_id=task_id,
        file_name="a.wav",
        file_hash="h",
        duration=1.0,
        segments=[
            TranscriptionSegment(start_time=0.0, end_time=1.0, text="hi", speaker="Speaker1")
        ],
        speakers=["Speaker1"],
        processing_time=0.1,
    )
    return (tres, {"asr_text": "hi", "engine": "qwen3"})


def _make_tx_mock(tx_id: int = 0, sleep_sec: float = 0.0) -> MagicMock:
    """Mock Qwen3DiarizeTranscriber: initialize 是 noop, transcribe 返回 fake json.

    若 sleep_sec > 0, transcribe 内 await asyncio.sleep 让并发可观察.
    在 mock 上挂 tx_id 字段便于 assert 分发到了哪个 tx.
    """
    tx = MagicMock()
    tx.tx_id = tx_id
    tx.initialize = AsyncMock(return_value=None)

    async def _transcribe(audio_path, task_id, progress_callback=None, output_format="json", options=None):
        if sleep_sec > 0:
            await asyncio.sleep(sleep_sec)
        return _fake_json_result(task_id)

    tx.transcribe = AsyncMock(side_effect=_transcribe)
    return tx


# ==================== 构造 ====================


class TestConstructor:
    def test_pool_size_stored(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        pool = Qwen3InProcPool(pool_size=3, transcriber_factory=lambda: _make_tx_mock())
        assert pool.pool_size == 3

    def test_transcriber_factory_injected(self):
        """DI: 测试用 mock factory, 不实际加载模型"""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        factory_calls = []

        def factory():
            factory_calls.append(1)
            return _make_tx_mock()

        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=factory)
        # 构造时 factory 还不调用 — lazy 在 initialize 内
        assert len(factory_calls) == 0


# ==================== Initialize ====================


class TestInitialize:
    async def test_initialize_builds_pool_size_transcribers(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        built = []

        def factory():
            tx = _make_tx_mock(tx_id=len(built))
            built.append(tx)
            return tx

        pool = Qwen3InProcPool(pool_size=3, transcriber_factory=factory)
        await pool.initialize()

        assert len(built) == 3
        # 每个 tx 都被 initialize 一次
        for tx in built:
            tx.initialize.assert_awaited_once()

    async def test_initialize_is_idempotent(self):
        """重复 initialize 不应重复构造 tx (省去重复 model load)"""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        built = []

        def factory():
            tx = _make_tx_mock(tx_id=len(built))
            built.append(tx)
            return tx

        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=factory)
        await pool.initialize()
        await pool.initialize()  # 第二次调用
        assert len(built) == 2  # 仍然只 2 个, 不是 4


# ==================== Transcribe 基础 ====================


class TestTranscribeBasics:
    async def test_single_transcribe_routes_to_first_tx(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        tx = _make_tx_mock(tx_id=0)
        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)
        await pool.initialize()

        result, raw = await pool.transcribe("a.wav", "t1")
        assert result.task_id == "t1"
        tx.transcribe.assert_awaited_once()

    async def test_lazy_initialize_on_first_transcribe(self):
        """未先 initialize 直接 transcribe, pool 自动 init"""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        tx = _make_tx_mock(tx_id=0)
        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)
        # 没调 initialize, 直接 transcribe
        result, _ = await pool.transcribe("a.wav", "t1")
        assert result.task_id == "t1"
        tx.initialize.assert_awaited_once()

    async def test_tx_returned_to_pool_after_use(self):
        """单 tx pool 跑 2 个串行 task, 同一 tx 被调 2 次"""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        tx = _make_tx_mock(tx_id=0)
        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)
        await pool.initialize()

        await pool.transcribe("a.wav", "t1")
        await pool.transcribe("b.wav", "t2")
        assert tx.transcribe.await_count == 2


# ==================== 并发分发 ====================


class TestConcurrentDispatch:
    async def test_two_concurrent_tasks_dispatched_to_separate_tx(self):
        """pool_size=2, 同时起 2 个 task, 各分发到不同 tx, 事件证明真并发"""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        built = []
        entered: list[tuple[int, str]] = []
        inflight = 0
        max_inflight = 0
        both_entered = asyncio.Event()

        def factory():
            tx_id = len(built)
            tx = MagicMock()
            tx.tx_id = tx_id
            tx.initialize = AsyncMock(return_value=None)

            async def _transcribe(audio_path, task_id, progress_callback=None, output_format="json", options=None):
                nonlocal inflight, max_inflight
                inflight += 1
                max_inflight = max(max_inflight, inflight)
                entered.append((tx_id, task_id))
                if inflight == 2:
                    both_entered.set()
                try:
                    await asyncio.wait_for(both_entered.wait(), timeout=2.0)
                    return _fake_json_result(task_id)
                finally:
                    inflight -= 1

            tx.transcribe = AsyncMock(side_effect=_transcribe)
            built.append(tx)
            return tx

        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=factory)
        await pool.initialize()

        try:
            results = await asyncio.gather(
                pool.transcribe("a.wav", "t1"),
                pool.transcribe("b.wav", "t2"),
            )
        finally:
            both_entered.set()

        assert len(results) == 2
        assert max_inflight == 2
        assert {tx_id for tx_id, _ in entered} == {0, 1}
        # 两个 tx 各被调一次 (任一 task 不会 acquire 同一个 tx)
        for tx in built:
            tx.transcribe.assert_awaited_once()

    async def test_overflow_task_queues_until_slot_available(self):
        """pool_size=2 + 3 并发 task: 第 3 个等到前 2 个之一完成后才进入."""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        built = []
        entered_order: list[str] = []
        finished_order: list[str] = []
        inflight = 0
        max_inflight = 0
        first_two_entered = asyncio.Event()
        release_first_wave = asyncio.Event()
        third_entered = asyncio.Event()
        finished_before_third = 0

        def factory():
            tx_id = len(built)
            tx = MagicMock()
            tx.tx_id = tx_id
            tx.initialize = AsyncMock(return_value=None)

            async def _transcribe(audio_path, task_id, progress_callback=None, output_format="json", options=None):
                nonlocal inflight, max_inflight, finished_before_third
                inflight += 1
                max_inflight = max(max_inflight, inflight)
                entered_order.append(task_id)
                is_first_wave = len(entered_order) <= 2
                if is_first_wave and inflight == 2:
                    first_two_entered.set()
                elif not is_first_wave:
                    finished_before_third = len(finished_order)
                    third_entered.set()
                try:
                    if is_first_wave:
                        await asyncio.wait_for(release_first_wave.wait(), timeout=2.0)
                    return _fake_json_result(task_id)
                finally:
                    inflight -= 1
                    finished_order.append(task_id)

            tx.transcribe = AsyncMock(side_effect=_transcribe)
            built.append(tx)
            return tx

        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=factory)
        await pool.initialize()

        tasks = [
            asyncio.create_task(pool.transcribe(f"{tid}.wav", tid))
            for tid in ("t1", "t2", "t3")
        ]
        try:
            await asyncio.wait_for(first_two_entered.wait(), timeout=2.0)
            await asyncio.sleep(0)
            assert not third_entered.is_set(), "前 2 个占满 slot 时第 3 个不应进入"
            assert len(entered_order) == 2
            assert max_inflight == 2
            release_first_wave.set()
            await asyncio.gather(*tasks)
        finally:
            release_first_wave.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        assert third_entered.is_set()
        assert len(entered_order) == 3
        assert max_inflight == 2, f"并发数不得超过 pool_size=2, got {max_inflight}"
        assert finished_before_third >= 1, "第 3 个任务必须在至少一个先行任务完成后才进入"


# ==================== 异常 / 边界 ====================


class TestErrorHandling:
    async def test_tx_returned_to_pool_when_transcribe_raises(self):
        """transcribe 抛错时 tx 必须回 pool, 否则后续 task 无法 acquire (slot 漏掉)"""
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        # tx[0] 抛错, tx[1] 正常
        tx_failing = _make_tx_mock(tx_id=0)
        tx_failing.transcribe = AsyncMock(side_effect=RuntimeError("boom"))
        tx_ok = _make_tx_mock(tx_id=1)

        txs_iter = iter([tx_failing, tx_ok])
        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=lambda: next(txs_iter))
        await pool.initialize()

        # 第一个 task 抛错
        with pytest.raises(RuntimeError, match="boom"):
            await pool.transcribe("a.wav", "t1")

        # 第二个 task 仍能跑 (pool 没漏 slot)
        result, _ = await pool.transcribe("b.wav", "t2")
        assert result.task_id == "t2"


# ==================== 共享音频格式准备 (audio_prep) 集成 (Card A1) ====================


def _md5_of(path) -> str:
    import hashlib

    return hashlib.md5(Path(path).read_bytes()).hexdigest()


class TestAudioPrepIntegration:
    """Qwen3InProcPool.transcribe 必须走 async_prepare_qwen3_audio_input:
    非支持格式转码喂模型, 结果 file_name/file_hash 回填原始上传文件, 临时 wav 即时清理."""

    async def test_m4a_converted_and_identity_restored(self, tmp_path):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        original = tmp_path / "episode.m4a"
        original.write_bytes(b"EPISODE BYTES")
        captured = {}
        tx = MagicMock()
        tx.initialize = AsyncMock(return_value=None)

        async def _transcribe(audio_path, task_id, progress_callback=None, output_format="json", options=None):
            captured["path"] = audio_path
            return _fake_json_result(task_id)

        tx.transcribe = AsyncMock(side_effect=_transcribe)
        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)

        def fake_convert(inp, output_path=None):
            Path(output_path).write_bytes(b"WAV DATA")
            return output_path

        with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
            result, _raw = await pool.transcribe(str(original), "t-m4a")

        assert captured["path"].endswith(".converted.wav"), "模型输入应是转码后的临时 wav"
        assert result.file_name == "episode.m4a", "file_name 应回填原始上传文件名"
        assert result.file_hash == _md5_of(original), "file_hash 应回填原始上传字节 hash"
        assert not list(tmp_path.glob("*.converted.wav")), "transcribe 返回后临时 wav 已清理"

    async def test_wav_passthrough_does_not_convert(self, tmp_path):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        wav = tmp_path / "a.wav"
        wav.write_bytes(b"WAV")
        tx = MagicMock()
        tx.initialize = AsyncMock(return_value=None)

        async def _transcribe(audio_path, task_id, progress_callback=None, output_format="json", options=None):
            return _fake_json_result(task_id)

        tx.transcribe = AsyncMock(side_effect=_transcribe)
        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)

        with patch("src.utils.file_utils.convert_to_wav") as mock_conv:
            result, _raw = await pool.transcribe(str(wav), "t-wav")
        mock_conv.assert_not_called()
        assert result.file_hash == "h", "未转码时 file_hash 保持模型计算值"


# ==================== cleanup 生命周期 (Card A1) ====================


class _TxCleanup:
    """带 async cleanup 的 fake tx."""

    def __init__(self):
        self.cleaned = 0

    async def initialize(self):
        return None

    async def cleanup(self):
        self.cleaned += 1


class _TxSyncCleanup:
    """带同步 cleanup 的 fake tx."""

    def __init__(self):
        self.cleaned = 0

    async def initialize(self):
        return None

    def cleanup(self):
        self.cleaned += 1


class _TxNoCleanup:
    """无 cleanup 属性的 fake tx (当前 Qwen3DiarizeTranscriber 形态)."""

    async def initialize(self):
        return None


class _TxCleanupBoom:
    """cleanup 抛 RuntimeError 的 fake tx。"""

    def __init__(self):
        self.cleaned = 0

    async def initialize(self):
        return None

    async def cleanup(self):
        self.cleaned += 1
        raise RuntimeError("tx cleanup boom")


class TestPoolCleanup:
    async def test_cleanup_awaits_tx_cleanup_and_clears_pool(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        txs = [_TxCleanup(), _TxCleanup()]
        txs_iter = iter(txs)
        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=lambda: next(txs_iter))
        await pool.initialize()
        await pool.cleanup()
        assert all(t.cleaned == 1 for t in txs)
        assert pool._txs == []
        assert pool._initialized is False

    async def test_cleanup_is_idempotent(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        txs = [_TxCleanup()]
        txs_iter = iter(txs)
        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: next(txs_iter))
        await pool.initialize()
        await pool.cleanup()
        await pool.cleanup()  # 第二次 no-op
        assert txs[0].cleaned == 1

    async def test_cleanup_supports_sync_and_missing_tx_cleanup(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        sync_tx = _TxSyncCleanup()
        plain_tx = _TxNoCleanup()
        txs_iter = iter([sync_tx, plain_tx])
        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=lambda: next(txs_iter))
        await pool.initialize()
        await pool.cleanup()
        assert sync_tx.cleaned == 1

    async def test_cleanup_before_initialize_is_noop(self):
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: MagicMock())
        await pool.cleanup()  # 未 init 也不得抛错

    async def test_cleanup_continues_when_one_tx_raises_and_resets(self):
        """单个 tx.cleanup 抛错不得跳过其余 tx，且池状态仍要重置并可再次 initialize。"""
        from io import StringIO

        from loguru import logger

        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        boom = _TxCleanupBoom()
        second = _TxCleanup()
        produced = []

        def factory():
            if not produced:
                produced.append(boom)
                return boom
            if len(produced) == 1:
                produced.append(second)
                return second
            tx = _TxCleanup()
            produced.append(tx)
            return tx

        pool = Qwen3InProcPool(pool_size=2, transcriber_factory=factory)
        await pool.initialize()
        sink = StringIO()
        handler_id = logger.add(sink, level="WARNING")
        try:
            await pool.cleanup()
        finally:
            logger.remove(handler_id)
        text = sink.getvalue()
        assert boom.cleaned == 1
        assert second.cleaned == 1, "第 1 个 tx 抛错后第 2 个 cleanup 仍必须被调用"
        assert "QWEN3-INPROC-POOL-TX-CLEANUP-FAILED" in text
        assert "idx=0" in text
        assert "tx cleanup boom" in text
        assert pool._txs == []
        assert pool._initialized is False
        await pool.initialize()
        assert pool._initialized is True
        assert len(pool._txs) == 2
        assert all(tx is not boom and tx is not second for tx in pool._txs)


# ==================== Card A2: MLX 配置透传 + 内存遥测 ====================


class TestDefaultFactoryMlxPassthrough:
    def test_default_factory_passes_mlx_fields(self, monkeypatch):
        """_default_transcriber_factory 必须透传 5 个 MLX 配置字段 (与单例工厂映射一致)."""
        from src.core import qwen3_inproc_pool as mod
        from src.core.config import config

        captured = {}

        class _FakeTx:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        # factory 函数内 from src.core.qwen3_transcriber import ..., 故 patch 源模块
        import src.core.qwen3_transcriber as tx_mod

        monkeypatch.setattr(tx_mod, "Qwen3DiarizeTranscriber", _FakeTx)
        mod._default_transcriber_factory()
        assert captured["asr_backend"] == config.qwen3.asr_backend == "gguf"
        assert captured["mlx_model_id"] == "Qwen/Qwen3-ASR-1.7B"
        assert captured["mlx_quant_bits"] == 4
        assert captured["mlx_batch_size"] == 16
        assert captured["mlx_chunk_sec"] == 30.0


    @pytest.mark.asyncio
    async def test_default_pool_builds_two_instances_distinct_from_the_singleton(self, monkeypatch):
        from src.core import qwen3_transcriber as tx_mod
        from src.core.config import config
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        monkeypatch.setattr(tx_mod, "_qwen3_singleton", None)
        monkeypatch.setattr(tx_mod.Qwen3DiarizeTranscriber, "initialize", AsyncMock())
        monkeypatch.setattr(config.qwen3, "diarize_step_sec", 2.0)
        pool = Qwen3InProcPool(2)
        await pool.initialize()
        singleton = tx_mod.get_qwen3_transcriber()
        first, second = pool._txs
        assert len({id(singleton), id(first), id(second)}) == 3
        assert tx_mod.get_qwen3_transcriber() is singleton
        assert first.diarize_step_sec == second.diarize_step_sec == singleton.diarize_step_sec == 2.0


class TestMlxMemoryTelemetry:
    @pytest.mark.asyncio
    async def test_mlx_backend_logs_memory_telemetry(self, monkeypatch, tmp_path):
        """asr_backend=mlx 的 tx 每次调度记一条内存遥测 (RSS + get_mlx_memory_stats)."""
        from src.core import qwen3_inproc_pool as mod

        messages: list[str] = []

        class _SpyLogger:
            def info(self, msg, *a, **k):
                messages.append(str(msg))

            def warning(self, *a, **k):
                pass

        monkeypatch.setattr(mod, "logger", _SpyLogger())
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        monkeypatch.setattr(
            asr_mlx_mod, "get_mlx_memory_stats",
            lambda: {"active_mb": 1.0, "cache_mb": 2.0},
        )
        tx = _make_tx_mock()
        tx.asr_backend = "mlx"
        pool = mod.Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)
        await pool.transcribe(audio_path=str(tmp_path / "a.wav"), task_id="t-tel")
        assert any("mlx 内存遥测" in m for m in messages), messages
        assert any("metal_active=1.0MB" in m for m in messages)

    @pytest.mark.asyncio
    async def test_gguf_backend_skips_telemetry(self, monkeypatch, tmp_path):
        """gguf tx 零遥测开销 (零额外日志)."""
        from src.core import qwen3_inproc_pool as mod

        messages: list[str] = []

        class _SpyLogger:
            def info(self, msg, *a, **k):
                messages.append(str(msg))

            def warning(self, *a, **k):
                pass

        monkeypatch.setattr(mod, "logger", _SpyLogger())
        tx = _make_tx_mock()  # 默认无 asr_backend 属性 → getattr 兜底 gguf
        pool = mod.Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)
        await pool.transcribe(audio_path=str(tmp_path / "a.wav"), task_id="t")
        assert not any("内存遥测" in m for m in messages), messages


# ==================== Card A2 E2E: .m4a → 池 → MLX 路由 → 并行 ASR+Diarize → 缓存隔离 ====================

import shutil as _shutil
import subprocess as _subprocess

_HAS_FFMPEG = _shutil.which("ffmpeg") is not None


def _make_m4a(path, seconds=1.0):
    """真实 .m4a (ffmpeg sine + aac) — 走 async_prepare_qwen3_audio_input 转码路径."""
    _subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:a", "aac", str(path)],
        check=True, capture_output=True,
    )
    return str(path)


@pytest.mark.skipif(not _HAS_FFMPEG, reason="需要 ffmpeg 生成 .m4a 测试数据")
class TestMlxEndToEndChain:
    """卡面 E2E-Assertion: Qwen3InProcPool + mock MlxASREngine 全链路单测.

    真实 .m4a 经 async_prepare_qwen3_audio_input 转码 → Qwen3DiarizeTranscriber
    (asr_backend="mlx") 批处理 ASR + Diarize 并行 → 后处理 → 标准 TranscriptionResult
    与 raw_result["asr_backend"]=="mlx" → DatabaseManager +run:mlx-* 隔离缓存。
    """

    @pytest.fixture
    def mlx_chain(self, monkeypatch, tmp_path):
        from src.core.config import config
        from src.core.qwen3.asr import ASRChunkItem, ASRResult
        from src.core.qwen3_transcriber import Qwen3DiarizeTranscriber

        # 6s 音频: 每说话人 3s > spurious_min_total (2s), 不被假说话人过滤吞掉
        m4a = _make_m4a(tmp_path / "clip.m4a", seconds=6.0)

        fake_engine = types.SimpleNamespace(model_id="Qwen/Qwen3-ASR-1.7B")

        def fake_run_asr_mlx(audio_file, engine, language="Chinese",
                             temperature=0.4, context=None, audio=None):
            assert engine is fake_engine, "ASR 必须拿到 build_mlx_engine 产物"
            assert audio is not None and len(audio) > 0, "顶层单次解码数组必须注入 MLX ASR"
            return ASRResult(
                text="你好你好我是说话人一我是说话人二", items=[],
                chunks=[
                    ASRChunkItem(text="你好你好我是说话人一", start=0.0, end=3.0, index=0),
                    ASRChunkItem(text="我是说话人二", start=3.0, end=6.0, index=1),
                ],
                duration=6.0, elapsed=0.1, rtf=0.1, peak_rss_mb=100.0, rss_delta_mb=5.0,
                backend="mlx", model_id="Qwen/Qwen3-ASR-1.7B",
                model_revision="abc123def456", metadata={"decode_mode": "greedy"},
            )

        turns = [
            {"start": 0.0, "end": 3.0, "speaker": 0},
            {"start": 3.0, "end": 6.0, "speaker": 1},
        ]

        import src.core.qwen3_transcriber as tx_mod
        import src.core.qwen3.asr_mlx as asr_mlx_mod

        monkeypatch.setattr(tx_mod, "build_mlx_engine", lambda **kwargs: fake_engine)
        monkeypatch.setattr(tx_mod, "run_asr_mlx", fake_run_asr_mlx)
        monkeypatch.setattr(
            tx_mod, "run_diarization_dispatched", lambda *a, **k: turns
        )
        monkeypatch.setattr(config.qwen3, "asr_backend", "mlx")
        # R2 成对不变式: MLX 配方必须绑定确定 revision (Linux 无 HF 缓存 → 真实探测为 None)
        monkeypatch.setattr(
            asr_mlx_mod, "resolve_cached_mlx_revision", lambda mid: "abc123def456",
        )
        # Linux 无 mlx: 池遥测函数按消费面 patch (真机 A3 验收真值)
        monkeypatch.setattr(
            asr_mlx_mod, "get_mlx_memory_stats",
            lambda: {"active_mb": 1.0, "cache_mb": 2.0},
        )

        tx = Qwen3DiarizeTranscriber(
            asr_model_dir="/fake/asr", segmentation_model="/fake/seg.onnx",
            embedding_model="/fake/emb.onnx",
            asr_backend="mlx", mlx_model_id="Qwen/Qwen3-ASR-1.7B",
            silence_align_enabled=False,  # 真实 ffmpeg silencedetect 慢且与本卡无关
            cluster_merge_enabled=False,
        )
        from src.core.qwen3_inproc_pool import Qwen3InProcPool

        pool = Qwen3InProcPool(pool_size=1, transcriber_factory=lambda: tx)
        return pool, m4a, tx_mod

    @pytest.mark.asyncio
    async def test_full_chain_json_result_and_raw_backend(self, mlx_chain):
        pool, m4a, tx_mod = mlx_chain
        result, raw = await pool.transcribe(audio_path=m4a, task_id="t-e2e")
        assert isinstance(result, TranscriptionResult)
        assert result.file_name == "clip.m4a", "结果身份必须指向原始上传文件 (非 .converted.wav)"
        assert raw["asr_backend"] == "mlx"
        assert raw["asr_model_id"] == "Qwen/Qwen3-ASR-1.7B"
        assert raw["asr_model_revision"] == "abc123def456"
        assert raw["engine"] == "qwen3"
        assert len(result.segments) == 2
        assert result.speakers == ["Speaker1", "Speaker2"]
        assert all(seg.speaker for seg in result.segments)
        # .m4a 走了转码路径: 池 transcribe 后无残留临时 wav (cleanup 幂等)
        import glob as _glob

        leftovers = _glob.glob(m4a.replace(".m4a", "*.converted.wav"))
        assert leftovers == [], f"转码临时文件必须被清理: {leftovers}"

    @pytest.mark.asyncio
    async def test_full_chain_cache_isolation(self, mlx_chain, tmp_path, monkeypatch):
        """链路产出经 cache_params_for 折维后写入 +run:mlx-* 行, 裸查询隔离."""
        pool, m4a, tx_mod = mlx_chain
        from src.core.config import config
        from src.core.database import DatabaseManager, cache_params_for
        from src.models.schemas import TranscribeOptions, TranscriptionTask

        result, raw = await pool.transcribe(audio_path=m4a, task_id="t-cache")

        task = TranscriptionTask(
            task_id="t-cache", file_name="clip.m4a", file_path=m4a,
            file_size=1, file_hash=result.file_hash, engine="qwen3",
            options=TranscribeOptions(), output_format="json",
        )
        cache_engine = cache_params_for(task)
        assert re.fullmatch(r"qwen3\+run:mlx-[0-9a-f]{12}", cache_engine), cache_engine

        monkeypatch.setenv("FUNASR_DATA_DIR", str(tmp_path / "data"))
        db = DatabaseManager(db_path=str(tmp_path / "e2e.db"))
        await db.init_db()
        await db.save_result(result, raw_result=raw, engine=cache_engine)

        hit = await db.get_cached_result(
            result.file_hash, "json", engine=cache_params_for(task),
            options=TranscribeOptions(),
        )
        assert hit is not None, "+run:mlx 配方精确命中"
        assert hit.file_hash == result.file_hash

        bare = await db.get_cached_result(
            result.file_hash, "json", engine="qwen3",
            options=TranscribeOptions(),
        )
        assert bare is None, "裸 qwen3 不得跨配方命中 MLX 行"
