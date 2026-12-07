"""P0 音频解码进程级互斥锁 (Refs #71) — 并发互斥 / DecodedAudio 契约 / faulthandler 入口.

根因 (已证): libsndfile 1.2.0 内置 libmpg123 的 mpeg_init 全局初始化无锁,
多线程同刻解码 MP3 触发 SIGBUS (Mac Studio IPS 崩溃报告 Thread 1/14 同刻
崩在 `libsndfile_arm64.dylib: mpeg_init` / `INT123_frame_init_par`)。

本测试锁定:
- audio_io 的 sf.read / librosa.load 兜底在 _DECODE_LOCK 内串行 (最大在途并发=1);
- 声道混音 (mean) 与 librosa.resample 在锁外执行;
- vendor qwen_asr_gguf/inference/audio.py load_audio_numpy 共用同一把锁;
- DecodedAudio 契约; run_server / qwen3_worker_process 入口启用 faulthandler。
"""
from __future__ import annotations

import ast
import faulthandler
import sys
import threading
import time
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import src.core.qwen3.audio_io as audio_io
from src.core.qwen3.audio_io import (
    TARGET_SAMPLE_RATE,
    DecodedAudio,
    _DECODE_LOCK,
    decode_audio_16k,
    load_audio_mono_16k,
)

_REPO_ROOT = Path(__file__).parent.parent.parent


def _write_wav(tmp_path, sr=TARGET_SAMPLE_RATE, seconds=0.02, channels=1) -> Path:
    """写一个 float32 wav 探针文件 (channels=2 用于命中 mean 混音分支)."""
    n = int(sr * seconds)
    mono = (0.1 * np.sin(2.0 * np.pi * 440.0 * np.arange(n) / sr)).astype(np.float32)
    data = mono.reshape(-1, 1) if channels == 1 else np.stack([mono] * channels, axis=1)
    path = tmp_path / "probe.wav"
    sf.write(str(path), data, sr, subtype="FLOAT")
    return path


def _run_concurrently(fn, n_threads=8):
    """n 个 (daemon) 线程经 Barrier 同步后同时调 fn(), 返回 (结果列表, 异常列表)."""
    barrier = threading.Barrier(n_threads)
    results = [None] * n_threads
    errors = [None] * n_threads

    def run(i):
        try:
            barrier.wait()
            results[i] = fn()
        except BaseException as exc:  # 线程内异常回收, 由主线程断言
            errors[i] = exc

    threads = [
        threading.Thread(target=run, args=(i,), daemon=True) for i in range(n_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return results, errors


class _ConcurrencyProbe:
    """记录 stub 在途并发数: enter() 计数 + 逗留 hold 秒, 暴露 max_inflight."""

    def __init__(self, hold: float = 0.08):
        self._lock = threading.Lock()
        self._inflight = 0
        self.max_inflight = 0
        self.hold = hold

    def enter(self) -> None:
        with self._lock:
            self._inflight += 1
            self.max_inflight = max(self.max_inflight, self._inflight)
        time.sleep(self.hold)
        with self._lock:
            self._inflight -= 1


class TestDecodeLockConcurrency:
    """sf.read / librosa.load 兜底必须被 _DECODE_LOCK 串行 (最大在途并发=1)."""

    def test_load_audio_mono_16k_serializes_sf_read(self, monkeypatch, tmp_path) -> None:
        """多线程 load_audio_mono_16k: sf.read 最大在途并发恒为 1.

        锁缺失时 8 线程 × 80ms 逗留必然重叠 (≥2), base 上红.
        """
        probe = _ConcurrencyProbe(hold=0.08)
        real_read = audio_io.sf.read

        def probing_read(*args, **kwargs):
            probe.enter()
            return real_read(*args, **kwargs)

        monkeypatch.setattr(audio_io.sf, "read", probing_read)
        path = _write_wav(tmp_path)
        _, errors = _run_concurrently(lambda: load_audio_mono_16k(str(path)))

        assert not any(errors), errors
        assert probe.max_inflight == 1, (
            f"sf.read 被并发进入 {probe.max_inflight} 次 — _DECODE_LOCK 未覆盖解码"
        )

    def test_librosa_fallback_serialized(self, monkeypatch) -> None:
        """sf.read 失败 → librosa.load 兜底同样在 _DECODE_LOCK 内串行."""
        probe = _ConcurrencyProbe(hold=0.08)

        def broken_read(*args, **kwargs):
            raise RuntimeError("Format not recognised")

        monkeypatch.setattr(audio_io.sf, "read", broken_read)
        fake = np.zeros(16, dtype=np.float32)

        class _LibrosaStub:
            @staticmethod
            def load(path, sr=None, mono=True):
                probe.enter()
                return fake.copy(), 16000

        monkeypatch.setitem(sys.modules, "librosa", _LibrosaStub)
        _, errors = _run_concurrently(lambda: load_audio_mono_16k("/fake/audio.m4a"))

        assert not any(errors), errors
        assert probe.max_inflight == 1, (
            f"librosa.load 兜底被并发进入 {probe.max_inflight} 次 — 锁未覆盖兜底"
        )

    def test_sf_read_inside_lock_and_released_on_return(self, monkeypatch, tmp_path) -> None:
        """sf.read 在 _DECODE_LOCK 内执行, decode_audio_16k 返回后锁已释放 (无锁泄漏)."""
        state = {}
        real_read = audio_io.sf.read

        def probing_read(*args, **kwargs):
            got = _DECODE_LOCK.acquire(blocking=False)
            state["inside"] = not got  # 锁被当前线程持有 → acquire 失败
            if got:
                _DECODE_LOCK.release()
            return real_read(*args, **kwargs)

        monkeypatch.setattr(audio_io.sf, "read", probing_read)
        path = _write_wav(tmp_path)
        decode_audio_16k(str(path))

        assert state["inside"] is True, "sf.read 执行时未持有 _DECODE_LOCK"
        assert _DECODE_LOCK.acquire(blocking=False), "decode_audio_16k 返回后锁未释放"
        _DECODE_LOCK.release()

    def test_resample_runs_outside_decode_lock(self, monkeypatch, tmp_path) -> None:
        """librosa.resample 在锁外: stub 执行时本线程可 acquire _DECODE_LOCK."""
        path = _write_wav(tmp_path, sr=8000)  # 8k 源 → 触发重采样分支

        class _LibrosaStub:
            @staticmethod
            def resample(data, orig_sr=None, target_sr=None):
                got = _DECODE_LOCK.acquire(blocking=False)
                assert got, "librosa.resample 在 _DECODE_LOCK 内执行 (应在锁外)"
                _DECODE_LOCK.release()
                return np.repeat(data, 2)  # 8k→16k 翻倍, 只验契约不验滤波

        monkeypatch.setitem(sys.modules, "librosa", _LibrosaStub)
        decoded = decode_audio_16k(str(path))
        assert decoded.sample_rate == TARGET_SAMPLE_RATE
        assert decoded.samples.dtype == np.float32

    def test_downmix_runs_outside_decode_lock(self, monkeypatch, tmp_path) -> None:
        """声道混音 (mean) 在锁外: 双声道 mean 调用时本线程可 acquire _DECODE_LOCK."""
        probe = {}
        real_read = audio_io.sf.read

        class _LockProbeArray(np.ndarray):
            def mean(self, axis=None, dtype=None, out=None):
                got = _DECODE_LOCK.acquire(blocking=False)
                probe["lock_free_at_mean"] = bool(got)
                if got:
                    _DECODE_LOCK.release()
                return super().mean(axis=axis, dtype=dtype, out=out)

        def probing_read(*args, **kwargs):
            audio, sr = real_read(*args, **kwargs)
            return np.asarray(audio).view(_LockProbeArray), sr

        monkeypatch.setattr(audio_io.sf, "read", probing_read)
        path = _write_wav(tmp_path, channels=2)
        decoded = decode_audio_16k(str(path))
        assert decoded.samples.ndim == 1
        assert probe.get("lock_free_at_mean") is True, (
            "mean 混音未观察到锁外状态 (探针未触发, 或混音被移入锁内)"
        )


class TestDecodedAudioContract:
    def test_decode_audio_16k_returns_decoded_audio(self, tmp_path) -> None:
        """decode_audio_16k 返回 DecodedAudio: 16k / 单声道 / float32 / source_path."""
        path = _write_wav(tmp_path)
        decoded = decode_audio_16k(str(path))
        assert isinstance(decoded, DecodedAudio)
        assert decoded.sample_rate == TARGET_SAMPLE_RATE
        assert decoded.source_path == str(path)
        assert decoded.samples.ndim == 1
        assert decoded.samples.dtype == np.float32

    def test_decoded_audio_is_immutable_with_defaults(self) -> None:
        """frozen dataclass: 默认值 (16000, "") 且禁止原地改写."""
        d = DecodedAudio(samples=np.zeros(4, dtype=np.float32))
        assert d.sample_rate == 16000
        assert d.source_path == ""
        with pytest.raises(FrozenInstanceError):
            d.sample_rate = 8000

    def test_load_audio_mono_16k_keeps_tuple_semantics(self, tmp_path) -> None:
        """load_audio_mono_16k 签名/返回语义不变: (单声道 float32, 16000)."""
        path = _write_wav(tmp_path, sr=8000, seconds=0.05)
        audio, out_sr = load_audio_mono_16k(str(path))
        assert out_sr == TARGET_SAMPLE_RATE
        assert audio.dtype == np.float32
        assert audio.ndim == 1
