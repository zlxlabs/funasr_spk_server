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
import importlib
import importlib.machinery
import sys
import threading
import types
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


def _import_vendor_audio():
    """导入 vendor audio.py, 但绕过其重型包 __init__ (llama 原生库初始化).

    inference/__init__ 顶层执行 llama ctypes init, 单测环境无 bin/libggml.so
    会直接炸; 注册一个带 logger 属性的包模块替代 __init__ 执行 (真实 __init__
    的 logger 同样来自 `from .. import logger`), audio.py 本体仍真实加载。
    用 importlib.import_module 而非 `import x.y.z as v` 语句: 后者的 IMPORT_FROM
    属性链要求中间包属性已绑定, 而 stub 令 inference 提前入 sys.modules 后,
    qwen_asr_gguf 永不执行、vendor 上无该属性, 会误报 ImportError。
    """
    pkg_name = "src.core.vendor.qwen_asr_gguf.inference"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(_REPO_ROOT / "src/core/vendor/qwen_asr_gguf/inference")]
        pkg.__spec__ = importlib.machinery.ModuleSpec(pkg_name, None, is_package=True)
        pkg.__spec__.submodule_search_locations = pkg.__path__
        from src.core.vendor import logger as vendor_logger

        pkg.logger = vendor_logger
        sys.modules[pkg_name] = pkg
    return importlib.import_module("src.core.vendor.qwen_asr_gguf.inference.audio")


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


class _RecordingLock:
    """委托同一底层真实锁，在 nonblocking acquire 失败 (真实争用) 时发事件."""

    def __init__(
        self,
        lock: threading.Lock,
        contended: threading.Event,
        gate: threading.Event | None = None,
    ):
        self._lock = lock
        self._contended = contended
        self._gate = gate
        self.acquire_calls = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        self.acquire_calls += 1
        if blocking and timeout == -1:
            if self._lock.acquire(blocking=False):
                return True
            self._contended.set()
            if self._gate is not None:
                self._gate.set()
            return self._lock.acquire()
        if timeout == -1:
            got = self._lock.acquire(blocking=blocking)
        else:
            got = self._lock.acquire(blocking=blocking, timeout=timeout)
        if not got:
            self._contended.set()
            if self._gate is not None:
                self._gate.set()
        return got

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        self.acquire()
        return True

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class _ConcurrencyProbe:
    """记录单个解码边界的在途并发数: 首个进入者置 entered 并在独立 gate 上等争用/重叠."""

    def __init__(
        self,
        gate: threading.Event | None = None,
        entered: threading.Event | None = None,
        timeout: float = 5.0,
    ):
        self._lock = threading.Lock()
        self._inflight = 0
        self.max_inflight = 0
        self._first_entered = False
        self._gate = gate
        self._entered = entered
        self._timeout = timeout

    def enter(self) -> None:
        with self._lock:
            self._inflight += 1
            self.max_inflight = max(self.max_inflight, self._inflight)
            overlap = self._inflight >= 2
            should_wait = not self._first_entered and self._gate is not None
            if should_wait:
                self._first_entered = True
        if overlap and self._gate is not None:
            # 无锁路径出现并发重叠时立即唤醒首个线程，避免退化为 timeout 等待
            self._gate.set()
        try:
            if should_wait:
                if self._entered is not None:
                    self._entered.set()
                self._gate.wait(timeout=self._timeout)
        finally:
            with self._lock:
                self._inflight -= 1


def _run_boundary_contention(fn, n_contenders: int = 7):
    """先让首个线程停在目标解码边界，再单起第 2 个线程触发纯净争用/重叠，避免其余线程在其它边界互撞提前开闸."""
    def _launch(entered: threading.Event, gate: threading.Event):
        errors: list[BaseException | None] = [None] * (1 + n_contenders)

        def run_one(idx: int) -> None:
            try:
                fn()
            except BaseException as exc:  # 线程内异常回收, 由主线程断言
                errors[idx] = exc

        first = threading.Thread(target=run_one, args=(0,), daemon=True)
        contenders = [
            threading.Thread(target=run_one, args=(i + 1,), daemon=True)
            for i in range(n_contenders)
        ]
        try:
            first.start()
            assert entered.wait(timeout=5.0), "首个线程未进入目标解码边界"
            if contenders:
                # 先只启动 1 个争用者，确保只有它能与 first 在目标边界发生锁争用或并发重叠
                contenders[0].start()
                assert gate.wait(timeout=5.0), "第 2 个线程既未触发锁争用也未与首个线程重叠"
                for t in contenders[1:]:
                    t.start()
            first.join(10)
            for t in contenders:
                t.join(10)
        finally:
            gate.set()
            first.join(5)
            for t in contenders:
                t.join(5)
        return errors

    return _launch


class TestDecodeLockConcurrency:
    """sf.read / librosa.load 兜底必须被 _DECODE_LOCK 串行 (最大在途并发=1)."""

    def test_load_audio_mono_16k_serializes_sf_read(self, monkeypatch, tmp_path) -> None:
        """多线程 load_audio_mono_16k: sf.read 最大在途并发恒为 1.

        锁缺失时多线程在边界探针窗口内必然重叠 (≥2), base 上红.
        """
        contended = threading.Event()
        gate = threading.Event()
        probe = _ConcurrencyProbe(gate=gate)
        monkeypatch.setattr(
            audio_io, "_DECODE_LOCK", _RecordingLock(audio_io._DECODE_LOCK, contended, gate)
        )
        real_read = audio_io.sf.read

        def probing_read(*args, **kwargs):
            probe.enter()
            return real_read(*args, **kwargs)

        monkeypatch.setattr(audio_io.sf, "read", probing_read)
        path = _write_wav(tmp_path)
        try:
            _, errors = _run_concurrently(lambda: load_audio_mono_16k(str(path)))
        finally:
            gate.set()

        assert not any(errors), errors
        assert probe.max_inflight == 1, (
            f"sf.read 被并发进入 {probe.max_inflight} 次 — _DECODE_LOCK 未覆盖解码"
        )
        assert contended.is_set(), "未观察到 _DECODE_LOCK 真实争用"

    def test_librosa_fallback_serialized(self, monkeypatch) -> None:
        """sf.read 失败 → librosa.load 兜底同样在 _DECODE_LOCK 内串行."""
        contended = threading.Event()
        gate = threading.Event()
        probe = _ConcurrencyProbe(gate=gate)
        monkeypatch.setattr(
            audio_io, "_DECODE_LOCK", _RecordingLock(audio_io._DECODE_LOCK, contended, gate)
        )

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
        try:
            _, errors = _run_concurrently(lambda: load_audio_mono_16k("/fake/audio.m4a"))
        finally:
            gate.set()

        assert not any(errors), errors
        assert probe.max_inflight == 1, (
            f"librosa.load 兜底被并发进入 {probe.max_inflight} 次 — 锁未覆盖兜底"
        )
        assert contended.is_set(), "未观察到 _DECODE_LOCK 真实争用"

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


class TestVendorLoadAudioNumpyLock:
    """vendor load_audio_numpy 的 sf.info/sf.read 共用 audio_io._DECODE_LOCK."""

    def test_vendor_shares_audio_io_decode_lock(self) -> None:
        """vendor 模块的解码锁必须就是 audio_io._DECODE_LOCK (同一进程一把锁)."""
        vendor_audio = _import_vendor_audio()

        assert vendor_audio._DECODE_LOCK is audio_io._DECODE_LOCK

    def test_vendor_load_audio_numpy_serializes_libsndfile(
        self, monkeypatch, tmp_path
    ) -> None:
        """多线程 vendor load_audio_numpy: sf.info 与 sf.read 各自独立边界窗口, 并发恒为 1."""
        vendor_audio = _import_vendor_audio()
        real_lock = vendor_audio._DECODE_LOCK
        real_info, real_read = audio_io.sf.info, audio_io.sf.read
        path = _write_wav(tmp_path)

        # 为 sf.info 与 sf.read 分别创建全新的 Event/gate 与探针，防止首次争用提前打开后续边界窗口
        for boundary in ("sf.info", "sf.read"):
            entered = threading.Event()
            contended = threading.Event()
            gate = threading.Event()
            probe = _ConcurrencyProbe(gate=gate, entered=entered)
            monkeypatch.setattr(
                vendor_audio,
                "_DECODE_LOCK",
                _RecordingLock(real_lock, contended, gate),
            )

            if boundary == "sf.info":
                def probing_info(*args, _p=probe, **kwargs):
                    _p.enter()
                    return real_info(*args, **kwargs)

                monkeypatch.setattr(audio_io.sf, "info", probing_info)
                monkeypatch.setattr(audio_io.sf, "read", real_read)
            else:
                def probing_read(*args, _p=probe, **kwargs):
                    _p.enter()
                    return real_read(*args, **kwargs)

                monkeypatch.setattr(audio_io.sf, "info", real_info)
                monkeypatch.setattr(audio_io.sf, "read", probing_read)

            launcher = _run_boundary_contention(lambda: vendor_audio.load_audio_numpy(str(path)))
            errors = launcher(entered, gate)

            assert not any(errors), f"{boundary} 并发执行出错: {errors}"
            assert probe.max_inflight == 1, (
                f"vendor {boundary} 段被并发进入 {probe.max_inflight} 次 — 共用锁未覆盖"
            )
            assert contended.is_set(), f"未观察到 vendor {boundary} 的 _DECODE_LOCK 真实争用"

    def test_vendor_and_audio_io_share_one_gate(self, monkeypatch, tmp_path) -> None:
        """跨模块互斥: audio_io 解码持锁期间, vendor 的 sf.info 必须被挡在锁外."""
        vendor_audio = _import_vendor_audio()

        release = threading.Event()
        audio_io_entered = threading.Event()
        vendor_info_entered = threading.Event()
        contended = threading.Event()
        real_lock = audio_io._DECODE_LOCK
        # 仅在双方确实指向同一底层锁对象时才委托包装，避免掩盖断链回归
        if vendor_audio._DECODE_LOCK is real_lock:
            wrapped = _RecordingLock(real_lock, contended)
            monkeypatch.setattr(audio_io, "_DECODE_LOCK", wrapped)
            monkeypatch.setattr(vendor_audio, "_DECODE_LOCK", wrapped)
        real_read, real_info = audio_io.sf.read, audio_io.sf.info

        def blocking_read(*args, **kwargs):
            audio_io_entered.set()
            release.wait(timeout=10)
            return real_read(*args, **kwargs)

        def probing_info(*args, **kwargs):
            vendor_info_entered.set()
            contended.set()
            return real_info(*args, **kwargs)

        monkeypatch.setattr(audio_io.sf, "read", blocking_read)
        monkeypatch.setattr(audio_io.sf, "info", probing_info)
        path = _write_wav(tmp_path)

        io_done, vendor_done = {}, {}
        t_io = threading.Thread(
            target=lambda: io_done.update(
                result=load_audio_mono_16k(str(path))
            ),
            daemon=True,
        )
        t_vendor = threading.Thread(
            target=lambda: vendor_done.update(
                audio=vendor_audio.load_audio_numpy(str(path))
            ),
            daemon=True,
        )
        try:
            t_io.start()
            assert audio_io_entered.wait(10), "audio_io 线程未进入 sf.read"

            t_vendor.start()
            # 争用事件在 vendor nonblocking acquire 失败时立即触发；若未共用锁则由 probing_info 触发
            assert contended.wait(timeout=10), "vendor 线程既未争用共享锁也未进入 sf.info"
            assert not vendor_info_entered.is_set(), (
                "audio_io 持锁期间 vendor 进入了 sf.info — 两模块未共用 _DECODE_LOCK"
            )
        finally:
            release.set()
            t_io.join(10)
            t_vendor.join(10)

        assert vendor_info_entered.is_set(), "锁释放后 vendor 未继续执行"
        assert "audio" in vendor_done and "result" in io_done

    def test_vendor_falls_back_to_module_lock_without_audio_io(self, monkeypatch) -> None:
        """vendor 独立运行 (无 src 包): import audio_io 失败时退化为模块内锁."""
        vendor_audio = _import_vendor_audio()

        saved = sys.modules["src.core.qwen3.audio_io"]
        sys.modules["src.core.qwen3.audio_io"] = None  # None → from-import 抛 ImportError
        try:
            importlib.reload(vendor_audio)
            assert isinstance(vendor_audio._DECODE_LOCK, type(threading.Lock())), (
                "降级路径未创建模块内锁"
            )
            assert vendor_audio._DECODE_LOCK is not audio_io._DECODE_LOCK
        finally:
            sys.modules["src.core.qwen3.audio_io"] = saved
            importlib.reload(vendor_audio)  # 恢复共享锁状态, 不污染后续测试
        assert vendor_audio._DECODE_LOCK is audio_io._DECODE_LOCK


def _entry_calls_faulthandler(rel_path: str) -> bool:
    """AST 检查入口文件的 __main__ 守卫块内是否直接调用了 enable_faulthandler()."""
    tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        t = node.test
        is_main_guard = (
            isinstance(t, ast.Compare)
            and isinstance(t.left, ast.Name)
            and t.left.id == "__name__"
            and any(getattr(c, "value", None) == "__main__" for c in t.comparators)
        )
        if is_main_guard and any(
            isinstance(sub, ast.Call)
            and getattr(sub.func, "id", None) == "enable_faulthandler"
            for sub in ast.walk(node)
        ):
            return True
    return False


class _NoFilenoStderr:
    """无 fileno: faulthandler.enable() 无法登记 stderr."""

    def write(self, *_args, **_kwargs):
        return 0


class _RaisingStdout:
    """write/flush 抛 OSError, 模拟备用流已关闭."""

    def write(self, *_args, **_kwargs):
        raise OSError("stdout closed")

    def flush(self):
        raise OSError("stdout closed")


def _call_enable_with_dead_stdout(enable, stdout_mode: str) -> None:
    """stderr 无 fileno, 同时把 stdout 与 __stdout__ 置为 None 或抛 OSError 的流.

    两个入口分别写 __stdout__ 或 stdout; 必须同时打坏, 否则旧实现会借另一条流
    把异常藏掉, 测不出降级日志二次崩溃。
    """
    real_stdout, real_stderr, real_orig = sys.stdout, sys.stderr, sys.__stdout__
    was = faulthandler.is_enabled()
    if was:
        faulthandler.disable()
    sys.stderr = _NoFilenoStderr()
    if stdout_mode == "none":
        sys.stdout = None
        sys.__stdout__ = None
    elif stdout_mode == "oserror":
        broken = _RaisingStdout()
        sys.stdout = broken
        sys.__stdout__ = broken
    else:
        raise AssertionError(f"unknown stdout_mode: {stdout_mode}")
    try:
        enable()  # 降级路径不得抛
        assert not faulthandler.is_enabled(), "坏 stderr 时误报已启用"
    finally:
        sys.stdout = real_stdout
        sys.stderr = real_stderr
        sys.__stdout__ = real_orig
        if was:
            faulthandler.enable()


class TestFaulthandlerEntry:
    """服务与 worker 进程入口启用 faulthandler (Refs #71: 原生崩溃打 Python 栈)."""

    @staticmethod
    def _toggle(disable_first: bool):
        """快照/恢复 faulthandler 状态; disable_first 时先关再开由调用方控制."""
        was = faulthandler.is_enabled()
        if disable_first and was:
            faulthandler.disable()
        return was

    def test_run_server_enable_faulthandler_enables(self) -> None:
        """run_server.enable_faulthandler() 打开后 is_enabled() 为真."""
        import run_server

        was = self._toggle(disable_first=True)
        try:
            run_server.enable_faulthandler()
            assert faulthandler.is_enabled()
        finally:
            if not was:
                faulthandler.disable()

    def test_worker_process_enable_faulthandler_enables(self) -> None:
        """qwen3_worker_process.enable_faulthandler() 打开后 is_enabled() 为真."""
        import src.core.qwen3_worker_process as worker

        was = self._toggle(disable_first=True)
        try:
            worker.enable_faulthandler()
            assert faulthandler.is_enabled()
        finally:
            if not was:
                faulthandler.disable()

    def test_broken_stderr_skips_without_raising(self, monkeypatch) -> None:
        """stderr 无 fileno 时安全跳过, 不抛异常也不误报已启用."""
        import run_server

        class _BrokenStderr:
            def write(self, *args):
                raise OSError("closed")

        real_stderr = sys.stderr
        monkeypatch.setattr(sys, "stderr", _BrokenStderr())
        was = faulthandler.is_enabled()
        if was:
            faulthandler.disable()
        try:
            run_server.enable_faulthandler()  # 不应抛
            assert not faulthandler.is_enabled(), "坏 stderr 时误报已启用"
        finally:
            sys.stderr = real_stderr  # 先还原 stderr, 再恢复 faulthandler 状态
            if was:
                faulthandler.enable()

    @pytest.mark.parametrize("entry", ["run_server", "worker"])
    @pytest.mark.parametrize("stdout_mode", ["none", "oserror"])
    def test_fallback_log_survives_dead_stdout(
        self, entry: str, stdout_mode: str
    ) -> None:
        """stderr 不可用且 stdout/__stdout__ 为 None 或 write 抛 OSError 时, 降级日志不二次崩溃."""
        if entry == "run_server":
            import run_server

            enable = run_server.enable_faulthandler
        else:
            import src.core.qwen3_worker_process as worker

            enable = worker.enable_faulthandler
        _call_enable_with_dead_stdout(enable, stdout_mode)

    def test_run_server_main_guard_invokes_faulthandler(self) -> None:
        """run_server 的 __main__ 守卫内调用 enable_faulthandler() (入口接线锁定)."""
        assert _entry_calls_faulthandler("run_server.py")

    def test_worker_main_guard_invokes_faulthandler(self) -> None:
        """qwen3_worker_process 的 __main__ 守卫内调用 enable_faulthandler()."""
        assert _entry_calls_faulthandler("src/core/qwen3_worker_process.py")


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
        """frozen dataclass: 默认值 (16000, "") 且字段引用不可重绑."""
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
