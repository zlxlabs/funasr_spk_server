"""MlxThreadExecutor 并发首次访问竞态锁定 (Card A3-Gate-Fix).

Gate R1 major finding: reliability.mlx_executor_initialization_race —
base 实现中 executor 惰性创建与 run_and_close 摘取无锁, 并发首次访问可
建出两个 ThreadPoolExecutor: 泄漏线程并破坏单线程 Metal Stream 亲和性
(惰性图跨线程触发 SIGABRT 的前提条件).

独立成文件的原因: test_qwen3_a3_speedup.py 被 delegate seal 封存 0 余量
(911 行软上限), 卡面注入条款要求新增测试放新文件.

测试确定性说明 (红验有效性): fake 池构造函数内设置闸门 — 第一个进入构造
的线程阻塞等待, 此时它尚未返回、self._executor 仍未写回; base 无锁时其余
线程的 None 检查必然为真并跟着进构造 (确定性 ≥2 个池); 修复后构造在锁内,
其余线程被锁挡住复用同一实例 (确定性恰好 1 个池).
"""
from __future__ import annotations

import concurrent.futures
import threading

import src.core.qwen3.mlx_config as mlx_config_mod
from src.core.qwen3.mlx_config import MlxThreadExecutor


class _ContentionLock:
    """委托真实 Lock，在 nonblocking acquire 失败时发争用与放行事件。"""

    def __init__(
        self,
        lock: threading.Lock,
        contended: threading.Event,
        gate_done: threading.Event,
    ):
        self._lock = lock
        self._contended = contended
        self._gate_done = gate_done

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if blocking and timeout == -1:
            if self._lock.acquire(blocking=False):
                return True
            self._contended.set()
            self._gate_done.set()
            return self._lock.acquire()
        if timeout == -1:
            got = self._lock.acquire(blocking=blocking)
        else:
            got = self._lock.acquire(blocking=blocking, timeout=timeout)
        if not got:
            self._contended.set()
            self._gate_done.set()
        return got

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        self.acquire()
        return True

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class TestMlxThreadExecutorInitRace:
    """并发首次访问 executor 必须只建一个线程池 (Gate R1 init race)."""

    def test_concurrent_first_access_creates_single_executor(self, monkeypatch):
        """多线程 Barrier 同步后同时首次访问 executor.

        断言: 恰好构造 1 个池; 全部调用方拿到同一实例; submit 结果的工作
        线程 ident 全一致 (单线程亲和); 构造参数与生产一致 (max_workers=1,
        thread_name_prefix="qwen3-mlx"); run_and_close 后正常释放.
        """
        state = {"count": 0, "instances": [], "args": []}
        state_lock = threading.Lock()
        first_entered = threading.Event()
        contended = threading.Event()
        gate_done = threading.Event()
        release = threading.Event()
        _timeout = 5
        real_executor_cls = concurrent.futures.ThreadPoolExecutor

        def _gated_executor(*args, **kwargs):
            pool = real_executor_cls(*args, **kwargs)
            max_workers = kwargs.get("max_workers", args[0] if args else None)
            prefix = kwargs.get("thread_name_prefix", "")
            with state_lock:
                state["count"] += 1
                state["instances"].append(pool)
                state["args"].append((max_workers, prefix))
                entered_no = state["count"]
            if entered_no == 1:
                first_entered.set()
                release.wait(timeout=_timeout)
            else:
                # base 无锁路径: 第二个进入者立即放行闸门并唤醒主线程
                gate_done.set()
                release.set()
            return pool

        monkeypatch.setattr(mlx_config_mod, "ThreadPoolExecutor", _gated_executor)

        mlx_exec = MlxThreadExecutor()
        mlx_exec._lock = _ContentionLock(mlx_exec._lock, contended, gate_done)
        caller_count = 4
        barrier = threading.Barrier(caller_count)
        results: list = []
        results_lock = threading.Lock()

        def access_executor() -> None:
            barrier.wait()
            pool = mlx_exec.executor
            worker_ident = pool.submit(threading.get_ident).result()
            with results_lock:
                results.append((pool, worker_ident))

        threads = [
            threading.Thread(target=access_executor, name=f"caller-{i}")
            for i in range(caller_count)
        ]
        try:
            for thread in threads:
                thread.start()
            assert first_entered.wait(timeout=_timeout), "至少一个线程必须进入构造"
            # 修复后由锁争用事件立即唤醒；base 无锁由第二个构造进入者立即唤醒，均不等超时。
            assert gate_done.wait(timeout=_timeout), "既未观察到锁争用也未观察到并发构造"
            release.set()
            for thread in threads:
                thread.join(timeout=_timeout)
        finally:
            release.set()
            for pool in state["instances"]:
                pool.shutdown(wait=True)

        assert len(results) == caller_count, "全部调用方必须拿到执行器并完成 submit"
        assert contended.is_set(), "未观察到 MlxThreadExecutor._lock 真实争用"
        assert state["count"] == 1, (
            f"并发首次访问创建了 {state['count']} 个 ThreadPoolExecutor "
            f"(期望 1 个): 惰性初始化竞态未锁死"
        )
        pool_ids = {id(pool) for pool, _ in results}
        assert len(pool_ids) == 1, "全部调用方必须拿到完全相同的执行器实例"
        worker_idents = {ident for _, ident in results}
        assert len(worker_idents) == 1, (
            f"工作线程 ident 不唯一 ({worker_idents}): 单线程亲和被破坏"
        )
        assert state["args"][0] == (1, "qwen3-mlx"), (
            f"构造参数漂移: {state['args'][0]} (期望 (1, 'qwen3-mlx'))"
        )

        mlx_exec.run_and_close(None)
        assert mlx_exec._executor is None, "run_and_close 后线程池必须释放 (不泄漏)"
