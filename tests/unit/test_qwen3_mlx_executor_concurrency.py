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
import queue
import threading

import src.core.qwen3.mlx_config as mlx_config_mod
from src.core.qwen3.mlx_config import MlxThreadExecutor


class TestMlxThreadExecutorInitRace:
    """并发首次访问 executor 必须只建一个线程池 (Gate R1 init race)."""

    def test_concurrent_first_access_creates_single_executor(self, monkeypatch):
        """多线程 Barrier 同步后同时首次访问 executor.

        断言: 恰好构造 1 个池; 全部调用方拿到同一实例; submit 结果的工作
        线程 ident 全一致 (单线程亲和); 构造参数与生产一致 (max_workers=1,
        thread_name_prefix="qwen3-mlx"); run_and_close 后正常释放.
        """
        # fake 池状态: 构造计数 / 实例收集 / 构造闸门
        state = {"count": 0, "instances": []}
        state_lock = threading.Lock()
        first_entered = threading.Event()  # 第一个线程已进构造
        release = threading.Event()  # 放行构造闸门
        _timeout = 5

        class _GatePool:
            """构造带闸门的 fake 单线程池 — 拉长构造窗口暴露无锁竞态.

            不继承 ThreadPoolExecutor: 用一个真实 worker 线程 + 队列实现
            submit/shutdown 最小协议, 让 ident 断言有意义且无真池泄漏.
            """

            def __init__(self, *args, **kwargs):
                self.max_workers = kwargs.get("max_workers", args[0] if args else None)
                self.thread_name_prefix = kwargs.get("thread_name_prefix", "")
                with state_lock:
                    state["count"] += 1
                    state["instances"].append(self)
                    entered_no = state["count"]
                if entered_no == 1:
                    # 第一个进入者: 通知主线程后阻塞等待 — 此刻被测代码的
                    # "检查 None → 写回" 窗口被拉开 (写回发生在构造返回后)
                    first_entered.set()
                    release.wait(timeout=_timeout)
                else:
                    # base 无锁路径: 第二个进入者放行闸门 (此刻它已通过
                    # None 检查, 证明竞态真实发生)
                    release.set()
                self._queue: queue.SimpleQueue = queue.SimpleQueue()
                self._thread = threading.Thread(
                    target=self._drain,
                    name=f"{self.thread_name_prefix}-fake",
                    daemon=True,
                )
                self._thread.start()

            def _drain(self) -> None:
                """worker 线程主循环: 串行执行 submit 的 fn (None 哨兵退出)."""
                while True:
                    item = self._queue.get()
                    if item is None:
                        return
                    fn, fut = item
                    try:
                        fut.set_result(fn())
                    except BaseException as exc:  # 原样回传给 result()
                        fut.set_exception(exc)

            def submit(self, fn, *args, **kwargs):
                fut = concurrent.futures.Future()
                self._queue.put((lambda: fn(*args, **kwargs), fut))
                return fut

            def shutdown(self, wait: bool = True) -> None:
                self._queue.put(None)

        monkeypatch.setattr(mlx_config_mod, "ThreadPoolExecutor", _GatePool)

        mlx_exec = MlxThreadExecutor()
        caller_count = 4
        barrier = threading.Barrier(caller_count)
        results: list = []
        results_lock = threading.Lock()

        def access_executor() -> None:
            """每个调用方: Barrier 齐聚后同时首次访问 executor 并记录实例与 ident."""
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
            # 修复后: 第二个进入者不存在 → 等待超时 (闸门仍由下一行放行);
            # base 无锁: 第二个进入者立即 set → 提前返回。返回值不参与断言,
            # 构造计数断言才是红绿分界。
            release.wait(timeout=2)
            release.set()  # 双保险放行, 防修复路径下第一个进入者挂死
            for thread in threads:
                thread.join(timeout=_timeout)
        finally:
            # 回收所有 fake 池 worker 线程 (含红验路径下多余实例), 不污染同进程后续测试
            for pool in state["instances"]:
                pool.shutdown()

        assert len(results) == caller_count, "全部调用方必须拿到执行器并完成 submit"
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
        the_pool = state["instances"][0]
        assert the_pool.max_workers == 1, "构造参数必须保持单线程池"
        assert the_pool.thread_name_prefix == "qwen3-mlx", (
            "thread_name_prefix 供线程转储排查识别, 不得漂移"
        )

        mlx_exec.run_and_close(None)
        assert mlx_exec._executor is None, "run_and_close 后线程池必须释放 (不泄漏)"
