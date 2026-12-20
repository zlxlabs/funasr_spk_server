"""FunASR worker 父进程存活守卫回归测试。"""
from __future__ import annotations


def test_funasr_worker_parent_change_removes_ready_and_exits(tmp_path, monkeypatch, capsys):
    """父 PID 变化时不再继续轮询，且真实 ready 文件被清理。"""
    from src.core import worker_process as worker

    monkeypatch.setattr(worker, "setup_device", lambda: "cpu")
    monkeypatch.setattr(worker, "initialize_model", lambda _device: object())
    monkeypatch.setattr(worker.global_config.funasr, "worker_warmup_enabled", False)
    monkeypatch.setattr(worker.global_config.funasr, "worker_max_tasks", 1)
    monkeypatch.setattr(worker.global_config.funasr, "worker_max_rss_mb", 0)
    parent_pids = iter((4321, 1))
    monkeypatch.setattr(worker.os, "getppid", lambda: next(parent_pids))

    worker.worker_loop(0, str(tmp_path))

    assert not (tmp_path / "worker_0.ready").exists()
    assert "FUNASR-WORKER-PARENT-GONE" in capsys.readouterr().out




def test_funasr_worker_parent_change_after_ready_removes_ready_and_exits(
    tmp_path, monkeypatch, capsys
):
    """ready 已发布后发现父 PID 变化，必须清理真实状态文件并退出。"""
    from src.core import worker_process as worker

    monkeypatch.setattr(worker, "setup_device", lambda: "cpu")
    monkeypatch.setattr(worker, "initialize_model", lambda _device: object())
    monkeypatch.setattr(worker.global_config.funasr, "worker_warmup_enabled", False)
    monkeypatch.setattr(worker.global_config.funasr, "worker_max_tasks", 1)
    monkeypatch.setattr(worker.global_config.funasr, "worker_max_rss_mb", 0)
    parent_pids = iter((4321, 4321, 1))
    monkeypatch.setattr(worker.os, "getppid", lambda: next(parent_pids))

    worker.worker_loop(0, str(tmp_path))

    assert not (tmp_path / "worker_0.ready").exists()
    assert "FUNASR-WORKER-PARENT-GONE" in capsys.readouterr().out


def test_funasr_worker_stop_still_cleans_ready(tmp_path, monkeypatch):
    """正常 stop 信号路径保持原有 ready 清理行为。"""
    from src.core import worker_process as worker

    monkeypatch.setattr(worker, "setup_device", lambda: "cpu")
    monkeypatch.setattr(worker, "initialize_model", lambda _device: object())
    monkeypatch.setattr(worker.global_config.funasr, "worker_warmup_enabled", False)
    monkeypatch.setattr(worker.global_config.funasr, "worker_max_tasks", 1)
    monkeypatch.setattr(worker.global_config.funasr, "worker_max_rss_mb", 0)
    (tmp_path / "worker_0.stop").write_text("stop", encoding="ascii")

    worker.worker_loop(0, str(tmp_path))

    assert not (tmp_path / "worker_0.ready").exists()
    assert not (tmp_path / "worker_0.stop").exists()
