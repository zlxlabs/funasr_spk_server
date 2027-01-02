"""Card B1: FunASR 热池有界复用、RSS 看门狗与启动预热单元测试。"""
from __future__ import annotations

import asyncio
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from loguru import logger
from pydantic import ValidationError

import src.core.config as config_module
from src.core.config import Config, FunASRConfig
import src.core.file_based_process_pool as pool_module
from src.core.file_based_process_pool import FileBasedProcessPool
from src.core.funasr_perf_config import (
    FunASRPerfConfigMixin,
    apply_funasr_perf_env_overrides,
    get_current_process_rss_mb,
    should_worker_reuse,
)


@pytest.fixture
def wp():
    """Lazy-import worker_process so collection avoids torch/funasr and env leaks."""
    before_env = dict(os.environ)
    before_sys_path = list(sys.path)
    try:
        from src.core import worker_process as worker_process_module
        return worker_process_module
    finally:
        for key in set(os.environ) - set(before_env):
            os.environ.pop(key, None)
        for key, value in before_env.items():
            if os.environ.get(key) != value:
                os.environ[key] = value
        sys.path[:] = before_sys_path


@pytest.fixture(autouse=True)
def fast_pool_polling(monkeypatch):
    monkeypatch.setattr(pool_module, "_READY_POLL_INTERVAL_SEC", 0.01)
    monkeypatch.setattr(pool_module, "_RESULT_POLL_INTERVAL_SEC", 0.01)


@pytest.fixture
def isolated_funasr_env(monkeypatch):
    """隔离本地 .env 与 FUNASR_* 环境变量，避免宿主配置污染断言。"""
    for key in list(os.environ.keys()):
        if key.startswith("FUNASR_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("FUNASR_NOTIFICATION_ENABLED", "false")
    monkeypatch.setenv("FUNASR_AUTH_ENABLED", "false")


def _write_task_file(task_dir: Path, task_id: str, audio: Path, use_pickle: bool = True) -> Path:
    task_file = task_dir / f"worker_0_{task_id}.task"
    task_file.write_text(
        json.dumps(
            {
                "task_id": task_id,
                "audio_path": str(audio),
                "source_audio_path": str(audio),
                "batch_size_s": 300,
                "hotword": "",
                "use_pickle": use_pickle,
            }
        ),
        encoding="utf-8",
    )
    return task_file


def _write_hot_worker_script(path: Path) -> Path:
    """写入真实子进程测试用 worker，按任务序号与模式返回 worker_reusable 契约。"""
    script = '''
import argparse, json, os, pickle, sys, time
from pathlib import Path

def publish_pkl(result_file: Path, data: dict) -> None:
    tmp = result_file.with_name(f".{result_file.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, result_file)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--task-dir", required=True)
    args = parser.parse_args()
    task_dir = Path(args.task_dir)
    ready_file = task_dir / f"worker_{args.worker_id}.ready"
    ready_file.write_text(str(os.getpid()), encoding="utf-8")

    mode = os.environ.get("HOT_TEST_MODE", "reuse_3")
    max_tasks = int(os.environ.get("HOT_TEST_MAX_TASKS", "3"))
    completed = 0

    while True:
        if (task_dir / f"worker_{args.worker_id}.stop").exists():
            ready_file.unlink(missing_ok=True)
            return
        task_files = sorted(task_dir.glob(f"worker_{args.worker_id}_*.task"))
        if not task_files:
            time.sleep(0.01)
            continue

        task_file = task_files[0]
        task = json.loads(task_file.read_bytes())
        completed += 1
        result_file = task_file.with_suffix(".pkl")

        if mode == "fail_on_2" and completed == 2:
            publish_pkl(
                result_file,
                {
                    "task_id": task["task_id"],
                    "success": False,
                    "error": "simulated task 2 failure",
                    "worker_pid": os.getpid(),
                    "worker_reusable": False,
                },
            )
            task_file.unlink(missing_ok=True)
            ready_file.unlink(missing_ok=True)
            return

        reusable = (completed < max_tasks) if max_tasks > 0 else True
        if mode == "die_after_reusable":
            reusable = True

        publish_pkl(
            result_file,
            {
                "task_id": task["task_id"],
                "success": True,
                "result": {
                    "task_id": task["task_id"],
                    "worker_id": args.worker_id,
                    "worker_pid": os.getpid(),
                    "completed": completed,
                    "source_basename": Path(task["source_audio_path"]).name,
                },
                "worker_pid": os.getpid(),
                "worker_reusable": reusable,
            },
        )
        task_file.unlink(missing_ok=True)
        Path(task["audio_path"]).unlink(missing_ok=True)

        if mode == "die_after_reusable":
            os._exit(23)
        if not reusable:
            ready_file.unlink(missing_ok=True)
            return

if __name__ == "__main__":
    main()
'''
    path.write_text(script, encoding="utf-8")
    return path


class TestFunASRPerfConfig:
    def test_defaults_preserve_backward_compatibility(self):
        cfg = FunASRConfig()
        assert issubclass(FunASRConfig, FunASRPerfConfigMixin)
        assert cfg.worker_max_tasks == 1
        assert cfg.worker_max_rss_mb == 0
        assert cfg.worker_warmup_enabled is False

    def test_validation_rejects_negative_bounds_and_accepts_zero_and_positive(self):
        with pytest.raises(ValidationError):
            FunASRConfig(worker_max_tasks=-1)
        with pytest.raises(ValidationError):
            FunASRConfig(worker_max_rss_mb=-1)

        cfg = FunASRConfig(worker_max_tasks=0, worker_max_rss_mb=4096, worker_warmup_enabled=True)
        assert cfg.worker_max_tasks == 0
        assert cfg.worker_max_rss_mb == 4096
        assert cfg.worker_warmup_enabled is True

    def test_env_overrides_full_config_load_chain(self, isolated_funasr_env, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "server": {
                        "temp_dir": str(tmp_path / "temp"),
                        "upload_dir": str(tmp_path / "uploads"),
                    },
                    "funasr": {"model_dir": str(tmp_path / "models")},
                    "database": {"path": str(tmp_path / "data" / "cache.db")},
                    "logging": {"log_dir": str(tmp_path / "logs")},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("FUNASR_WORKER_MAX_TASKS", "8")
        monkeypatch.setenv("FUNASR_WORKER_MAX_RSS_MB", "3072")
        monkeypatch.setenv("FUNASR_WORKER_WARMUP_ENABLED", "true")

        loaded = Config.load_from_file(cfg_file)
        assert loaded.funasr.worker_max_tasks == 8
        assert loaded.funasr.worker_max_rss_mb == 3072
        assert loaded.funasr.worker_warmup_enabled is True

    def test_env_override_helper_leaves_empty_when_unset(self, isolated_funasr_env):
        funasr_dict: dict = {}
        apply_funasr_perf_env_overrides(funasr_dict, Config._override_if_set, Config._parse_bool)
        assert funasr_dict == {}


class TestRssProbeAndReuseDecision:
    @pytest.mark.parametrize(
        ("success", "completed", "max_tasks", "max_rss", "rss", "expected"),
        [
            (True, 1, 1, 0, None, (False, "max_tasks_reached")),
            (True, 1, 3, 0, None, (True, "reusable")),
            (True, 2, 3, 0, None, (True, "reusable")),
            (True, 3, 3, 0, None, (False, "max_tasks_reached")),
            (True, 99, 0, 0, None, (True, "reusable")),
            (False, 1, 0, 0, None, (False, "task_failed")),
            (False, 1, 5, 2048, 500.0, (False, "task_failed")),
            (True, 1, 0, 2048, 2047.9, (True, "reusable")),
            (True, 1, 0, 2048, 2048.0, (False, "rss_limit_exceeded")),
            (True, 1, 0, 2048, 3000.0, (False, "rss_limit_exceeded")),
            (True, 1, 0, 2048, None, (True, "reusable")),
        ],
    )
    def test_should_worker_reuse_matrix(self, success, completed, max_tasks, max_rss, rss, expected):
        assert should_worker_reuse(success, completed, max_tasks, max_rss, rss) == expected

    def test_get_current_process_rss_mb_linux_and_darwin_and_failure(self, monkeypatch):
        if sys.platform.startswith("linux"):
            rss = get_current_process_rss_mb()
            assert rss is not None and rss > 0

        import src.core.funasr_perf_config as perf_mod

        monkeypatch.setattr(perf_mod.sys, "platform", "darwin")
        monkeypatch.setattr(
            perf_mod.subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="  204800\n", stderr=""),
        )
        assert get_current_process_rss_mb() == pytest.approx(200.0)

        def fail_run(*_a, **_kw):
            raise OSError("ps unavailable")

        monkeypatch.setattr(perf_mod.subprocess, "run", fail_run)
        assert get_current_process_rss_mb() is None


class TestWorkerWarmup:
    def test_warmup_model_runs_1s_silence_and_releases_memory(self, wp):
        model = MagicMock()
        with patch.object(wp, "release_accelerator_memory") as release_mem:
            ok = wp.warmup_model(model)

        assert ok is True
        model.generate.assert_called_once()
        kwargs = model.generate.call_args.kwargs
        assert kwargs["batch_size_s"] == 300
        silence = kwargs["input"]
        assert isinstance(silence, np.ndarray)
        assert silence.shape == (16000,)
        assert silence.dtype == np.float32
        assert np.all(silence == 0)
        release_mem.assert_called_once()

    def test_warmup_model_failure_logs_marker_and_degrades(self, wp, capsys):
        model = MagicMock()
        model.generate.side_effect = RuntimeError("metal compile fail")

        ok = wp.warmup_model(model)

        assert ok is False
        out = capsys.readouterr().out
        assert "FUNASR-WORKER-WARMUP-FAILED" in out


class TestWorkerProcessHotReuse:
    def test_process_task_writes_worker_reusable_and_logs_rss_recycle(self, wp, tmp_path, monkeypatch, capsys):
        audio = tmp_path / "sample.wav"
        audio.write_bytes(b"wav")
        task_file = _write_task_file(tmp_path, "t1", audio)
        model = MagicMock()
        model.generate.return_value = [{"text": "ok"}]

        monkeypatch.setattr(wp.global_config.funasr, "worker_max_tasks", 3)
        monkeypatch.setattr(wp.global_config.funasr, "worker_max_rss_mb", 0)
        with patch.object(wp, "release_accelerator_memory"):
            reusable = wp.process_task(0, model, str(task_file), str(tmp_path), tasks_completed_after=1)
        assert reusable is True
        payload = pickle.loads((tmp_path / "worker_0_t1.pkl").read_bytes())
        assert payload["worker_reusable"] is True

        audio2 = tmp_path / "sample2.wav"
        audio2.write_bytes(b"wav")
        task_file2 = _write_task_file(tmp_path, "t2", audio2)
        monkeypatch.setattr(wp.global_config.funasr, "worker_max_tasks", 0)
        monkeypatch.setattr(wp.global_config.funasr, "worker_max_rss_mb", 1024)
        with patch.object(wp, "release_accelerator_memory"), \
             patch.object(wp, "get_current_process_rss_mb", return_value=1500.0):
            reusable2 = wp.process_task(0, model, str(task_file2), str(tmp_path), tasks_completed_after=2)
        assert reusable2 is False
        payload2 = pickle.loads((tmp_path / "worker_0_t2.pkl").read_bytes())
        assert payload2["worker_reusable"] is False
        assert "FUNASR-WORKER-RSS-RECYCLE" in capsys.readouterr().out

    def test_process_task_failure_forces_worker_reusable_false(self, wp, tmp_path, monkeypatch):
        audio = tmp_path / "fail.wav"
        audio.write_bytes(b"wav")
        task_file = _write_task_file(tmp_path, "tfail", audio)
        model = MagicMock()
        model.generate.side_effect = RuntimeError("boom")

        monkeypatch.setattr(wp.global_config.funasr, "worker_max_tasks", 0)
        monkeypatch.setattr(wp.global_config.funasr, "worker_max_rss_mb", 0)
        with patch.object(wp, "release_accelerator_memory"):
            reusable = wp.process_task(0, model, str(task_file), str(tmp_path), tasks_completed_after=1)

        assert reusable is False
        payload = pickle.loads((tmp_path / "worker_0_tfail.pkl").read_bytes())
        assert payload["success"] is False
        assert payload["worker_reusable"] is False

    def test_worker_loop_warmup_and_bounded_reuse_then_exit(self, wp, tmp_path, monkeypatch):
        model = MagicMock()
        model.generate.return_value = [{"text": "ok"}]
        events = []

        monkeypatch.setattr(wp.global_config.funasr, "worker_max_tasks", 3)
        monkeypatch.setattr(wp.global_config.funasr, "worker_max_rss_mb", 0)
        monkeypatch.setattr(wp.global_config.funasr, "worker_warmup_enabled", True)

        audio_1 = tmp_path / "a1.wav"
        audio_2 = tmp_path / "a2.wav"
        audio_3 = tmp_path / "a3.wav"
        for a in (audio_1, audio_2, audio_3):
            a.write_bytes(b"wav")

        ready_file = tmp_path / "worker_0.ready"
        _write_task_file(tmp_path, "001", audio_1)
        _write_task_file(tmp_path, "002", audio_2)
        _write_task_file(tmp_path, "003", audio_3)

        def fake_warmup(m):
            events.append(("warmup", ready_file.exists()))
            return False  # 预热失败也不阻断就绪

        original_process_task = wp.process_task

        def tracked_process_task(worker_id, m, task_file, task_dir, tasks_completed_after=1):
            events.append(("task", Path(task_file).name, ready_file.exists(), tasks_completed_after))
            return original_process_task(
                worker_id, m, task_file, task_dir, tasks_completed_after=tasks_completed_after
            )

        with patch.object(wp, "setup_device", return_value="cpu"), \
             patch.object(wp, "initialize_model", return_value=model), \
             patch.object(wp, "warmup_model", side_effect=fake_warmup), \
             patch.object(wp, "release_accelerator_memory"), \
             patch.object(wp, "process_task", side_effect=tracked_process_task):
            with pytest.raises(SystemExit) as exc:
                wp.worker_loop(0, str(tmp_path))

        assert exc.value.code == 0
        assert not ready_file.exists()
        assert events == [
            ("warmup", False),
            ("task", "worker_0_001.task", True, 1),
            ("task", "worker_0_002.task", True, 2),
            ("task", "worker_0_003.task", True, 3),
        ]


class TestFileBasedPoolHotReuse:
    @pytest.mark.asyncio
    async def test_real_subprocess_reuses_same_pid_then_retires_and_replenishes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOT_TEST_MODE", "reuse_3")
        monkeypatch.setenv("HOT_TEST_MAX_TASKS", "3")
        worker_script = _write_hot_worker_script(tmp_path / "hot_worker.py")
        pool = FileBasedProcessPool(
            pool_size=1,
            worker_entry_script=str(worker_script),
            task_dir=str(tmp_path / "tasks"),
        )
        pool._calculate_timeout = MagicMock(return_value=5)
        await pool.initialize()
        initial_pid = pool.worker_processes[0].pid

        try:
            pids = []
            for idx in range(4):
                audio = tmp_path / f"req_{idx}.wav"
                audio.write_bytes(f"audio-{idx}".encode())
                res = await pool.generate_with_pool(str(audio))
                pids.append(res["worker_pid"])
                if idx < 2:
                    assert pool.worker_processes[0] is not None
                    assert pool.worker_processes[0].pid == initial_pid
                    assert pool.worker_processes[0].poll() is None

            assert pids[:3] == [initial_pid, initial_pid, initial_pid]
            assert pids[3] != initial_pid
        finally:
            await pool.cleanup()

    @pytest.mark.asyncio
    async def test_real_subprocess_failure_destroys_hot_worker_and_replenishes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOT_TEST_MODE", "fail_on_2")
        monkeypatch.setenv("HOT_TEST_MAX_TASKS", "5")
        worker_script = _write_hot_worker_script(tmp_path / "hot_worker.py")
        pool = FileBasedProcessPool(
            pool_size=1,
            worker_entry_script=str(worker_script),
            task_dir=str(tmp_path / "tasks"),
        )
        pool._calculate_timeout = MagicMock(return_value=5)
        await pool.initialize()
        first_proc = pool.worker_processes[0]
        first_pid = first_proc.pid

        try:
            a1 = tmp_path / "ok1.wav"
            a1.write_bytes(b"1")
            res1 = await pool.generate_with_pool(str(a1))
            assert res1["worker_pid"] == first_pid

            a2 = tmp_path / "bad2.wav"
            a2.write_bytes(b"2")
            with pytest.raises(Exception, match="simulated task 2 failure"):
                await pool.generate_with_pool(str(a2))

            assert first_proc.poll() is not None

            monkeypatch.setenv("HOT_TEST_MODE", "reuse_3")
            a3 = tmp_path / "ok3.wav"
            a3.write_bytes(b"3")
            res3 = await pool.generate_with_pool(str(a3))
            assert res3["worker_pid"] != first_pid
        finally:
            await pool.cleanup()

    @pytest.mark.asyncio
    async def test_hot_worker_died_after_claiming_reusable_logs_and_replenishes(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOT_TEST_MODE", "die_after_reusable")
        worker_script = _write_hot_worker_script(tmp_path / "hot_worker.py")
        pool = FileBasedProcessPool(
            pool_size=1,
            worker_entry_script=str(worker_script),
            task_dir=str(tmp_path / "tasks"),
        )
        pool._calculate_timeout = MagicMock(return_value=5)
        await pool.initialize()
        first_proc = pool.worker_processes[0]
        first_pid = first_proc.pid
        finish_release = pool._finish_worker_lease_release

        async def finish_after_exit(lease, force, replenish, reusable=False):
            # 结果文件先于退出发布；确保生产代码的 poll 观察到真实退出。
            if lease.process is first_proc and reusable:
                await asyncio.to_thread(first_proc.wait, timeout=10)
            await finish_release(lease, force, replenish, reusable)

        monkeypatch.setattr(pool, "_finish_worker_lease_release", finish_after_exit)
        warnings = []
        sink_id = logger.add(warnings.append, level="WARNING", format="{message}")
        try:
            a1 = tmp_path / "die1.wav"
            a1.write_bytes(b"1")
            res1 = await pool.generate_with_pool(str(a1))
            assert res1["worker_pid"] == first_pid

            replenish_task = pool._worker_replenish_tasks.get(0)
            if replenish_task is not None:
                await asyncio.wait_for(replenish_task, timeout=30)

            assert any("POOL-HOT-WORKER-DIED" in msg and f"worker_pid={first_pid}" in msg for msg in warnings)
            assert pool.worker_processes[0] is not None
            assert pool.worker_processes[0].pid != first_pid

            monkeypatch.setenv("HOT_TEST_MODE", "reuse_3")
            a2 = tmp_path / "ok2.wav"
            a2.write_bytes(b"2")
            res2 = await pool.generate_with_pool(str(a2))
            assert res2["worker_pid"] != first_pid
        finally:
            logger.remove(sink_id)
            await pool.cleanup()
