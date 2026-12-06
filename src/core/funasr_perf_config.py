"""FunASR 热池有界复用、RSS 看门狗、预热与推理加速配置及纯函数决策 (Card B1/B2).

从 src/core/config.py 拆出 (config.py 封存 0 余量, 856 行红线, 只做薄接入):
- FunASRPerfConfigMixin: 3 个热池字段 + 4 个推理加速字段 (FunASRConfig 继承)
- apply_funasr_perf_env_overrides: env 覆盖注入 (复用 Config._override_if_set)
- get_current_process_rss_mb: 跨平台实时 RSS 探测 (Linux /proc/self/status, macOS ps)
- should_worker_reuse: 纯函数决策是否继续服役
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, Field


class FunASRPerfConfigMixin(BaseModel):
    """FunASRConfig 的热池、RSS 看门狗、预热与推理加速字段混入 (Card B1/B2).

    worker_max_tasks: 1=每单重启(默认零回归), 0=无限复用, >1=每完成 N 单优雅退出.
    worker_max_rss_mb: 0=关闭 RSS 看门狗, >0=任务结束后 RSS >= 阈值时退出回收.
    worker_warmup_enabled: 启动就绪前跑一次 1s 静音预热编译 MPS 着色器.
    batch_size_threshold_s: VAD 段批处理长度阈值(秒); 60 为上游默认, 调大可避免长段退化为 batch=1.
    punc_split_size: CTTransformer 标点分片大小(token 数); 默认 20, 增大可提速.
    spk_batch_size: cam++ 说话人嵌入批大小; 0 关闭跨段批处理回退上游串行路径.
    perf_patch_enabled: 是否启用 FunASR 推理三联加速补丁; False 跳过所有补丁.
    """

    worker_max_tasks: int = Field(default=1, ge=0)
    worker_max_rss_mb: int = Field(default=0, ge=0)
    worker_warmup_enabled: bool = False
    batch_size_threshold_s: int = Field(default=60, ge=1)
    punc_split_size: int = Field(default=20, ge=1)
    spk_batch_size: int = Field(default=256, ge=0)
    perf_patch_enabled: bool = True

    model_config = {"protected_namespaces": ()}


def apply_funasr_perf_env_overrides(
    funasr_dict: Dict[str, Any], override_fn, parse_bool
) -> None:
    """将 FunASR 热池与推理加速相关环境变量覆盖注入 funasr 配置 dict."""
    override_fn(funasr_dict, "worker_max_tasks", "FUNASR_WORKER_MAX_TASKS", int)
    override_fn(funasr_dict, "worker_max_rss_mb", "FUNASR_WORKER_MAX_RSS_MB", int)
    override_fn(
        funasr_dict,
        "worker_warmup_enabled",
        "FUNASR_WORKER_WARMUP_ENABLED",
        parse_bool,
    )
    override_fn(
        funasr_dict,
        "batch_size_threshold_s",
        "FUNASR_BATCH_SIZE_THRESHOLD_S",
        int,
    )
    override_fn(funasr_dict, "punc_split_size", "FUNASR_PUNC_SPLIT_SIZE", int)
    override_fn(funasr_dict, "spk_batch_size", "FUNASR_SPK_BATCH_SIZE", int)
    override_fn(
        funasr_dict,
        "perf_patch_enabled",
        "FUNASR_PERF_PATCH_ENABLED",
        parse_bool,
    )


def get_current_process_rss_mb() -> Optional[float]:
    """读取当前进程实时 RSS (MB)；探测失败返回 None，供看门狗安全降级。"""
    try:
        if sys.platform.startswith("linux"):
            status_text = Path("/proc/self/status").read_text(encoding="utf-8")
            for line in status_text.splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / 1024.0
            return None
        if sys.platform == "darwin":
            proc = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc.returncode != 0:
                return None
            raw = proc.stdout.strip()
            if not raw:
                return None
            return int(raw) / 1024.0
        return None
    except Exception:
        return None


def should_worker_reuse(
    success: bool,
    tasks_completed: int,
    max_tasks: int,
    max_rss_mb: int,
    rss_mb: Optional[float],
) -> Tuple[bool, str]:
    """纯函数决策 worker 任务结束后是否继续服役，返回 (reusable, reason)."""
    if not success:
        return (False, "task_failed")
    if max_tasks > 0 and tasks_completed >= max_tasks:
        return (False, "max_tasks_reached")
    if max_rss_mb > 0 and rss_mb is not None and rss_mb >= max_rss_mb:
        return (False, "rss_limit_exceeded")
    return (True, "reusable")
