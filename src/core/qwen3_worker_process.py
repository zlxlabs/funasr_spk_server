"""
Qwen3-Diarize 工作进程入口

PR3: Qwen3 引擎走 multi-process worker pool, 跟 FunASR 同一套架构.
- 每个 worker subprocess 独立加载 Qwen3DiarizeTranscriber (libllama + Metal + ORT diarize 全部 per-worker)
- 主进程不再 import Qwen3DiarizeTranscriber, libllama context 自然 per-worker 隔离
- worker 内单线程跑任务, 不需要 asyncio.Lock

协议与 FunASR worker_process.py 对齐:
- argparse: --worker-id / --task-dir
- 启动后写 ready 文件 (worker_{id}.ready)
- 轮询任务文件 (worker_{id}_*.task)
- pickle 写结果 (worker_{id}_*.pkl)
- 单任务后退出 (sys.exit(0)), 由主进程的 health monitor 重启
"""
from __future__ import annotations

import argparse
import asyncio
import faulthandler
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

# 添加项目根目录到 Python 路径 (worker 进程独立运行时需要)
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 抑制配置打印 (与 FunASR worker 一致)
os.environ["FUNASR_WORKER_MODE"] = "1"

from src.core.qwen3.audio_prep import apply_prepared_identity, prepare_qwen3_audio_input  # noqa: E402
from src.core.qwen3_transcriber import get_qwen3_transcriber  # noqa: E402
from src.core.atomic_result_publish import publish_pickle_result, publish_text_marker  # noqa: E402


def enable_faulthandler() -> None:
    """worker 进程入口启用 faulthandler (Refs #71): libsndfile mpeg 并发 SIGBUS
    等原生崩溃无法被 try/except 捕获, faulthandler 把崩溃瞬间各线程 Python 栈
    写到 stderr。stderr 不可用/无 fileno 时跳过并留一行日志。备用流优先
    sys.__stdout__, 其为 None 时改用 sys.stdout; 两条都不可用或写入抛错时静默,
    降级日志自身不得导致进程启动崩溃。
    """
    try:
        faulthandler.enable()
    except (RuntimeError, AttributeError, ValueError, OSError) as exc:
        # 可观测性初始化 fail-open: 日志能写就写, 写不了也不能再炸 (Refs #71)。
        stream = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
        if stream is None:
            return
        try:
            stream.write(f"[faulthandler] stderr 不可用, 跳过启用: {exc}\n")
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass


def load_qwen3_transcriber():
    """加载 Qwen3 转录器 (worker 进程内单例, 配置从 config.qwen3 读)"""
    return get_qwen3_transcriber()


def process_task(worker_id: int, transcriber, task_file: str, task_dir: str) -> None:
    """处理单个任务并写 pickle 结果"""
    # 读任务
    with open(task_file, "r", encoding="utf-8") as f:
        task = json.load(f)

    task_id = task["task_id"]
    public_task_id = task.get("public_task_id", task_id)
    audio_path = task["audio_path"]
    output_format = task.get("output_format", "json")
    # per-request 选项: 新协议是嵌套 options dict (pool 端 model_dump 序列化);
    # 老任务文件 (无 options, 平铺 language) 兜底构造, diarize 走默认 True.
    from src.models.schemas import TranscribeOptions

    options_dict = task.get("options")
    if options_dict is None:
        options = TranscribeOptions(language=task.get("language"))
    else:
        options = TranscribeOptions(**options_dict)

    result_file = task_file.replace(".task", ".pkl")
    original_audio_path = task.get("source_audio_path", audio_path)
    original_basename = os.path.basename(original_audio_path)

    print(f"[Qwen3-Worker-{os.getpid()}] 处理任务 {task_id}: {original_basename} (format={output_format})")

    # 音频格式准备走共享 audio_prep 入口 (worker 与 InProc 池同语义):
    # wav/flac/ogg/mp3/opus 跳过 ffmpeg (over-detect 红线, 详见 audio_prep.py);
    # m4a/aac/mp4/mov/webm 转临时 .converted.wav, hash 指向原始字节, 退出即清理。
    with prepare_qwen3_audio_input(audio_path) as prepared:
        try:
            # transcribe 是 async, 在 worker 内起独立 event loop
            result = asyncio.run(
                transcriber.transcribe(
                    audio_path=prepared.actual_audio_path,
                    task_id=task_id,
                    progress_callback=None,
                    output_format=output_format,
                    options=options,
                )
            )

            # file_name / file_hash 回填原始上传文件 (转码后模型输入是临时 wav)
            result = apply_prepared_identity(
                result, prepared, output_format, file_name=original_basename
            )
            if output_format == "json" and isinstance(result, tuple) and len(result) == 2:
                # 跨进程结果只允许公开当前任务 ID；内部 worker 调度 UUID 不出 worker 边界。
                from copy import deepcopy
                public_result, raw_result = result
                public_result = deepcopy(public_result)
                public_result.task_id = public_task_id
                result = (public_result, raw_result)

            result_data = {
                "task_id": task_id,
                "success": True,
                "result": result,
                "worker_pid": os.getpid(),
            }

            publish_pickle_result(result_file, result_data)

            print(f"[Qwen3-Worker-{os.getpid()}] 任务 {task_id} 完成, 结果写入 {os.path.basename(result_file)}")

        except Exception as exc:
            error_msg = str(exc)
            traceback_str = traceback.format_exc()
            print(f"[Qwen3-Worker-{os.getpid()}] 任务 {task_id} 失败: {error_msg}")
            print(traceback_str)

            error_data = {
                "task_id": task_id,
                "success": False,
                "error": error_msg,
                "traceback": traceback_str,
                "worker_pid": os.getpid(),
                "audio_path": original_audio_path,
            }
            publish_pickle_result(result_file, error_data)

        finally:
            # 删除 .task 文件 (与 FunASR worker 一致, 表示任务已处理)
            try:
                os.remove(task_file)
            except Exception:
                pass
    # 临时 .converted.wav 由 prepare_qwen3_audio_input 退出时清理 (含异常路径)


def worker_loop(worker_id: int, task_dir: str) -> None:
    """worker 主循环: 加载模型 → 写 ready → 轮询任务 → 单任务后退出"""
    parent_pid = os.getppid()
    print(f"[Qwen3-Worker-{worker_id}] ========== 启动 (PID: {os.getpid()}) ==========")
    print(f"[Qwen3-Worker-{worker_id}] 任务目录: {task_dir}")

    # 加载 Qwen3 转录器 (首次会触发 libllama + Metal + ORT diarize 模型加载)
    print(f"[Qwen3-Worker-{worker_id}] 加载 Qwen3 转录器...")
    transcriber = load_qwen3_transcriber()
    # 提前触发引擎构建(避免第一个任务的 latency 异常)
    asyncio.run(transcriber.initialize())
    print(f"[Qwen3-Worker-{worker_id}] 引擎预热完成")

    # 写 ready 文件
    ready_file = os.path.join(task_dir, f"worker_{worker_id}.ready")
    publish_text_marker(ready_file, str(os.getpid()))

    print(f"[Qwen3-Worker-{worker_id}] ========== 就绪, 等待任务 ==========")

    restart_requested = False
    while True:
        try:
            current_parent_pid = os.getppid()
            if current_parent_pid != parent_pid:
                print(
                    f"[Qwen3-Worker-{worker_id}] 父进程已消失 (ppid {parent_pid} → {current_parent_pid}), 退出"
                )
                Path(ready_file).unlink(missing_ok=True)
                break

            # 检查停止信号
            stop_file = os.path.join(task_dir, f"worker_{worker_id}.stop")
            if os.path.exists(stop_file):
                print(f"[Qwen3-Worker-{worker_id}] 收到停止信号")
                for f_path in (stop_file, ready_file):
                    try:
                        os.remove(f_path)
                    except Exception:
                        pass
                break

            # 查找分配给本 worker 的任务
            task_pattern = f"worker_{worker_id}_*.task"
            task_files = list(Path(task_dir).glob(task_pattern))

            if task_files:
                task_file = str(task_files[0])
                process_task(worker_id, transcriber, task_file, task_dir)
                print(f"[Qwen3-Worker-{worker_id}] 单任务完成, 准备退出以释放资源")
                try:
                    os.remove(ready_file)
                except Exception:
                    pass
                restart_requested = True
                break
            else:
                time.sleep(0.1)

        except KeyboardInterrupt:
            print(f"[Qwen3-Worker-{worker_id}] 收到中断信号")
            break
        except Exception as e:
            print(f"[Qwen3-Worker-{worker_id}] 循环异常: {e}")
            traceback.print_exc()
            time.sleep(1)

    print(f"[Qwen3-Worker-{worker_id}] 退出")
    if restart_requested:
        sys.exit(0)


if __name__ == "__main__":
    # 原生崩溃 (SIGBUS 等) 时打印 Python 栈, 必须在加载模型前开启 (Refs #71)
    enable_faulthandler()

    parser = argparse.ArgumentParser(description="Qwen3-Diarize 工作进程")
    parser.add_argument("--worker-id", type=int, required=True, help="工作进程 ID")
    parser.add_argument("--task-dir", type=str, default="./temp/tasks", help="任务目录")
    args = parser.parse_args()

    worker_loop(args.worker_id, args.task_dir)
