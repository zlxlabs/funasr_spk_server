"""
FunASR工作进程 - 支持pickle序列化处理大型结果
集成设备管理器，支持 MPS 加速
"""
import gc
import os
import sys
import json
import pickle
import time
import argparse
import traceback
from pathlib import Path
# 添加项目根目录到 Python 路径（worker 进程独立运行时需要）
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 设置环境变量以抑制配置打印（在导入config之前）
os.environ['FUNASR_WORKER_MODE'] = '1'

# 平台相关优化需要在导入 torch 之前完成，确保 MPS 高水位阈值等环境变量生效
from src.utils.platform_utils import setup_platform_specific_env
from src.utils.torch_utils import release_accelerator_memory

setup_platform_specific_env()

from funasr import AutoModel

# 导入设备管理器和全局配置
from src.core.device_manager import DeviceManager
from src.core.config import config as global_config
from src.core.funasr_perf_config import get_current_process_rss_mb, should_worker_reuse
from src.core.patches.funasr_perf_patch import apply_funasr_perf_patches
from src.core.atomic_result_publish import publish_json_result, publish_pickle_result
from src.core.atomic_result_publish import publish_text_marker


def setup_device() -> str:
    """
    设置设备并应用必要的补丁

    Returns:
        选定的设备名称
    """
    print(f"[Worker] 检测和配置设备...")

    # 将全局配置转换为字典用于设备管理器
    config_dict = global_config.model_dump()

    # 选择设备
    device = DeviceManager.select_device(config_dict)
    print(f"[Worker] 选定设备: {device}")

    # 应用设备补丁
    DeviceManager.apply_patches(device)

    # 记录设备信息（简化版，不使用 logger）
    device_info = DeviceManager.get_device_info(device)
    print(f"[Worker] 设备信息: {device_info['device_name']}")

    return device


def initialize_model(device: str):
    """
    初始化FunASR模型

    Args:
        device: 设备名称（已选定）
    """
    # 使用全局配置
    funasr_config = global_config.funasr
    cache_dir = funasr_config.model_dir
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    patch_status = apply_funasr_perf_patches(
        punc_split_size=funasr_config.punc_split_size,
        spk_batch_size=funasr_config.spk_batch_size,
        enabled=funasr_config.perf_patch_enabled,
    )
    print(
        f"[Worker] 推理优化配置: enabled={funasr_config.perf_patch_enabled}, "
        f"batch_size_threshold_s={funasr_config.batch_size_threshold_s}, "
        f"punc_split_size={funasr_config.punc_split_size}, "
        f"spk_batch_size={funasr_config.spk_batch_size}, "
        f"patches={patch_status}"
    )

    print(f"[Worker] 初始化模型（设备: {device}）...")
    model = AutoModel(
        model=funasr_config.model,
        model_revision=funasr_config.model_revision,
        vad_model=funasr_config.vad_model,
        vad_model_revision=funasr_config.vad_model_revision,
        punc_model=funasr_config.punc_model,
        punc_model_revision=funasr_config.punc_model_revision,
        spk_model=funasr_config.spk_model,
        spk_model_revision=funasr_config.spk_model_revision,
        cache_dir=cache_dir,
        ncpu=funasr_config.ncpu,
        device=device,  # 使用已选定的设备
        disable_update=funasr_config.disable_update,
        disable_pbar=funasr_config.disable_pbar
    )
    print(f"[Worker] 模型初始化完成")
    return model


def warmup_model(model) -> bool:
    """执行 1 秒静音预热以提前编译 MPS/加速设备着色器，异常只告警不阻断就绪。"""
    start = time.time()
    try:
        import numpy as np
        silence = np.zeros(16000, dtype=np.float32)
        model.generate(input=silence, batch_size_s=300)
        release_accelerator_memory(tag=f"Worker-{os.getpid()}-warmup", log_fn=print)
        print(f"[Worker-{os.getpid()}] 模型预热完成，耗时: {time.time() - start:.2f}s")
        return True
    except Exception as exc:
        print(
            f"[Worker-{os.getpid()}] FUNASR-WORKER-WARMUP-FAILED: "
            f"模型预热失败（不阻断就绪）: {exc!r}"
        )
        return False


def process_task(
    worker_id: int,
    model,
    task_file: str,
    task_dir: str,
    tasks_completed_after: int = 1,
) -> bool:
    """处理单个任务，按热池与 RSS 策略返回是否可继续复用。"""
    result = None
    result_data = None
    will_reuse = False

    # 读取任务
    with open(task_file, 'r', encoding='utf-8') as f:
        task = json.load(f)

    task_id = task['task_id']
    audio_path = task['audio_path']
    local_audio_path = Path(audio_path)
    batch_size_s = task.get('batch_size_s', global_config.funasr.batch_size_s)
    batch_size_threshold_s = task.get('batch_size_threshold_s', global_config.funasr.batch_size_threshold_s)
    hotword = task.get('hotword', '')
    use_pickle = task.get('use_pickle', True)  # 默认使用pickle
    original_audio_path = task.get('source_audio_path', audio_path)

    print(f"[Worker-{os.getpid()}] 处理任务 {task_id}: {os.path.basename(original_audio_path)}")

    # 结果文件路径
    if use_pickle:
        result_file = task_file.replace('.task', '.pkl')
    else:
        result_file = task_file.replace('.task', '.result')

    try:
        # ========== 诊断日志：任务开始 ==========
        print(f"[Worker-{os.getpid()}] [诊断] 任务参数:")
        print(f"  - 音频路径: {audio_path}")
        print(f"  - 文件存在: {os.path.exists(audio_path)}")
        if os.path.exists(audio_path):
            file_size = os.path.getsize(audio_path)
            print(f"  - 文件大小: {file_size / 1024 / 1024:.2f} MB")
        print(f"  - batch_size_s: {batch_size_s}")
        print(f"  - batch_size_threshold_s: {batch_size_threshold_s}")
        print(f"  - hotword_length={len(hotword)}")

        # ========== 诊断日志：检查设备状态 ==========
        import torch
        print(f"[Worker-{os.getpid()}] [诊断] 设备状态:")
        print(f"  - MPS 可用: {torch.backends.mps.is_available()}")
        print(f"  - MPS 已构建: {torch.backends.mps.is_built()}")

        # 检查模型设备
        if hasattr(model, 'device'):
            print(f"  - 模型设备: {model.device}")

        # ========== 执行模型推理 ==========
        print(f"[Worker-{os.getpid()}] [诊断] 开始调用 model.generate()...")
        start_time = time.time()

        generate_kwargs = {
            'input': audio_path,
            'batch_size_s': batch_size_s,
            'hotword': hotword,
        }
        if batch_size_threshold_s != 60 or 'batch_size_threshold_s' in task:
            generate_kwargs['batch_size_threshold_s'] = batch_size_threshold_s

        result = model.generate(**generate_kwargs)

        elapsed = time.time() - start_time
        print(f"[Worker-{os.getpid()}] [诊断] model.generate() 完成，耗时: {elapsed:.2f}秒")

        # ========== 诊断日志：检查结果 ==========
        print(f"[Worker-{os.getpid()}] [诊断] 结果检查:")
        print(f"  - 结果类型: {type(result)}")
        if isinstance(result, list):
            print(f"  - 结果长度: {len(result)}")
            if len(result) > 0:
                print(f"  - 首个元素类型: {type(result[0])}")
                if isinstance(result[0], dict):
                    print(f"  - 首个元素键: {list(result[0].keys())}")

        # 保存结果
        max_rss_mb = global_config.funasr.worker_max_rss_mb
        rss_mb = get_current_process_rss_mb() if max_rss_mb > 0 else None
        will_reuse, reuse_reason = should_worker_reuse(
            success=True,
            tasks_completed=tasks_completed_after,
            max_tasks=global_config.funasr.worker_max_tasks,
            max_rss_mb=max_rss_mb,
            rss_mb=rss_mb,
        )
        if reuse_reason == "rss_limit_exceeded":
            print(
                f"[Worker-{os.getpid()}] FUNASR-WORKER-RSS-RECYCLE: "
                f"rss_mb={rss_mb:.1f} >= limit={max_rss_mb}, 任务完成后将退出回收"
            )

        result_data = {
            'task_id': task_id,
            'success': True,
            'result': result,
            'worker_pid': os.getpid(),
            'worker_reusable': will_reuse,
        }

        print(f"[Worker-{os.getpid()}] [诊断] 保存结果到: {os.path.basename(result_file)}")

        if use_pickle:
            # 使用pickle保存（支持大型对象）
            publish_pickle_result(result_file, result_data)
        else:
            publish_json_result(result_file, result_data)

        print(f"[Worker-{os.getpid()}] ✓ 任务 {task_id} 完成")

    except Exception as e:
        error_msg = str(e)
        traceback_str = traceback.format_exc()

        # ========== 诊断日志：错误详情 ==========
        print(f"[Worker-{os.getpid()}] ✗ 任务 {task_id} 失败!")
        print(f"[Worker-{os.getpid()}] [诊断] 错误详情:")
        print(f"  - 错误类型: {type(e).__name__}")
        print(f"  - 错误信息: {error_msg}")
        print(f"  - 错误堆栈:\n{traceback_str}")

        # 检查是否是 MPS 相关错误
        if "dimension" in error_msg.lower() or "tensor" in error_msg.lower():
            print(f"[Worker-{os.getpid()}] [诊断] 疑似 MPS 张量错误!")
            print(f"[Worker-{os.getpid()}] [诊断] 当前 MPS 状态:")
            import torch
            print(f"  - MPS 可用: {torch.backends.mps.is_available()}")
            try:
                test_tensor = torch.randn(2, 2, device='mps')
                print(f"  - MPS 测试张量创建: 成功")
                del test_tensor
            except Exception as mps_e:
                print(f"  - MPS 测试张量创建: 失败 - {mps_e}")

        # 保存错误结果
        will_reuse = False
        error_data = {
            'task_id': task_id,
            'success': False,
            'error': error_msg,
            'traceback': traceback_str,
            'worker_pid': os.getpid(),
            'audio_path': original_audio_path,
            'file_size': local_audio_path.stat().st_size if local_audio_path.exists() else 0,
            'worker_reusable': False,
        }

        if use_pickle:
            publish_pickle_result(result_file, error_data)
        else:
            publish_json_result(result_file, error_data)

    finally:
        # 每次任务结束后主动释放加速设备缓存，避免内存占用持续增长
        release_accelerator_memory(tag=f"Worker-{os.getpid()}", log_fn=print)

        # 显式移除可能仍在引用的重对象，辅助 GC
        result = None
        result_data = None
        gc.collect()

        # 删除任务文件（表示任务已处理）
        try:
            os.remove(task_file)
        except:
            pass

        try:
            if local_audio_path.exists():
                local_audio_path.unlink()
        except Exception as cleanup_error:
            print(f"[Worker-{os.getpid()}] [诊断] 删除本地音频副本失败: {cleanup_error}")

    return will_reuse


def worker_loop(worker_id: int, task_dir: str):
    """工作进程主循环"""
    parent_pid = os.getppid()
    print(f"[Worker-{worker_id}] ========== 启动 (PID: {os.getpid()}) ==========")

    # ========== 诊断日志：环境信息 ==========
    print(f"[Worker-{worker_id}] [诊断] 环境信息:")
    print(f"  - Python 版本: {sys.version}")
    print(f"  - 工作目录: {os.getcwd()}")
    print(f"  - 任务目录: {task_dir}")

    import torch
    print(f"[Worker-{worker_id}] [诊断] PyTorch 信息:")
    print(f"  - 版本: {torch.__version__}")
    print(f"  - MPS 可用: {torch.backends.mps.is_available()}")
    print(f"  - MPS 已构建: {torch.backends.mps.is_built()}")

    # 检查环境变量
    mps_ratio = os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO', 'not set')
    omp_threads = os.environ.get('OMP_NUM_THREADS', 'not set')
    print(f"  - PYTORCH_MPS_HIGH_WATERMARK_RATIO: {mps_ratio}")
    print(f"  - OMP_NUM_THREADS: {omp_threads}")

    # 设置设备并应用补丁
    print(f"[Worker-{worker_id}] [诊断] 开始设备配置...")
    device = setup_device()
    print(f"[Worker-{worker_id}] [诊断] 设备配置完成: {device}")

    print(
        f"[Worker-{worker_id}] [诊断] 复用策略 ({device}): "
        f"max_tasks={global_config.funasr.worker_max_tasks}, "
        f"max_rss_mb={global_config.funasr.worker_max_rss_mb}, "
        f"warmup={global_config.funasr.worker_warmup_enabled}"
    )

    # 初始化模型
    print(f"[Worker-{worker_id}] [诊断] 开始模型初始化...")
    model = initialize_model(device)
    print(f"[Worker-{worker_id}] [诊断] 模型初始化完成")
    if global_config.funasr.worker_warmup_enabled:
        warmup_model(model)

    # 父进程可能在模型初始化期间退出；不发布 stale ready，避免主进程误认为 worker 存活。
    current_parent_pid = os.getppid()
    if current_parent_pid != parent_pid:
        print(
            f"[Worker-{worker_id}] FUNASR-WORKER-PARENT-GONE: "
            f"父进程已消失 (ppid {parent_pid} → {current_parent_pid})"
        )
        return

    # 创建就绪标记文件
    ready_file = os.path.join(task_dir, f"worker_{worker_id}.ready")
    publish_text_marker(ready_file, str(os.getpid()))

    print(f"[Worker-{worker_id}] ========== 就绪，等待任务 ==========")
    
    # 监听任务
    restart_requested = False
    tasks_completed = 0
    while True:
        try:
            # 每轮都检查父进程；只在父 PID 变化时退出，避免孤儿模型长期占用内存。
            current_parent_pid = os.getppid()
            if current_parent_pid != parent_pid:
                print(
                    f"[Worker-{worker_id}] FUNASR-WORKER-PARENT-GONE: "
                    f"父进程已消失 (ppid {parent_pid} → {current_parent_pid})"
                )
                Path(ready_file).unlink(missing_ok=True)
                break

            # 检查停止信号
            stop_file = os.path.join(task_dir, f"worker_{worker_id}.stop")
            if os.path.exists(stop_file):
                print(f"[Worker-{worker_id}] 收到停止信号")
                try:
                    os.remove(stop_file)
                    os.remove(ready_file)
                except:
                    pass
                break
            
            # 查找分配给此工作进程的任务
            task_pattern = f"worker_{worker_id}_*.task"
            task_files = sorted(Path(task_dir).glob(task_pattern))
            
            if task_files:
                # 处理第一个任务
                task_file = str(task_files[0])
                tasks_completed += 1
                reusable = process_task(
                    worker_id,
                    model,
                    task_file,
                    task_dir,
                    tasks_completed_after=tasks_completed,
                )
                if reusable:
                    print(f"[Worker-{worker_id}] [热池] 已完成 {tasks_completed} 个任务，保持热驻留")
                    continue
                print(f"[Worker-{worker_id}] [诊断] 达到回收条件（已完成 {tasks_completed} 个任务），准备退出以释放资源")
                try:
                    os.remove(ready_file)
                except:
                    pass
                restart_requested = True
                break
            else:
                # 没有任务，短暂休眠
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print(f"[Worker-{worker_id}] 收到中断信号")
            break
        except Exception as e:
            print(f"[Worker-{worker_id}] 循环异常: {e}")
            traceback.print_exc()
            time.sleep(1)
    
    print(f"[Worker-{worker_id}] 退出")
    if restart_requested:
        print(f"[Worker-{worker_id}] [诊断] 因任务完成退出，等待主进程重启")
        sys.exit(0)


if __name__ == "__main__":
    # 设置命令行参数
    parser = argparse.ArgumentParser(description="FunASR工作进程")
    parser.add_argument("--worker-id", type=int, required=True, help="工作进程ID")
    parser.add_argument("--task-dir", type=str, default="./temp/tasks", help="任务目录")

    args = parser.parse_args()

    # 运行工作进程（使用全局配置，不再需要传递 config）
    worker_loop(args.worker_id, args.task_dir)
