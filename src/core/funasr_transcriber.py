"""
FunASR转录核心模块 - 集成设备管理器，支持 MPS 加速
"""
import os
import time
import asyncio
import json
import tempfile
import threading
from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timedelta
from pathlib import Path
from loguru import logger
from funasr import AutoModel
from src.models.schemas import TranscribeOptions, TranscriptionSegment, TranscriptionResult
from src.utils.file_utils import convert_to_wav, get_audio_duration
from src.core.device_manager import DeviceManager
from src.core.patches.funasr_perf_patch import apply_funasr_perf_patches
from src.utils.torch_utils import release_accelerator_memory


class FunASRTranscriber:
    """FunASR转录器 - 支持并发安全的实现"""

    def __init__(self, config_path: str = "config.json", *, config: Optional[dict] = None):
        """服务默认沿用全局配置；一次性 CLI 可注入隔离配置，避免服务导入副作用。"""
        self.model = None
        self.model_pool = None
        self.is_initialized = False
        if config is None:
            from src.core.config import config as global_config
            config = self._config_to_dict(global_config)
        self.config = config
        self.cache_dir = config["funasr"]["model_dir"]

        # 获取并发模式配置：lock（线程锁）、pool（进程池）或 thread_pool（线程池，已废弃）
        self.concurrency_mode = config["transcription"]["concurrency_mode"]
        
        if self.concurrency_mode == "lock":
            # 使用线程锁模式（默认）
            self._model_lock = threading.Lock()
            logger.info("FunASR转录器使用线程锁模式，序列化模型访问")
        elif self.concurrency_mode == "pool":
            # 使用文件系统进程池模式（推荐用于生产环境）
            from src.core.file_based_process_pool import FileBasedProcessPool
            self.model_pool = FileBasedProcessPool()  # 不传递 config_path，使用全局配置
            logger.info("FunASR转录器使用文件系统进程池模式，支持真正并发")
        elif self.concurrency_mode == "thread_pool":
            # 线程池模式已废弃，降级到线程锁
            logger.warning("线程池模式已废弃（存在并发问题），自动切换到线程锁模式")
            self.concurrency_mode = "lock"
            self._model_lock = threading.Lock()
        else:
            # 降级到线程锁模式
            logger.warning(f"未知的并发模式: {self.concurrency_mode}，使用默认线程锁模式")
            self.concurrency_mode = "lock"
            self._model_lock = threading.Lock()
    
    def _config_to_dict(self, config_obj) -> dict:
        """将 Pydantic 配置对象转换为字典（保持代码兼容性）"""
        return {
            "funasr": {
                "model": config_obj.funasr.model,
                "model_revision": config_obj.funasr.model_revision,
                "vad_model": config_obj.funasr.vad_model,
                "vad_model_revision": config_obj.funasr.vad_model_revision,
                "punc_model": config_obj.funasr.punc_model,
                "punc_model_revision": config_obj.funasr.punc_model_revision,
                "spk_model": config_obj.funasr.spk_model,
                "spk_model_revision": config_obj.funasr.spk_model_revision,
                "model_dir": config_obj.funasr.model_dir,
                "batch_size_s": config_obj.funasr.batch_size_s,
                "batch_size_threshold_s": config_obj.funasr.batch_size_threshold_s,
                "punc_split_size": config_obj.funasr.punc_split_size,
                "spk_batch_size": config_obj.funasr.spk_batch_size,
                "perf_patch_enabled": config_obj.funasr.perf_patch_enabled,
                "ncpu": config_obj.funasr.ncpu,
                "device": config_obj.funasr.device,
                "device_priority": config_obj.funasr.device_priority,
                "fallback_on_error": config_obj.funasr.fallback_on_error,
                "disable_update": config_obj.funasr.disable_update,
                "disable_pbar": config_obj.funasr.disable_pbar
            },
            "transcription": {
                "concurrency_mode": config_obj.transcription.concurrency_mode,
                "transcription_speed_ratio": config_obj.transcription.transcription_speed_ratio
            }
        }
        
    async def initialize(self):
        """初始化模型 - 根据并发模式选择初始化方式"""
        if self.is_initialized:
            return

        try:
            if self.concurrency_mode == "pool":
                # 模型池模式：初始化模型池
                # 注意：设备管理器已在 worker_process.py 中集成
                logger.info("初始化模型池...")
                await self.model_pool.initialize()
                self.is_initialized = True
                logger.info("模型池初始化成功")
            else:
                # 线程锁模式：初始化单个模型
                logger.info("开始加载FunASR完整模型（包含说话人识别）...")

                # 确保缓存目录存在
                Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

                # 设备管理：检测、选择和应用补丁
                device = DeviceManager.select_device(self.config)
                DeviceManager.apply_patches(device)
                DeviceManager.log_device_selection(device, self.config)

                # 从配置文件加载模型配置并应用推理加速补丁
                funasr_config = self.config["funasr"]
                patch_status = apply_funasr_perf_patches(
                    punc_split_size=funasr_config.get("punc_split_size", 20),
                    spk_batch_size=funasr_config.get("spk_batch_size", 256),
                    enabled=funasr_config.get("perf_patch_enabled", True),
                )
                logger.info(
                    "FunASR 推理优化配置: enabled={}, batch_size_threshold_s={}, "
                    "punc_split_size={}, spk_batch_size={}, patches={}",
                    funasr_config.get("perf_patch_enabled", True),
                    funasr_config.get("batch_size_threshold_s", 60),
                    funasr_config.get("punc_split_size", 20),
                    funasr_config.get("spk_batch_size", 256),
                    patch_status,
                )
                self.model = AutoModel(
                    model=funasr_config["model"],
                    model_revision=funasr_config["model_revision"],
                    vad_model=funasr_config["vad_model"],
                    vad_model_revision=funasr_config["vad_model_revision"],
                    punc_model=funasr_config["punc_model"],
                    punc_model_revision=funasr_config["punc_model_revision"],
                    spk_model=funasr_config["spk_model"],
                    spk_model_revision=funasr_config["spk_model_revision"],
                    cache_dir=self.cache_dir,
                    ncpu=funasr_config.get("ncpu", 8),
                    device=device,  # 使用设备管理器选定的设备
                    disable_update=funasr_config.get("disable_update", True),
                    disable_pbar=funasr_config.get("disable_pbar", True),
                    **{key: funasr_config[key] for key in
                       ("vad_kwargs", "punc_kwargs", "spk_kwargs") if key in funasr_config}
                )

                self.is_initialized = True
                logger.success(f"FunASR完整模型加载成功（设备: {device}）")

        except Exception as e:
            logger.error(f"模型初始化失败: {e}")
            raise Exception(f"模型初始化失败: {e}")

    async def cleanup(self):
        """清理池模式持有的 worker；显式 initialize 可再次启用实例。"""
        if self.concurrency_mode != "pool" or self.model_pool is None:
            return
        await self.model_pool.cleanup()
        self.is_initialized = False
    
    async def transcribe(
        self,
        audio_path: str,
        task_id: str,
        progress_callback: Optional[callable] = None,
        enable_speaker: bool = True,
        output_format: str = "json",
        options: Optional["TranscribeOptions"] = None,
    ) -> Union[TranscriptionResult, str, Dict[str, Any]]:
        """转录音频文件 - 使用与测试脚本相同的方法

        options: per-request 转录选项（由 task_manager 统一透传）；非空 terms 写入
        每任务唯一临时 .txt（每行一个术语原样）并把该路径作为 FunASR hotword，
        转写结束（成功或失败）删除。options 本身不进入 FunASR 任务文件。引擎不消费 language；diarize=False 的
        语义由 serve 层出口投影实现（D4: cam++ 提取无 per-call 开关，照算后
        投影抹 speaker），引擎内接受后忽略。
        """
        if not self.is_initialized:
            await self.initialize()

        # funasr 1.2.7 generate_hotwords_list：空格拼接会被当成 url / .txt 路径 / 按空格拆词。
        # 改写每任务 .txt，路径在 generate 期间必须存在。
        hotword = ""
        hotword_path = None
        terms = list(options.terms) if options else []
        if terms:
            try:
                hotword_content = "\n".join(terms) + "\n"
                hotword_content.encode("utf-8")
            except UnicodeEncodeError as e:
                logger.error(
                    "FUNASR-HOTWORD-TERMS-INVALID task_id={} reason=UTF-8",
                    task_id,
                )
                raise ValueError(
                    "terms 编码无效：热词必须是可编码为 UTF-8 的文本"
                ) from e
            try:
                fd, hotword_path = tempfile.mkstemp(
                    prefix=f"funasr-hotword-{task_id}-",
                    suffix=".txt",
                )
                os.close(fd)
                Path(hotword_path).write_text(
                    hotword_content,
                    encoding="utf-8",
                )
            except Exception:
                logger.error("FUNASR-HOTWORD-FILE write failed task_id={}", task_id)
                if hotword_path:
                    os.unlink(hotword_path)
                    hotword_path = None
                raise
            hotword = hotword_path
        
        start_time = time.time()
        original_path = audio_path
        
        try:
            # 更新进度
            if progress_callback:
                if asyncio.iscoroutinefunction(progress_callback):
                    await progress_callback(10)
                else:
                    progress_callback(10)
                logger.debug(f"[{task_id}] 发送进度更新: 10%")
            
            # 获取音频时长（直接使用原文件）
            duration = get_audio_duration(audio_path)
            logger.info(f"音频时长: {duration:.2f}秒")
            
            # 验证音频文件
            if duration < 0.5:
                logger.error(f"音频时长过短: {duration}秒，无法进行转录")
                raise Exception("音频时长过短，至少需要0.5秒的音频")
            
            logger.info(f"[{task_id}] 开始转录")
            
            # 使用与测试脚本完全相同的转录参数
            # 在线程池中运行同步的 model.generate，避免阻塞事件循环
            loop = asyncio.get_event_loop()
            
            # 创建一个任务来定期发送进度更新
            progress_task = None
            if progress_callback and duration > 30:  # 仅对超过30秒的音频启用
                async def send_periodic_progress():
                    """基于预计转录时间发送进度更新"""
                    # 获取转录速度比例配置，默认为10（转录时间约为音频时长的1/10）
                    speed_ratio = self.config.get("transcription", {}).get("transcription_speed_ratio", 10)
                    
                    # 计算预计转录时间（秒）
                    estimated_time = duration / speed_ratio
                    logger.info(f"[{task_id}] 预计转录时间: {estimated_time:.1f}秒 (音频时长: {duration:.1f}秒, 速度比例: 1/{speed_ratio})")
                    
                    # 开始时间
                    start_time = asyncio.get_event_loop().time()
                    progress = 10
                    
                    # 更新间隔：每5秒或预计时间的5%，取较小值
                    update_interval = min(5, estimated_time * 0.05)
                    
                    while progress < 90:
                        await asyncio.sleep(update_interval)
                        
                        # 根据已用时间计算进度
                        elapsed_time = asyncio.get_event_loop().time() - start_time
                        # 基于预计时间的进度（10%~90%之间）
                        time_based_progress = min(10 + (elapsed_time / estimated_time) * 80, 90)
                        
                        # 平滑进度增长，避免进度突变
                        progress = min(progress + 5, time_based_progress, 85)
                        
                        if asyncio.iscoroutinefunction(progress_callback):
                            await progress_callback(int(progress))
                        else:
                            progress_callback(int(progress))
                        logger.debug(f"[{task_id}] 发送进度更新: {int(progress)}% (已用时: {elapsed_time:.1f}秒)")
                
                progress_task = asyncio.create_task(send_periodic_progress())
            
            try:
                if self.concurrency_mode == "pool":
                    # 使用模型池进行推理
                    logger.debug(f"[{task_id}] 使用模型池处理")
                    result = await self.model_pool.generate_with_pool(
                        audio_path=audio_path,
                        batch_size_s=self.config["funasr"]["batch_size_s"],
                        hotword=hotword
                    )
                else:
                    # 使用线程锁保护模型访问，解决并发VAD错误
                    # Python版本的FunASR VAD不支持并发，需要序列化访问
                    def _generate_with_lock():
                        with self._model_lock:
                            logger.debug(f"[{task_id}] 获取模型锁，开始处理")
                            generate_kwargs = {
                                "input": audio_path,  # 直接使用原始音频文件
                                "batch_size_s": self.config["funasr"]["batch_size_s"],
                                "hotword": hotword,
                            }
                            threshold_s = self.config["funasr"].get("batch_size_threshold_s", 60)
                            if threshold_s != 60:
                                generate_kwargs["batch_size_threshold_s"] = threshold_s
                            result = self.model.generate(**generate_kwargs)
                            logger.debug(f"[{task_id}] 释放模型锁，处理完成")
                            return result
                    
                    # 在线程池中执行，但使用锁保护
                    result = await loop.run_in_executor(
                        None,  # 使用默认线程池
                        _generate_with_lock
                    )
            except Exception as model_error:
                error_msg = str(model_error)
                # 详细记录不同类型的错误
                if "VAD algorithm" in error_msg:
                    logger.error(f"VAD算法错误: {error_msg}")
                    logger.error(f"音频文件: {audio_path}, 时长: {duration}秒")
                    logger.error("可能原因: 音频质量问题、静音过多或格式不兼容")
                    raise Exception(
                        f"VAD算法处理失败，音频可能存在质量问题: {error_msg}"
                    ) from model_error
                elif "index" in error_msg and "out of bounds" in error_msg:
                    logger.error(f"索引越界错误: {error_msg}")
                    logger.error(f"音频文件: {audio_path}, 时长: {duration}秒")
                    logger.error("可能原因: 音频分段异常或模型状态不一致")
                    raise Exception(
                        f"音频分段处理失败，索引越界: {error_msg}"
                    ) from model_error
                elif "window size" in error_msg:
                    logger.error(f"音频处理窗口大小错误: {error_msg}")
                    logger.error(f"音频文件: {audio_path}, 时长: {duration}秒")
                    logger.error("可能原因: 音频文件损坏、格式不支持或音频过短")
                    raise Exception(
                        f"音频处理失败：窗口大小计算错误，请检查音频文件是否完整: {error_msg}"
                    ) from model_error
                elif "list index out of range" in error_msg:
                    logger.error(f"列表索引错误: {error_msg}")
                    logger.error(f"音频文件: {audio_path}, 时长: {duration}秒")
                    logger.error("可能原因: 模型返回结果异常或音频无法识别")
                    raise Exception(
                        f"音频识别失败，无法获取有效结果: {error_msg}"
                    ) from model_error
                else:
                    logger.error(f"模型处理错误: {error_msg}")
                    logger.error(f"音频文件: {audio_path}, 时长: {duration}秒")
                    raise
            finally:
                # 取消进度更新任务
                if progress_task:
                    progress_task.cancel()
                    try:
                        await progress_task
                    except asyncio.CancelledError:
                        pass

                # 主动释放一次推理占用的加速设备缓存
                release_accelerator_memory(tag=f"task-{task_id}", log_fn=logger.info)
            
            # 记录结果类型和结构，但不记录完整内容（避免日志过大）
            if isinstance(result, list):
                logger.debug(f"FunASR返回列表，长度: {len(result)}")
                if len(result) > 0:
                    logger.debug(f"第一个元素类型: {type(result[0])}")
            elif isinstance(result, dict):
                logger.debug(f"FunASR返回字典，键: {list(result.keys())}")
            else:
                logger.debug(f"FunASR返回未知类型: {type(result)}")
            
            # 更新进度
            if progress_callback:
                if asyncio.iscoroutinefunction(progress_callback):
                    await progress_callback(90)
                else:
                    progress_callback(90)
                logger.debug(f"[{task_id}] 发送进度更新: 90%")
            
            # 计算文件哈希
            from src.utils.file_utils import calculate_file_hash
            file_hash = await calculate_file_hash(audio_path)
            
            processing_time = time.time() - start_time
            
            # 根据输出格式处理结果
            if output_format == "srt":
                # SRT格式：不合并说话人，直接转换原始结果
                srt_content = self._generate_srt_from_raw_result(result, task_id=task_id)
                
                # 更新进度
                if progress_callback:
                    if asyncio.iscoroutinefunction(progress_callback):
                        await progress_callback(100)
                    else:
                        progress_callback(100)
                    logger.debug(f"[{task_id}] 发送进度更新: 100% (SRT格式)")
                
                logger.info(f"转录完成(SRT格式): 耗时{processing_time:.2f}秒")

                # 返回包含原始结果的字典，以便调用者可以保存缓存
                # segments: SRT 模式也携真 segments(与 JSON 同源解析), 缓存存真 segments
                # 才能支撑后续投影/重渲染 (T-B). SRT content 本身仍由 raw sentence_info 生成.
                return {
                    "format": "srt",
                    "content": srt_content,
                    "file_name": os.path.basename(audio_path),
                    "file_hash": file_hash,
                    "duration": duration,
                    "processing_time": processing_time,
                    "raw_result": result,  # 保存原始结果用于缓存
                    "segments": self._parse_and_merge_segments(result, task_id=task_id),
                }
            else:
                # JSON格式：canonical 句级 segments（合并视图在 serve 投影层）
                segments = self._parse_and_merge_segments(result, task_id=task_id)
                
                # 提取说话人列表
                speakers = sorted(list(set(seg.speaker for seg in segments)))
                
                # 构建转录结果
                transcription_result = TranscriptionResult(
                    task_id=task_id,
                    file_name=os.path.basename(audio_path),
                    file_hash=file_hash,
                    duration=duration,
                    segments=segments,
                    speakers=speakers,
                    processing_time=processing_time
                )
                
                # 更新进度
                if progress_callback:
                    if asyncio.iscoroutinefunction(progress_callback):
                        await progress_callback(100)
                    else:
                        progress_callback(100)
                    logger.debug(f"[{task_id}] 发送进度更新: 100% (JSON格式)")
                
                logger.info(f"转录完成: {len(segments)}个片段, {len(speakers)}个说话人, 耗时{processing_time:.2f}秒")
                
                # 返回包含原始结果的元组，以便调用者可以保存缓存
                return (transcription_result, result)
            
        except Exception as e:
            logger.error(f"转录失败: {e}")
            raise Exception(f"转录失败: {str(e)}") from e
        finally:
            if hotword_path:
                try:
                    os.unlink(hotword_path)
                except OSError as err:
                    logger.error(
                        "FUNASR-HOTWORD-FILE cleanup failed task_id={} err={}",
                        task_id,
                        err,
                    )
                    raise
    
    def _validated_funasr_sentences(
        self,
        result: Any,
        task_id: Optional[str] = None,
        *,
        log_empty: bool = True,
    ) -> List[Dict[str, Any]]:
        """校验 FunASR 顶层结果；明确空文本或显式空句列表可作为合法空结果。"""
        def invalid(reason: str) -> None:
            logger.error("FunASR result invalid_shape: task_id={} state=invalid_shape", task_id or "unknown")
            raise ValueError(f"FunASR result invalid-shape: {reason}")

        if isinstance(result, list):
            if not result:
                if log_empty:
                    logger.warning("FUNASR-EMPTY-RESULT: task_id={}", task_id or "unknown")
                return []
            result_data = result[0]
        elif isinstance(result, dict):
            result_data = result
        else:
            invalid("top-level result must be an object or list")
        if not isinstance(result_data, dict):
            invalid("first result must be an object")

        text_present = "text" in result_data
        raw_text = result_data.get("text")
        if text_present and not isinstance(raw_text, str):
            invalid("text must be a string")
        empty_text = text_present and not raw_text.strip()
        if "sentence_info" not in result_data:
            if not empty_text:
                invalid("missing sentence_info")
            sentences = []
        else:
            sentences = result_data["sentence_info"]
            if not isinstance(sentences, list):
                invalid("sentence_info must be a list")
            if not sentences and text_present and not empty_text:
                invalid("non-empty text has no sentence entries")

        if not sentences and log_empty:
            state = "empty_text" if text_present else "empty_sentence_info"
            logger.info("FunASR result empty_result: task_id={} state={}", task_id or "unknown", state)
        return sentences

    def _parse_and_merge_segments(
        self,
        result: Any,
        task_id: Optional[str] = None,
    ) -> List[TranscriptionSegment]:
        """解析 FunASR 结果为句级 segments（canonical 真值）.

        同说话人相邻句合并已迁到 serve 投影层 ``merge_segments_view``
        （见 result_projection / issue #1）; 本方法只解析 sentence_info，
        时间戳全部保留测量值进缓存。方法名历史遗留，语义已是 parse-only.
        """
        segments: List[TranscriptionSegment] = []
        sentences = self._validated_funasr_sentences(result, task_id=task_id)
        logger.info(f"找到 {len(sentences)} 个句子片段")

        for sentence in sentences:
            # 提取时间戳（毫秒转秒）
            start_time = sentence.get('start', 0) / 1000.0
            end_time = sentence.get('end', 0) / 1000.0

            text = sentence.get('text', '').strip()

            # 提取说话人 - 使用 Speaker1, Speaker2 格式
            speaker_id = sentence.get('spk', 0)
            if isinstance(speaker_id, int):
                speaker = f"Speaker{speaker_id + 1}"
            else:
                speaker = "Speaker1"

            if text:  # 只添加非空文本
                segments.append(TranscriptionSegment(
                    start_time=round(start_time, 2),
                    end_time=round(end_time, 2),
                    text=text,
                    speaker=speaker,
                ))

        logger.info(f"最终生成 {len(segments)} 个句级转录片段（合并在 serve 投影层）")
        return segments

    def _generate_srt_from_raw_result(
        self,
        result: Any,
        task_id: Optional[str] = None,
    ) -> str:
        """Render SRT from validated FunASR sentences without logging recognition text."""
        srt_lines = []
        sentences = self._validated_funasr_sentences(
            result,
            task_id=task_id,
            log_empty=False,
        )
        logger.info(f"生成SRT: {len(sentences)} 个句子片段")

        # 生成SRT格式
        for idx, sentence in enumerate(sentences, 1):
            # 提取时间戳（毫秒转秒）
            start_ms = sentence.get('start', 0)
            end_ms = sentence.get('end', 0)

            # 转换为SRT时间格式 (HH:MM:SS,mmm)
            start_time = self._ms_to_srt_time(start_ms)
            end_time = self._ms_to_srt_time(end_ms)

            # 提取文本
            text = sentence.get('text', '').strip()

            # 提取说话人
            speaker_id = sentence.get('spk', 0)
            if isinstance(speaker_id, int):
                speaker = f"Speaker{speaker_id + 1}"
            else:
                speaker = "Speaker1"

            if text:  # 只添加非空文本
                # SRT格式：序号 -> 时间 -> 文本
                srt_lines.append(f"{idx}")
                srt_lines.append(f"{start_time} --> {end_time}")
                srt_lines.append(f"{speaker}:{text}")
                srt_lines.append("")  # 空行分隔

        return "\n".join(srt_lines)

    def _ms_to_srt_time(self, milliseconds: int) -> str:
        """将毫秒四舍五入为整数后转换成 SRT 时间格式。"""
        total_ms = round(milliseconds)
        hours, remainder = divmod(total_ms, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        seconds, ms = divmod(remainder, 1_000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


# 全局转录器实例（延迟初始化）
transcriber = None

def get_transcriber():
    """获取全局转录器实例（延迟初始化）"""
    global transcriber
    if transcriber is None:
        transcriber = FunASRTranscriber()
    return transcriber
