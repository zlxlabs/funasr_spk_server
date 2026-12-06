"""Qwen3 共享音频格式准备 — multi-process worker 与 InProc 池共用的唯一入口.

历史教训 (docs/开发/archive/spk-over-detect-归因调研结果.md): cd578a8 把 mp3 一并
ffmpeg 转 wav, 改变 audio 字节 → 触发 sherpa FastClustering over-detect
(60min-2spk → 4 spk)。sherpa diarize 内部 _load_audio_mono_16k (libsndfile +
librosa fallback) 能直读 {wav, flac, ogg, mp3, opus}, 一律跳过 ffmpeg; 其余格式
(m4a/aac/mp4/mov/webm) 才转临时 .converted.wav。

模型输入可以转码, 但结果 file_name / file_hash 必须始终指向原始上传文件
(缓存 key 依据), 由 apply_prepared_identity 统一回填。

两个消费者:
- src/core/qwen3_worker_process.py (multi-process worker, 同步上下文)
- src/core/qwen3_inproc_pool.py:Qwen3InProcPool.transcribe (asyncio loop 内)
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from loguru import logger

# sherpa diarize (libsndfile + librosa fallback) 能直读、禁止 ffmpeg 预转码的格式。
# 改动这个集合前必读 spk-over-detect 归因调研: 转码改变音频字节会改变聚类行为。
SHERPA_SUPPORTED_EXTENSIONS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".opus"})


@dataclass
class PreparedAudioInput:
    """prepare_qwen3_audio_input 的产物 — 模型输入路径 + 原始上传文件身份.

    actual_audio_path 是喂给模型的路径 (非支持格式为 .converted.wav);
    original_file_hash 是原始上传字节的 hash (calculate_file_hash 同语义),
    转码发生时由 apply_prepared_identity 回填结果; 未转码为 None (结果 hash
    保持模型自算值)。cleanup() 幂等删除临时 wav。
    """

    original_audio_path: str
    actual_audio_path: str
    original_file_hash: Optional[str] = None
    converted_wav_path: Optional[str] = None

    @property
    def original_basename(self) -> str:
        return os.path.basename(self.original_audio_path)

    def cleanup(self) -> None:
        """删除转码临时 wav (幂等, 文件不存在时静默)。"""
        if self.converted_wav_path is None:
            return
        path, self.converted_wav_path = self.converted_wav_path, None
        try:
            os.remove(path)
            logger.debug(f"Qwen3 audio 临时 wav 已清理: {path}")
        except FileNotFoundError:
            pass


def _hash_original_file(audio_path: str) -> str:
    """计算原始文件 hash, 同步与 asyncio loop 两种上下文都可用.

    calculate_file_hash 是 async (aiofiles); worker 进程直接 asyncio.run,
    InProc 池已在 event loop 内 — 丢到旁线线程起独立 loop, 不嵌套不阻塞。
    """
    from src.utils.file_utils import calculate_file_hash

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(calculate_file_hash(audio_path))
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(calculate_file_hash(audio_path))).result()


@contextmanager
def prepare_qwen3_audio_input(audio_path: str) -> Iterator[PreparedAudioInput]:
    """共享音频格式准备上下文 — worker 进程与 Qwen3InProcPool 唯一入口.

    sherpa-supported 格式原样透传 (不调 convert_to_wav); 其余格式 ffmpeg 转
    <stem>.converted.wav, 保留原始文件 hash, 退出 (含异常) 时删除临时 wav。
    转码失败打 QWEN3-AUDIO-PREP-CONVERT-FAILED 告警并回退原路径
    (既有 worker 语义: 转码失败不致命, 交给 _load_audio_mono_16k 兜底)。
    """
    audio_ext = os.path.splitext(audio_path)[1].lower()
    prepared = PreparedAudioInput(
        original_audio_path=audio_path, actual_audio_path=audio_path
    )
    if audio_ext not in SHERPA_SUPPORTED_EXTENSIONS:
        # pool 已把原始上传字节复制到 audio_path; 模型输入可以转码, 但结果/cache
        # hash 必须仍指向原始字节。无文件的旧单测 fake 路径不进入真实转录。
        if os.path.isfile(audio_path):
            prepared.original_file_hash = _hash_original_file(audio_path)
        try:
            from src.utils.file_utils import convert_to_wav

            prepared.converted_wav_path = audio_path.rsplit(".", 1)[0] + ".converted.wav"
            convert_to_wav(audio_path, output_path=prepared.converted_wav_path)
            prepared.actual_audio_path = prepared.converted_wav_path
            logger.info(
                f"Qwen3 audio 转换 wav 成功: {os.path.basename(audio_path)} → "
                f"{os.path.basename(prepared.converted_wav_path)}"
            )
        except Exception as conv_err:
            logger.warning(
                f"QWEN3-AUDIO-PREP-CONVERT-FAILED: audio 转换失败 (将尝试直接读原文件): "
                f"{os.path.basename(audio_path)}: {conv_err}"
            )
            prepared.converted_wav_path = None
    try:
        yield prepared
    finally:
        prepared.cleanup()


def apply_prepared_identity(
    result,
    prepared: PreparedAudioInput,
    output_format: str,
    file_name: Optional[str] = None,
):
    """把转录结果的 file_name / file_hash 回填为原始上传文件身份.

    file_name 缺省用 prepared.original_basename (InProc 池路径即原始路径);
    worker 场景传 source_audio_path 的 basename (池派发后 audio_path 是 uuid 副本)。
    file_hash 仅在转码发生 (original_file_hash 非 None) 时回填, 未转码保持模型
    自算值。JSON 元组 (TranscriptionResult, raw) 与 SRT dict 两种形态都支持。
    """
    name = file_name if file_name is not None else prepared.original_basename
    if output_format == "srt":
        if isinstance(result, dict) and "file_name" in result:
            result["file_name"] = name
        if (
            prepared.original_file_hash is not None
            and isinstance(result, dict)
            and "file_hash" in result
        ):
            result["file_hash"] = prepared.original_file_hash
        return result
    if isinstance(result, tuple) and len(result) == 2:
        tres, _raw = result
        if hasattr(tres, "file_name"):
            tres.file_name = name
        if prepared.original_file_hash is not None and hasattr(tres, "file_hash"):
            tres.file_hash = prepared.original_file_hash
    return result
