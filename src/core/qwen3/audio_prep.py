"""Qwen3 共享音频格式准备 — multi-process worker 与 InProc 池共用的唯一入口.

历史教训 (docs/开发/archive/spk-over-detect-归因调研结果.md): cd578a8 把 mp3 一并
ffmpeg 转 wav, 改变 audio 字节 → 触发 FastClustering over-detect
(60min-2spk → 4 spk)。audio_io.load_audio_mono_16k (libsndfile + librosa
fallback) 能直读 {wav, flac, ogg, mp3, opus}, 一律跳过 ffmpeg; 其余格式
(m4a/aac/mp4/mov/webm) 才转临时 .converted.wav。

模型输入可以转码, 但结果 file_name / file_hash 必须始终指向原始上传文件
(缓存 key 依据), 由 apply_prepared_identity 统一回填。

两个消费者:
- src/core/qwen3_worker_process.py (multi-process worker, 同步 prepare_qwen3_audio_input)
- src/core/qwen3_inproc_pool.py:Qwen3InProcPool.transcribe
  (asyncio loop, async_prepare_qwen3_audio_input, 不阻塞 event loop)
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import os
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Iterator, Optional

from loguru import logger

# audio_io / librosa (libsndfile + librosa fallback) 能直读、禁止 ffmpeg 预转码的格式。
# 常量名 SHERPA_SUPPORTED_EXTENSIONS 为兼容既有调用方与测试保留。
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


def _make_unique_converted_wav_path(audio_path: str) -> str:
    """同目录独占临时 wav：`<stem>.<uuid12>.converted.wav`，每次调用路径不同。

    仍以 `.converted.wav` 结尾，供 lease 清理按 `<stem>*.converted.wav` 回收。
    并发处理同一文件（或同 stem 不同后缀）时不会互相覆盖，先退出的 cleanup
    也不会删掉另一方的文件。
    """
    source = Path(audio_path)
    token = uuid.uuid4().hex[:12]
    return str(source.with_name(f"{source.stem}.{token}.converted.wav"))


def _note_convert_failed(prepared: PreparedAudioInput, audio_path: str, conv_err: Exception) -> None:
    """转码失败：先清掉可能已写出的半截文件，再告警；调用方保持原路径。"""
    prepared.cleanup()
    logger.warning(
        f"QWEN3-AUDIO-PREP-CONVERT-FAILED: audio 转换失败 (将尝试直接读原文件): "
        f"{os.path.basename(audio_path)}: {conv_err}"
    )


def _hash_original_file(audio_path: str) -> str:
    """计算原始文件 hash。同步 worker 直接 asyncio.run。

    calculate_file_hash 是 async (aiofiles)。若调用时已有 running loop,
    丢到旁线线程起独立 loop, 不嵌套 asyncio.run。InProc 池不走这里,
    改由 async_prepare_qwen3_audio_input 原生 await calculate_file_hash。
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
    """同步音频格式准备上下文 — multi-process worker 入口.

    audio_io / librosa 可直读格式原样透传 (不调 convert_to_wav); 其余格式 ffmpeg 转到
    每次调用唯一的 `<stem>.<uuid12>.converted.wav`, 保留原始文件 hash,
    退出 (含异常) 时删除临时 wav。转码失败先 cleanup 半截文件, 再打
    QWEN3-AUDIO-PREP-CONVERT-FAILED 告警并回退原路径
    (既有 worker 语义: 转码失败不致命, 交给 audio_io.load_audio_mono_16k 兜底)。
    InProc 池走 async_prepare_qwen3_audio_input, 本函数留给同步 worker。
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

            prepared.converted_wav_path = _make_unique_converted_wav_path(audio_path)
            convert_to_wav(audio_path, output_path=prepared.converted_wav_path)
            prepared.actual_audio_path = prepared.converted_wav_path
            logger.info(
                f"Qwen3 audio 转换 wav 成功: {os.path.basename(audio_path)} → "
                f"{os.path.basename(prepared.converted_wav_path)}"
            )
        except Exception as conv_err:
            _note_convert_failed(prepared, audio_path, conv_err)
    try:
        yield prepared
    finally:
        prepared.cleanup()


@asynccontextmanager
async def async_prepare_qwen3_audio_input(
    audio_path: str,
) -> AsyncIterator[PreparedAudioInput]:
    """异步音频格式准备 — Qwen3InProcPool.transcribe 专用, 不阻塞 event loop。

    与 prepare_qwen3_audio_input 共用 SHERPA_SUPPORTED_EXTENSIONS 和唯一临时路径。
    非支持格式: 原生 await calculate_file_hash, 转码走
    asyncio.to_thread(convert_to_wav)。失败同样先 cleanup 半截文件再打
    QWEN3-AUDIO-PREP-CONVERT-FAILED, actual_audio_path 保持原路径。
    退出 (含异常) 删除临时 wav。同步 worker 仍用 prepare_qwen3_audio_input。
    """
    from src.utils.file_utils import calculate_file_hash, convert_to_wav

    audio_ext = os.path.splitext(audio_path)[1].lower()
    prepared = PreparedAudioInput(
        original_audio_path=audio_path, actual_audio_path=audio_path
    )
    if audio_ext not in SHERPA_SUPPORTED_EXTENSIONS:
        if os.path.isfile(audio_path):
            prepared.original_file_hash = await calculate_file_hash(audio_path)
        try:
            prepared.converted_wav_path = _make_unique_converted_wav_path(audio_path)
            await asyncio.to_thread(
                convert_to_wav, audio_path, output_path=prepared.converted_wav_path
            )
            prepared.actual_audio_path = prepared.converted_wav_path
            logger.info(
                f"Qwen3 audio 转换 wav 成功: {os.path.basename(audio_path)} → "
                f"{os.path.basename(prepared.converted_wav_path)}"
            )
        except Exception as conv_err:
            _note_convert_failed(prepared, audio_path, conv_err)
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
