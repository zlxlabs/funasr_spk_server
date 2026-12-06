"""Qwen3 共享音频格式准备 (audio_prep) 单测 — worker 进程与 InProc 池共用的唯一入口.

覆盖:
1. SHERPA_SUPPORTED_EXTENSIONS 契约 ({.wav,.flac,.ogg,.mp3,.opus} 跳过 ffmpeg 红线)
2. prepare_qwen3_audio_input: 支持格式透传 / 非支持格式转码 + 原始文件 hash /
   转码失败回退 + QWEN3-AUDIO-PREP-CONVERT-FAILED / 退出含异常清理临时 wav /
   event loop 内调用 (InProc 路径) 不炸 asyncio.run
3. apply_prepared_identity: 结果 file_name / file_hash 回填原始上传文件
"""
from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from loguru import logger

from src.core.qwen3.audio_prep import (
    SHERPA_SUPPORTED_EXTENSIONS,
    PreparedAudioInput,
    apply_prepared_identity,
    prepare_qwen3_audio_input,
)
from src.models.schemas import TranscriptionResult, TranscriptionSegment


def _md5(path) -> str:
    """与 src.utils.file_utils.calculate_file_hash 同语义 (MD5) 的本地速算."""
    digest = hashlib.md5()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def _fake_json_result(task_id: str, file_name: str, file_hash: str):
    return (
        TranscriptionResult(
            task_id=task_id,
            file_name=file_name,
            file_hash=file_hash,
            duration=1.0,
            segments=[
                TranscriptionSegment(start_time=0.0, end_time=1.0, text="x", speaker="Speaker1")
            ],
            speakers=["Speaker1"],
            processing_time=0.01,
        ),
        {"engine": "qwen3"},
    )


# ==================== SHERPA_SUPPORTED_EXTENSIONS 红线 ====================


def test_supported_extensions_contract():
    """锁定跳过 ffmpeg 的格式集合 — 改动须先过 over-detect 归因调研 (spk-over-detect)."""
    assert SHERPA_SUPPORTED_EXTENSIONS == {".wav", ".flac", ".ogg", ".mp3", ".opus"}


@pytest.mark.parametrize("ext", [".wav", ".flac", ".ogg", ".mp3", ".opus"])
def test_supported_format_passthrough_never_converts(tmp_path, ext):
    """sherpa-supported 格式: 不调 convert_to_wav, 原路径透传, 不算原始 hash."""
    audio = tmp_path / f"audio{ext}"
    audio.write_bytes(b"BYTES")
    with patch("src.utils.file_utils.convert_to_wav") as mock_conv:
        with prepare_qwen3_audio_input(str(audio)) as prepared:
            assert prepared.actual_audio_path == str(audio)
            assert prepared.original_file_hash is None
            assert prepared.converted_wav_path is None
    mock_conv.assert_not_called()


def test_uppercase_mp3_passthrough(tmp_path):
    audio = tmp_path / "AUDIO.MP3"
    audio.write_bytes(b"BYTES")
    with patch("src.utils.file_utils.convert_to_wav") as mock_conv:
        with prepare_qwen3_audio_input(str(audio)) as prepared:
            assert prepared.actual_audio_path == str(audio)
    mock_conv.assert_not_called()


# ==================== 非支持格式: 转码 + 原始文件身份 ====================


@pytest.mark.parametrize("ext", [".m4a", ".aac", ".mp4", ".mov", ".webm"])
def test_unsupported_format_converts_and_hashes_original(tmp_path, ext):
    """m4a/aac/mp4/mov/webm: 转 .converted.wav, hash 指向原始上传字节, 退出即删临时 wav."""
    audio = tmp_path / f"audio{ext}"
    audio.write_bytes(b"ORIGINAL BYTES")

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"WAV DATA")
        return output_path

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        with prepare_qwen3_audio_input(str(audio)) as prepared:
            assert prepared.actual_audio_path.endswith(".converted.wav")
            assert prepared.actual_audio_path != str(audio)
            converted = Path(prepared.actual_audio_path)
            assert prepared.original_file_hash == _md5(audio)
            assert converted.exists(), "with 块内临时 wav 必须存在"
    assert not converted.exists(), "退出 (正常路径) 后临时 wav 必须删除"


def test_convert_failure_logs_marker_and_falls_back_to_original(tmp_path):
    """转码失败: 打 QWEN3-AUDIO-PREP-CONVERT-FAILED 告警并回退原路径 (既有 worker 语义)."""
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"X")
    sink = StringIO()
    handler_id = logger.add(sink, level="WARNING")
    try:
        with patch(
            "src.utils.file_utils.convert_to_wav",
            side_effect=RuntimeError("ffmpeg 炸了"),
        ):
            with prepare_qwen3_audio_input(str(audio)) as prepared:
                assert prepared.actual_audio_path == str(audio)
                assert prepared.converted_wav_path is None
                assert prepared.original_file_hash == _md5(audio)
    finally:
        logger.remove(handler_id)
    assert "QWEN3-AUDIO-PREP-CONVERT-FAILED" in sink.getvalue()


def test_nonexistent_unsupported_path_skips_hash(tmp_path):
    """无文件的 fake 路径 (旧单测形态): 不算 hash, 转码仍按契约执行."""
    fake = str(tmp_path / "nothere.m4a")
    with patch(
        "src.utils.file_utils.convert_to_wav",
        side_effect=lambda inp, output_path=None: output_path,
    ) as mock_conv:
        with prepare_qwen3_audio_input(fake) as prepared:
            assert prepared.original_file_hash is None
            assert prepared.actual_audio_path.endswith(".converted.wav")
    mock_conv.assert_called_once()


def test_temp_wav_removed_when_body_raises(tmp_path):
    """with 块体抛异常 (模拟 transcribe 炸) → 临时 wav 仍被清理."""
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"X")

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"W")
        return output_path

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        with pytest.raises(RuntimeError, match="transcribe 炸了"):
            with prepare_qwen3_audio_input(str(audio)) as prepared:
                converted = Path(prepared.actual_audio_path)
                assert converted.exists()
                raise RuntimeError("transcribe 炸了")
    assert not converted.exists(), "异常退出后临时 wav 必须删除"


def test_cleanup_idempotent(tmp_path):
    """cleanup() 幂等: 重复调用不抛错 (FileNotFoundError 已吞)."""
    prepared = PreparedAudioInput(
        original_audio_path="/tmp/x.m4a",
        actual_audio_path="/tmp/x.converted.wav",
        converted_wav_path="/tmp/definitely-not-here.converted.wav",
    )
    prepared.cleanup()
    prepared.cleanup()
    assert prepared.converted_wav_path is None


async def test_prepare_inside_running_event_loop_hashes_original(tmp_path):
    """InProc 池在 event loop 内调用 prepare: 原始文件 hash 走旁线线程, 不炸 asyncio.run."""
    audio = tmp_path / "loop.m4a"
    audio.write_bytes(b"LOOP BYTES")

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"W")
        return output_path

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        with prepare_qwen3_audio_input(str(audio)) as prepared:
            assert prepared.original_file_hash == _md5(audio)


def test_concurrent_prepare_same_m4a_keeps_survivor_wav(tmp_path):
    """同一 .m4a 并发两次准备：临时 wav 路径互不相同，先退出一方不得删掉另一方的文件。"""
    audio = tmp_path / "same.m4a"
    audio.write_bytes(b"ORIGINAL BYTES")
    both_inside = threading.Barrier(2)
    first_left = threading.Event()
    seen = {}
    errors = []

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"WAV")
        return output_path

    def run_first():
        try:
            with prepare_qwen3_audio_input(str(audio)) as prepared:
                seen["first"] = prepared.actual_audio_path
                both_inside.wait(timeout=3)
        except Exception as exc:
            errors.append(exc)
            both_inside.abort()
        finally:
            first_left.set()

    def run_second():
        try:
            with prepare_qwen3_audio_input(str(audio)) as prepared:
                seen["second"] = prepared.actual_audio_path
                both_inside.wait(timeout=3)
                assert first_left.wait(timeout=3)
                assert Path(prepared.actual_audio_path).exists(), (
                    "先退出一方清理后，另一方的临时 wav 必须仍在"
                )
                assert not Path(seen["first"]).exists()
        except Exception as exc:
            errors.append(exc)
            both_inside.abort()

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        threads = [
            threading.Thread(target=run_first),
            threading.Thread(target=run_second),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive(), "并发准备超时（可能互相死锁）"
    assert not errors, errors
    assert seen["first"] != seen["second"]
    assert seen["first"].endswith(".converted.wav")
    assert seen["second"].endswith(".converted.wav")
    assert not list(tmp_path.glob("*.converted.wav"))


def test_convert_partial_file_removed_and_logs_marker(tmp_path):
    """convert_to_wav 写出半截文件后抛异常：半截文件必须删除，告警含失败标记。"""
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"X")
    partials = []

    def fake_convert(inp, output_path=None):
        path = Path(output_path)
        path.write_bytes(b"PARTIAL")
        partials.append(path)
        raise RuntimeError("ffmpeg 写到一半炸了")

    sink = StringIO()
    handler_id = logger.add(sink, level="WARNING")
    try:
        with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
            with prepare_qwen3_audio_input(str(audio)) as prepared:
                assert prepared.actual_audio_path == str(audio)
                assert prepared.converted_wav_path is None
                assert prepared.original_file_hash == _md5(audio)
    finally:
        logger.remove(handler_id)
    assert partials, "convert_to_wav 必须被调用并写出半截文件"
    assert not partials[0].exists(), "半截临时 wav 必须删除"
    assert not list(tmp_path.glob("*.converted.wav"))
    assert "QWEN3-AUDIO-PREP-CONVERT-FAILED" in sink.getvalue()


async def test_async_concurrent_prepare_same_m4a_keeps_survivor_wav(tmp_path):
    """异步入口同样：并发两次准备同一 .m4a，先退出不破坏后退出的临时 wav。"""
    from src.core.qwen3.audio_prep import async_prepare_qwen3_audio_input

    audio = tmp_path / "same.m4a"
    audio.write_bytes(b"ORIGINAL BYTES")
    both_inside = asyncio.Event()
    entered = {"n": 0}
    first_left = asyncio.Event()
    seen = {}

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"WAV")
        return output_path

    async def run_first():
        async with async_prepare_qwen3_audio_input(str(audio)) as prepared:
            seen["first"] = prepared.actual_audio_path
            entered["n"] += 1
            if entered["n"] == 2:
                both_inside.set()
            await both_inside.wait()
        first_left.set()

    async def run_second():
        async with async_prepare_qwen3_audio_input(str(audio)) as prepared:
            seen["second"] = prepared.actual_audio_path
            entered["n"] += 1
            if entered["n"] == 2:
                both_inside.set()
            await both_inside.wait()
            await first_left.wait()
            assert Path(prepared.actual_audio_path).exists(), (
                "先退出一方清理后，另一方的临时 wav 必须仍在"
            )
            assert not Path(seen["first"]).exists()

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        await asyncio.wait_for(asyncio.gather(run_first(), run_second()), timeout=5)
    assert seen["first"] != seen["second"]
    assert seen["first"].endswith(".converted.wav")
    assert seen["second"].endswith(".converted.wav")
    assert not list(tmp_path.glob("*.converted.wav"))


async def test_async_convert_partial_file_removed_and_logs_marker(tmp_path):
    """异步转码写出半截文件后失败：同样先清掉半截文件再打失败标记。"""
    from src.core.qwen3.audio_prep import async_prepare_qwen3_audio_input

    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"X")
    partials = []

    def fake_convert(inp, output_path=None):
        path = Path(output_path)
        path.write_bytes(b"PARTIAL")
        partials.append(path)
        raise RuntimeError("ffmpeg 写到一半炸了")

    sink = StringIO()
    handler_id = logger.add(sink, level="WARNING")
    try:
        with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
            async with async_prepare_qwen3_audio_input(str(audio)) as prepared:
                assert prepared.actual_audio_path == str(audio)
                assert prepared.converted_wav_path is None
                assert prepared.original_file_hash == _md5(audio)
    finally:
        logger.remove(handler_id)
    assert partials and not partials[0].exists()
    assert "QWEN3-AUDIO-PREP-CONVERT-FAILED" in sink.getvalue()


async def test_async_prepare_convert_wait_does_not_block_event_loop(tmp_path):
    """convert_to_wav 在工作线程阻塞时，同一 event loop 上的其他协程仍能推进。"""
    from src.core.qwen3.audio_prep import async_prepare_qwen3_audio_input

    audio = tmp_path / "block.m4a"
    audio.write_bytes(b"ORIGINAL")
    entered = threading.Event()
    progressed = threading.Event()
    observed = {}

    def blocking_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"WAV")
        entered.set()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not progressed.is_set():
            time.sleep(0.01)
        observed["during_block"] = progressed.is_set()
        return output_path

    async def watcher():
        while not entered.is_set():
            await asyncio.sleep(0.005)
        progressed.set()

    watcher_task = asyncio.create_task(watcher())
    with patch("src.utils.file_utils.convert_to_wav", side_effect=blocking_convert):
        async with async_prepare_qwen3_audio_input(str(audio)) as prepared:
            assert prepared.actual_audio_path.endswith(".converted.wav")
            assert prepared.actual_audio_path != str(audio)
    await watcher_task
    assert observed.get("during_block") is True


# ==================== apply_prepared_identity (结果身份回填) ====================


def _make_prepared(tmp_path, with_hash=True):
    return PreparedAudioInput(
        original_audio_path=str(tmp_path / "upload.m4a"),
        actual_audio_path=str(tmp_path / "upload.converted.wav"),
        original_file_hash="original-hash" if with_hash else None,
        converted_wav_path=str(tmp_path / "upload.converted.wav"),
    )


class TestApplyPreparedIdentity:
    def test_json_tuple_rewrites_name_and_hash(self, tmp_path):
        prepared = _make_prepared(tmp_path)
        result = _fake_json_result("t1", "upload.converted.wav", "converted-hash")
        out = apply_prepared_identity(result, prepared, "json")
        assert out[0].file_name == "upload.m4a"
        assert out[0].file_hash == "original-hash"

    def test_srt_dict_rewrites_name_and_hash(self, tmp_path):
        prepared = _make_prepared(tmp_path)
        srt = {
            "format": "srt",
            "content": "1\n...",
            "file_name": "upload.converted.wav",
            "file_hash": "converted-hash",
            "duration": 1.0,
        }
        out = apply_prepared_identity(srt, prepared, "srt")
        assert out["file_name"] == "upload.m4a"
        assert out["file_hash"] == "original-hash"

    def test_no_conversion_keeps_result_hash(self, tmp_path):
        """未转码 (hash None) → 只改写 file_name, file_hash 保持模型计算值."""
        prepared = _make_prepared(tmp_path, with_hash=False)
        result = _fake_json_result("t1", "episode.wav", "model-hash")
        out = apply_prepared_identity(result, prepared, "json")
        assert out[0].file_name == "upload.m4a"
        assert out[0].file_hash == "model-hash"

    def test_worker_source_basename_override(self, tmp_path):
        """worker 场景: file_name 显式传 source_audio_path basename (覆盖 prepared 默认)."""
        prepared = _make_prepared(tmp_path)
        result = _fake_json_result("t1", "uuid.converted.wav", "h")
        out = apply_prepared_identity(
            result, prepared, "json", file_name="my_podcast.m4a"
        )
        assert out[0].file_name == "my_podcast.m4a"
