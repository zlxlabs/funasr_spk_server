"""Qwen3 共享音频格式准备 (audio_prep) 单测 — worker 进程与 InProc 池共用的唯一入口.

覆盖:
1. SHERPA_SUPPORTED_EXTENSIONS 契约 ({.wav,.flac,.ogg,.mp3,.opus} 跳过 ffmpeg 红线)
2. prepare_qwen3_audio_input: 支持格式透传 / 非支持格式转码 + 原始文件 hash /
   转码失败回退 + QWEN3-AUDIO-PREP-CONVERT-FAILED / 退出含异常清理临时 wav /
   event loop 内调用 (InProc 路径) 不炸 asyncio.run
3. apply_prepared_identity: 结果 file_name / file_hash 回填原始上传文件
"""
from __future__ import annotations

import hashlib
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
    converted = tmp_path / "audio.converted.wav"

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"WAV DATA")
        return output_path

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        with prepare_qwen3_audio_input(str(audio)) as prepared:
            assert prepared.actual_audio_path == str(converted)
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
    converted = tmp_path / "a.converted.wav"

    def fake_convert(inp, output_path=None):
        Path(output_path).write_bytes(b"W")
        return output_path

    with patch("src.utils.file_utils.convert_to_wav", side_effect=fake_convert):
        with pytest.raises(RuntimeError, match="transcribe 炸了"):
            with prepare_qwen3_audio_input(str(audio)) as prepared:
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
