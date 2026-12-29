"""Verify canonical segments survive storage and feed both JSON and SRT views."""
from __future__ import annotations

import json
from typing import List
from unittest.mock import patch, AsyncMock, MagicMock

import aiosqlite
import pytest

from src.core.database import DatabaseManager
from src.core.qwen3.asr import ASRResult
from src.models.schemas import TranscriptionResult, TranscriptionSegment


# ==================== 测试桩 ====================

def _fake_asr_result(text: str = "你好啊我是说话人一你好啊我是说话人二", duration: float = 10.0) -> ASRResult:
    return ASRResult(
        text=text,
        items=[],
        chunks=[],
        duration=duration,
        elapsed=1.0,
        rtf=0.1,
        peak_rss_mb=3500.0,
        rss_delta_mb=1500.0,
    )


def _fake_turns() -> List[dict]:
    return [
        {"start": 0.0, "end": 5.0, "speaker": 0},
        {"start": 5.0, "end": 10.0, "speaker": 1},
    ]


@pytest.fixture
def qwen3_transcriber():
    from src.core.qwen3_transcriber import Qwen3DiarizeTranscriber
    return Qwen3DiarizeTranscriber(
        asr_model_dir="/fake/qwen3-asr",
        segmentation_model="/fake/seg.onnx",
        embedding_model="/fake/emb.onnx",
    )


# ==================== 1. qwen3 SRT 模式返回携真 segments ====================


class TestQwen3SrtCarriesSegments:
    @pytest.mark.asyncio
    async def test_srt_dict_contains_real_segments(self, qwen3_transcriber, tmp_path):
        audio = tmp_path / "x.wav"
        audio.write_bytes(b"\x00")
        with patch("src.core.qwen3_transcriber.decode_audio_16k", return_value=MagicMock(samples=[])), \
             patch("src.core.qwen3_transcriber.run_asr", return_value=_fake_asr_result()), \
             patch("src.core.qwen3_transcriber.run_diarization_dispatched", return_value=_fake_turns()), \
             patch("src.core.qwen3_transcriber.build_engine", return_value=object()), \
             patch("src.core.qwen3_transcriber.calculate_file_hash", new=AsyncMock(return_value="h")):
            ret = await qwen3_transcriber.transcribe(
                audio_path=str(audio), task_id="t", output_format="srt",
            )
        assert ret["format"] == "srt"
        segments = ret.get("segments")
        assert segments, "SRT 模式返回 dict 必须携真 segments (T-B 修复 + T-A 投影地基)"
        assert all(isinstance(s, TranscriptionSegment) for s in segments)
        # segments 与 SRT content 同源: 文本拼接覆盖完整 ASR
        full = "".join(s.text for s in segments)
        assert full == "你好啊我是说话人一你好啊我是说话人二"


# ==================== 2. task_manager SRT 模式缓存存真 segments ====================


class TestTaskManagerSrtCachesRealSegments:
    @pytest.mark.asyncio
    async def test_srt_result_saved_with_real_segments(self, tmp_path):
        from src.core.task_manager import TaskManager
        from src.models.schemas import TranscriptionTask

        mgr = TaskManager()
        task = TranscriptionTask(
            task_id="srt1",
            file_name="x.wav",
            file_path=str(tmp_path / "x.wav"),
            file_size=100,
            file_hash="h-srt",
            engine="qwen3",
            output_format="srt",
        )
        mgr.tasks["srt1"] = task
        (tmp_path / "x.wav").write_bytes(b"\x00" * 100)

        real_segments = [
            TranscriptionSegment(start_time=0.0, end_time=5.0, text="你好", speaker="Speaker1"),
            TranscriptionSegment(start_time=5.0, end_time=10.0, text="再见", speaker="Speaker2"),
        ]
        source = TranscriptionResult(
            task_id="srt1", file_name="x.wav", file_hash="h-srt", duration=10,
            processing_time=.5, speakers=["Speaker1", "Speaker2"], segments=real_segments,
        )
        fake_transcriber = MagicMock()
        fake_transcriber.transcribe = AsyncMock(
            return_value=(source, {"asr_text": "你好再见", "engine": "qwen3"}),
        )

        with patch("src.core.transcriber_dispatch.resolve_transcriber", return_value=fake_transcriber), \
             patch("src.core.task_manager.db_manager") as mock_db:
            mock_db.save_result = AsyncMock()
            with patch.object(mgr, "_notify_task_progress", new=AsyncMock()), \
                 patch.object(mgr, "_notify_task_complete", new=AsyncMock()):
                await mgr._process_task("srt1")

        assert mock_db.save_result.called
        saved_result = mock_db.save_result.call_args.args[0]
        assert saved_result.segments == real_segments, "SRT 模式缓存必须存真 segments (不再是 [])"
        assert saved_result.speakers == ["Speaker1", "Speaker2"]


# ==================== 3. database SRT 缓存命中 (qwen3 raw 无 sentence_info) ====================


def make_result_with_segments(file_hash: str = "h-db") -> TranscriptionResult:
    return TranscriptionResult(
        task_id="t-db",
        file_name="x.wav",
        file_hash=file_hash,
        duration=10.0,
        segments=[
            TranscriptionSegment(start_time=0.0, end_time=5.0, text="你好", speaker="Speaker1"),
            TranscriptionSegment(start_time=5.0, end_time=10.0, text="再见", speaker="Speaker2"),
        ],
        speakers=["Speaker1", "Speaker2"],
        processing_time=0.5,
    )


class TestDatabaseSrtHitQwen3Raw:
    @pytest.mark.asyncio
    async def test_srt_hit_with_non_funasr_raw_rebuilds_from_segments(self, tmp_path):
        """复现 bug: qwen3 行 raw_result 无 sentence_info, SRT 命中不能返回空"""
        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        result = make_result_with_segments()
        qwen3_raw = {"asr_text": "你好再见", "turns": [], "engine": "qwen3"}
        await db.save_result(result, raw_result=qwen3_raw, engine="qwen3")

        from src.core.result_projection import segments_to_srt_text

        cached = await db.get_cached_result(result.file_hash, engine="qwen3")
        assert cached is not None
        srt = segments_to_srt_text(cached.segments)
        assert srt.strip(), "qwen3 SRT 缓存命中不能返回空 content (T-B bug)"
        assert "Speaker1:你好" in srt

    @pytest.mark.asyncio
    async def test_srt_hit_restores_legacy_funasr_sentences(self, tmp_path):
        """Legacy FunASR rows recover precise sentences before the common renderer."""
        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        result = make_result_with_segments(file_hash="h-fun")
        funasr_raw = [{
            "sentence_info": [
                {"start": 0, "end": 5000, "text": "原始句子", "spk": 0},
            ]
        }]
        await db.save_result(result, raw_result=funasr_raw, engine="funasr")

        from src.core.result_projection import segments_to_srt_text

        cached = await db.get_cached_result("h-fun", engine="funasr")
        assert cached is not None
        assert "Speaker1:原始句子" in segments_to_srt_text(cached.segments)


# ==================== 4. 坏缓存行: 具名异常, 不静默吞 ====================


class TestBadCacheRowNamedExceptions:
    @pytest.mark.asyncio
    async def test_corrupt_result_json_treated_as_miss(self, tmp_path):
        """坏行 (result 列非法 JSON) → 当 miss 处理 + 日志, 不抛"""
        db_path = str(tmp_path / "t.db")
        db = DatabaseManager(db_path=db_path)
        await db.init_db()
        async with aiosqlite.connect(db_path) as conn:
            await conn.execute(
                "INSERT INTO transcription_cache (file_hash, file_name, result, engine) "
                "VALUES (?, ?, ?, ?)",
                ("h-bad", "x.wav", "{not-json", "qwen3"),
            )
            await conn.commit()
        cached = await db.get_cached_result("h-bad", engine="qwen3")
        assert cached is None

    @pytest.mark.asyncio
    async def test_unexpected_error_propagates(self, tmp_path):
        """非具名异常 (编程错误) 必须冒泡, 禁止 catch-all 静默吞"""
        db = DatabaseManager(db_path=str(tmp_path / "t.db"))
        await db.init_db()
        result = make_result_with_segments(file_hash="h-prop")
        await db.save_result(result, raw_result=None, engine="qwen3")

        with patch("src.core.database.json.loads", side_effect=RuntimeError("boom")):
            with pytest.raises(RuntimeError):
                await db.get_cached_result("h-prop", engine="qwen3")
