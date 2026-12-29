"""Project canonical transcription data into the public JSON or SRT view."""
from __future__ import annotations

from typing import Iterable, List

from src.models.schemas import TranscriptionResult, TranscriptionSegment


def build_result_metadata(
    *,
    engine: str,
    options,
    output_format: str = "json",
    projected: bool = False,
    has_words: bool = None,
    word_align_error: str = None,
    word_align_partial: bool = None,
    word_align_failed_windows: int = None,
    merge_max_span_sec: float | None = None,
    default_word_align_language: str | None = None,
) -> dict:
    """Describe the transcription options actually delivered to the caller."""
    from src.core.config import config

    requested = engine == "qwen3" and bool(options.word_align) and output_format == "json"
    delivered = requested if has_words is None else (requested and bool(has_words))
    language = (options.language or "").strip() or None
    if requested and language is None:
        language = default_word_align_language if default_word_align_language is not None else config.qwen3.word_align_language
    md = {
        "engine": engine,
        "diarize": options.diarize,
        "word_align": delivered,
        "language": language,
        "projected": projected,
    }
    if word_align_error:
        md["word_align_error"] = word_align_error
    if word_align_partial is not None:
        md["word_align_partial"] = bool(word_align_partial)
    if word_align_failed_windows is not None:
        md["word_align_failed_windows"] = int(word_align_failed_windows)
    # 只在 terms 非空且转写成功（热词已交给模型）时回显；失败路径无 metadata。
    # FunASR 经每任务 .txt 交给 generate，Qwen3 经 context。无 terms 不写这两键。
    if engine in ("funasr", "qwen3") and options.terms:
        md["context_applied"] = True
        md["terms_count"] = len(options.terms)
    if engine == "funasr" and output_format == "json":
        md["segment_merge_max_span_sec"] = (
            merge_max_span_sec if merge_max_span_sec is not None else config.transcription.segment_merge_max_span_sec
        )
    return md


def render_result(
    source: TranscriptionResult, *, task_id, file_name, engine, options, output_format,
    merge_gap_sec, merge_max_span_sec, default_word_align_language, word_align=None,
) -> tuple[TranscriptionResult, str | None]:
    """Bind one public request to a canonical result without changing the source."""
    result = source.model_copy(deep=True, update={"task_id": task_id, "file_name": file_name})
    if engine == "funasr" and output_format == "json":
        result.segments = merge_segments_view(result.segments, gap_sec=merge_gap_sec, max_span_sec=merge_max_span_sec)
    projected = not options.diarize and (bool(result.speakers) or any(s.speaker for s in result.segments))
    if projected:
        result = project_result_nospk(result)
    stats = (word_align or {}) if output_format == "json" and options.word_align else {}
    result.metadata = build_result_metadata(
        engine=engine, options=options, output_format=output_format, projected=projected,
        has_words=not stats.get("partial") and any(s.words for s in result.segments),
        word_align_error=stats.get("error"), word_align_partial=stats.get("partial") or None,
        word_align_failed_windows=stats.get("failed_windows") or None,
        merge_max_span_sec=merge_max_span_sec, default_word_align_language=default_word_align_language,
    )
    return result, segments_to_srt_text(result.segments) if output_format == "srt" else None


def completion_payload(result: TranscriptionResult, srt_content: str | None) -> dict:
    """Serialize the rendered result for a WebSocket completion frame."""
    if srt_content is None:
        return result.model_dump()
    return {
        "format": "srt", "content": srt_content, "file_name": result.file_name,
        "file_hash": result.file_hash, "duration": result.duration, "metadata": result.metadata,
    }


def merge_segments_view(
    segments: List[TranscriptionSegment],
    *,
    gap_sec: float,
    max_span_sec: float,
) -> List[TranscriptionSegment]:
    """同说话人相邻句合并视图 (纯函数, 不 mutate 输入).

    合并条件 (全满足才并):
      同 speaker AND 相邻输入 start 单调 (next.start >= 上一输入段 start)
      AND next.start - cur.end < gap_sec
      AND next.end - cur.start <= max_span_sec (max_span_sec<=0 不设上限).
    合并 end_time = max(cur.end, next.end) — 嵌套/重叠不收缩丢失时间.
    乱序守卫比对**相邻输入段**起点 (非合并组首段 start): 三段回退
    A=[0,5] B=[4,4.5] C=[3,6] 中 C.start=3 < B.start=4 → 断开, 不误并入组首 0.
    单句自身超 cap 原样保留, 绝不切句内 (投影只并不切).
    文本拼接保留标点: cur.text + next.text (与历史 FunASR 引擎层合并一致).
    对旧缓存已合并行天然幂等: 无「同 speaker 且 gap 小」相邻对则不产生新巨段.
    """
    if not segments:
        return []

    merged: List[TranscriptionSegment] = []
    current = segments[0].model_copy(deep=True)
    # 上一输入段起点 (不论是否已并入 current); 乱序守卫按相邻输入单调, 非组首
    prev_input_start = segments[0].start_time

    for next_seg in segments[1:]:
        # 乱序守卫: 相对上一输入段 start 回退 → 不合并, 直接断开
        if next_seg.start_time < prev_input_start:
            merged.append(current)
            current = next_seg.model_copy(deep=True)
            prev_input_start = next_seg.start_time
            continue

        time_gap = next_seg.start_time - current.end_time
        span = next_seg.end_time - current.start_time
        same_speaker = current.speaker == next_seg.speaker
        gap_ok = time_gap < gap_sec
        span_ok = max_span_sec <= 0 or span <= max_span_sec

        if same_speaker and gap_ok and span_ok:
            current = TranscriptionSegment(
                start_time=current.start_time,
                end_time=max(current.end_time, next_seg.end_time),
                text=current.text + next_seg.text,
                speaker=current.speaker,
                # funasr 路径无 words; 不跨句发明词级时间戳
                words=None,
            )
        else:
            merged.append(current)
            current = next_seg.model_copy(deep=True)

        prev_input_start = next_seg.start_time

    merged.append(current)
    return merged


def project_result_nospk(result: TranscriptionResult) -> TranscriptionResult:
    """把 diarized 结果投影成 nospk 形态 (纯函数, 不动入参, 幂等).

    speaker → None (null = 未区分, 与"真只有一人"可区分), speakers → [].
    其余字段 (segments 时间/文本/words, duration, metadata 等) 原样保留.
    """
    projected = result.model_copy(deep=True)
    projected.segments = [
        seg.model_copy(update={"speaker": None}) for seg in projected.segments
    ]
    projected.speakers = []
    return projected


def segments_to_srt_text(segments: Iterable[TranscriptionSegment]) -> str:
    """schema 层 segments → SRT 字符串 (引擎中立渲染点).

    speaker 非空 → "SpeakerN:文本" (与 FunASR 字节级对齐, 冒号后无空格);
    speaker=None (nospk) → 纯文本行, 无前缀.
    空文本片段跳过, 索引按非空 segment 重新编号.
    """
    def fmt(ms: int) -> str:
        total_seconds, msec = divmod(max(0, int(ms)), 1000)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{msec:03d}"

    lines: List[str] = []
    idx = 0
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        idx += 1
        start_ms = int(round(seg.start_time * 1000))
        end_ms = int(round(seg.end_time * 1000))
        lines.append(str(idx))
        lines.append(f"{fmt(start_ms)} --> {fmt(end_ms)}")
        lines.append(f"{seg.speaker}:{text}" if seg.speaker else text)
        lines.append("")
    return "\n".join(lines)
