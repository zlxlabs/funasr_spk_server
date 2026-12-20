"""Qwen3-Diarize 转录器

调用形状与 FunASRTranscriber 对齐:
    async def transcribe(audio_path, task_id, progress_callback, output_format)
        JSON 模式 -> (TranscriptionResult, raw_result_dict)
        SRT  模式 -> {format, content, file_name, file_hash, duration, processing_time, raw_result}

内部组装 (diarize=True, 默认): ASR/Diarize 并行 → filter_spurious → cluster_merge →
merge → short_guard → silence_align → word_align(可选, JSON-only) → relabel;
diarize=False (D2/D5/D8): 仅 ASR, 段来自 ASR chunk 时间窗, 出口 speaker=None。

ASR 引擎实例级 lazy 单例 (asr_backend 二选一, Card A2): "gguf" (默认, vendor
llama.cpp) / "mlx" (MLX Q4 真批处理, 见 src/core/qwen3/asr_mlx.py); Card A3:
mlx 后端用 MlxThreadExecutor 单线程执行器锁 Metal Stream 线程亲和。
"""
from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Callable, Optional, Tuple, Union

from loguru import logger
import numpy as np

from src.core.qwen3.asr import build_engine, build_qwen_context, run_asr
from src.core.qwen3.asr_mlx import build_mlx_engine, run_asr_mlx
from src.core.qwen3.asr_vllm import build_vllm_engine, run_asr_vllm
from src.core.qwen3.audio_io import decode_audio_16k
from src.core.qwen3.cluster_merge import apply_cluster_centroid_merge
from src.core.qwen3.diarize import (
    _load_audio_mono_16k,
    run_diarization,
    run_diarization_dispatched,
)
from src.core.qwen3.mlx_config import MlxThreadExecutor
from src.core.qwen3.merge import (
    Segment,
    attach_words_to_segments,
    filter_spurious_speakers,
    merge_asr_chunks_and_diarize,
    merge_asr_and_diarize,
    relabel_segments_by_duration_desc,
    segments_to_srt,
    snap_segments_to_silence,
)
from src.core.qwen3.postprocess import apply_short_segment_guard
from src.models.schemas import (
    TranscribeOptions,
    TranscriptionResult,
    TranscriptionSegment,
    WordTimestamp,
)
from src.core.gpu_mem import (
    free_vram_mib,
    process_vram_mib,
    has_headroom,
    used_vram_mib,
)
from src.core.qwen3.word_align import normalize_word_align_language
from src.core.qwen3.word_align_sidecar import get_word_align_sidecar_client
from src.utils.file_utils import calculate_file_hash
from src.utils.silence_detect import ffmpeg_speech_regions


# TitaNet ONNX 图 Where mask 维硬编码 12288 帧 (hop 10ms), >=123s 单段直接
# RuntimeError (docs/开发/2026-06-10-cluster_merge-extractor-122s崩溃-*.md); 120s 留余量.
MAX_EXTRACTOR_SEGMENT_SEC = 120.0


def _cap_extractor_fn(raw_fn, max_segment_sec: float = MAX_EXTRACTOR_SEGMENT_SEC):
    """把 raw extractor 包成段长受限版: 超限段切等宽窗逐窗 embedding 平均再 L2 归一化
    (窗级 None 跳过, 全 None 返回 None). raw_fn: (audio_16k, start, end) -> ndarr|None.
    """
    import math

    import numpy as np

    def capped_fn(audio_16k, start, end):
        sr = 16000
        start = max(0.0, float(start))
        end = min(len(audio_16k) / sr, float(end))
        dur = end - start
        if dur <= max_segment_sec:
            return raw_fn(audio_16k, start, end)
        n = math.ceil(dur / max_segment_sec)
        win = dur / n
        embs = []
        for i in range(n):
            emb = raw_fn(audio_16k, start + i * win, start + (i + 1) * win)
            if emb is not None:
                embs.append(emb)
        if not embs:
            return None
        c = np.mean(np.stack(embs), axis=0)
        norm = float(np.linalg.norm(c))
        return c / norm if norm > 0 else c

    return capped_fn


def build_embedding_extractor_fn(cfg_like):
    """构造 sherpa SpeakerEmbeddingExtractor 包装成 callable (带 120s 段长上限,
    >120s 自动切窗平均避开 TitaNet 122.88s 崩溃; extractor 惰性 build, closure 复用).

    cfg_like: 鸭子类型, 需要 embedding_model / provider 属性 (Qwen3Config 或 self).
    """
    import sherpa_onnx
    import numpy as np

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=cfg_like.embedding_model,
        # D5: 从 cfg 读 num_threads (Qwen3Config Pydantic validator 已解析 "auto" → int)
        # 兜底 4 是 mac default (老 hardcode 值), 万一传入对象没 num_threads 属性时
        num_threads=getattr(cfg_like, "num_threads", 4),
        provider=getattr(cfg_like, "provider", "cpu"),
        debug=False,
    )
    if not cfg.validate():
        raise RuntimeError("embedding extractor config invalid")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def extractor_fn(audio_16k, start, end):
        sr = 16000
        a = int(max(0.0, start) * sr)
        b = int(min(len(audio_16k) / sr, end) * sr)
        if b - a < int(0.3 * sr):
            return None
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=sr, waveform=audio_16k[a:b])
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        emb = np.asarray(extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0 else emb

    return _cap_extractor_fn(extractor_fn)


def apply_cluster_centroid_merge_to_turns(
    turns: list,
    audio_path: str,
    cfg_like,
    *,
    extractor_fn=None,
    max_workers: Optional[int] = None,
    audio_16k: Optional[np.ndarray] = None,
) -> tuple[list, list]:
    """对 turns 做 cluster merge；audio_16k 未注入时从 audio_path 加载。

    max_workers=None 时 ort_cpu 取 num_threads，其余 backend 串行。
    Returns: (new_turns, merge_events)。
    """
    if not getattr(cfg_like, "cluster_merge_enabled", True):
        return list(turns), []
    if extractor_fn is None:
        extractor_fn = build_embedding_extractor_fn(cfg_like)
    if max_workers is None:
        from src.core.runtime import detect_runtime
        max_workers = (
            max(1, int(getattr(cfg_like, "num_threads", 1)))
            if detect_runtime().recommend_diarize_backend() == "ort_cpu" else 1
        )
    if max_workers > 1 and not getattr(extractor_fn, "_qwen3_ort_extractor", False):
        raise ValueError("cluster_merge max_workers>1 仅允许 ORT extractor")
    if audio_16k is None:
        audio_16k, _sr = _load_audio_mono_16k(audio_path)
    # turns 是 List[dict], speaker 字段是 int (sherpa 输出), apply_cluster_centroid_merge
    # 内部用 str(speaker), 我们最后转回 int.
    out, log = apply_cluster_centroid_merge(
        turns,
        extractor_fn,
        audio_16k,
        min_main_share=cfg_like.cluster_merge_min_main_share,
        relabel_threshold=cfg_like.cluster_merge_relabel_threshold,
        main_threshold=cfg_like.cluster_merge_main_threshold,
        dominant_share=cfg_like.cluster_merge_dominant_share,
        dominant_threshold=cfg_like.cluster_merge_dominant_threshold,
        dominant_minor_threshold=getattr(
            cfg_like, "cluster_merge_dominant_minor_threshold", 0.5
        ),
        max_workers=max_workers,
    )
    # speaker 字段转回 int (cluster_merge 内部按 str 比较)
    out = [dict(t, speaker=int(t["speaker"])) for t in out]
    return out, log


def apply_silence_align_to_segments(
    segments: list[Segment],
    audio_path: str,
    audio_duration: float,
    qwen3_config,
) -> tuple[list[Segment], dict]:
    """对 Segment 列表做 silence-aware 切点吸附 (enabled=False 零开销; ffmpeg
    silencedetect 60min ~2s, RTF 影响 <1%).

    segments: merge (+short_guard) 后 Segment 列表; audio_path: 已转好 wav;
    audio_duration: 总秒; qwen3_config: 读 silence_* 字段.
    Returns: (new_segments, stats); ffmpeg 失败返回原列表 + stats.error 不阻塞.
    """
    if not getattr(qwen3_config, "silence_align_enabled", True):
        return segments, {"enabled": False}
    if not segments:
        return segments, {"enabled": True, "skipped": "empty_segments"}
    try:
        speech_regions = ffmpeg_speech_regions(
            audio_path,
            audio_duration,
            noise_db=qwen3_config.silence_vad_noise_db,
            min_silence_sec=qwen3_config.silence_vad_min_silence_sec,
        )
    except Exception as exc:
        # ffmpeg 失败不应阻塞转录, 退化为不做 snap
        return segments, {"enabled": True, "error": str(exc)}
    new_segs, stats = snap_segments_to_silence(
        segments,
        speech_regions,
        audio_duration,
        tolerance=qwen3_config.silence_align_tolerance_sec,
        min_segment_dur=qwen3_config.silence_align_min_segment_dur_sec,
    )
    stats["enabled"] = True
    stats["speech_regions_count"] = len(speech_regions)
    return new_segs, stats


def apply_nospk_split_to_segments(
    segments: list[Segment],
    audio_path: str,
    audio_duration: float,
    qwen3_config,
) -> tuple[list[Segment], dict]:
    """diarize=false 超长段分层切分 wrapper (词隙切→静音切→硬切, 见 segment_split.py).

    enabled=False / 空输入 / ffmpeg 异常 → fallback to input 不阻塞; 与 silence_align
    各自独立调 ffmpeg (不共享 speech_regions).
    segments: nospk 路径 Segment 列表; qwen3_config: 读 nospk_split_* + silence_vad_*.
    Returns: (new_segments, stats).
    """
    if not getattr(qwen3_config, "nospk_split_enabled", True):
        return segments, {"enabled": False}
    if not segments:
        return segments, {"enabled": True, "skipped": "empty_segments"}
    try:
        speech_regions = ffmpeg_speech_regions(
            audio_path,
            audio_duration,
            noise_db=qwen3_config.silence_vad_noise_db,
            min_silence_sec=qwen3_config.silence_vad_min_silence_sec,
        )
    except Exception as exc:
        return segments, {"enabled": True, "error": str(exc)}
    from src.core.qwen3.segment_split import split_long_segments

    new_segs, stats = split_long_segments(
        segments,
        speech_regions=speech_regions,
        audio_duration=audio_duration,
        max_dur=qwen3_config.nospk_split_max_segment_sec,
        min_dur=qwen3_config.nospk_split_min_segment_sec,
    )
    stats["enabled"] = True
    return new_segs, stats


def apply_short_segment_guard_to_segments(
    merged_segments: list[Segment],
    qwen3_config,
) -> tuple[list[Segment], dict]:
    """把 List[Segment] 经 apply_short_segment_guard 后转回 List[Segment]
    (enabled=False 零拷贝直接返回). merged_segments 来自 merge_asr_chunks_and_diarize;
    qwen3_config 读 short_segment_* 字段. Returns: (new_segments, stats).
    """
    if not qwen3_config.short_segment_guard_enabled:
        return merged_segments, {"enabled": False}
    # 转 dict (speaker int -> str, postprocess 用字符串比较); words 一并透传
    # (codex #6): drop/aba/merge 都保留 dict, pass-through 段的 words 不丢.
    seg_dicts = [
        {
            "start": float(s.start),
            "end": float(s.end),
            "speaker": str(s.speaker),
            "text": s.text,
            "words": s.words,
        }
        for s in merged_segments
    ]
    # max_span_sec: 防单人独白滚成巨段 (issue #1 收口); 与 funasr serve 投影共用
    # config.transcription.segment_merge_max_span_sec (默认 120s; 函数默认 0=无上限).
    from src.core.config import config as _cfg
    out_dicts, stats = apply_short_segment_guard(
        seg_dicts,
        enabled=True,
        short_drop_sec=qwen3_config.short_segment_drop_sec,
        aba_max_mid_sec=qwen3_config.short_segment_aba_max_mid_sec,
        merge_same=qwen3_config.short_segment_merge_same,
        max_span_sec=_cfg.transcription.segment_merge_max_span_sec,
    )
    # 转回 Segment (speaker str -> int, words 透传)
    out_segments = [
        Segment(
            start=float(d["start"]),
            end=float(d["end"]),
            speaker=int(d["speaker"]),
            text=d["text"],
            words=d.get("words"),
        )
        for d in out_dicts
    ]
    return out_segments, stats


class Qwen3DiarizeTranscriber:
    """Qwen3-ASR + sherpa Speaker Diarization 离线转录器

    参数注入式: 模型路径 / preset 由调用方传入(典型从 config 读), 类本身不绑 config.
    """

    # CUDA word_align poison flag — **class attr (进程/pool 级共享, codex #8)**:
    # 第一次 CUDA word_align 资源错误 (OOM/CUBLAS) 后置 True: 进程内所有实例
    # 余生走 CPU (pool 级 poison, 避免反复 thrash + 不健康 CUDA 上下文; 重启恢复).
    # (Mac file-based pool 每 task 一进程, poison 无意义, codex #9 — class attr 各进程独立.)
    _cuda_word_align_poisoned: bool = False

    def __init__(
        self,
        asr_model_dir: str,
        segmentation_model: str,
        embedding_model: str,
        num_speakers: Optional[int] = None,
        cluster_threshold: float = 0.9,
        # 默认 4 跟 Qwen3Config 默认 "auto" 在 Mac 解析后一致 (pre-existing 8 是 inconsistency, A2 修)
        num_threads: int = 4,
        provider: str = "cpu",
        language: str = "Chinese",
        temperature: float = 0.4,
        # filter_spurious 参数
        spurious_min_total: float = 2.0,
        spurious_min_share: float = 0.01,
        # PR2 short-segment guard 参数 (与 Qwen3Config 字段对齐, 鸭子类型供 helper 读)
        short_segment_guard_enabled: bool = True,
        short_segment_drop_sec: float = 1.5,
        short_segment_aba_max_mid_sec: float = 1.5,
        short_segment_merge_same: bool = True,
        # PR3 cluster centroid merge 参数
        cluster_merge_enabled: bool = True,
        cluster_merge_min_main_share: float = 0.03,
        cluster_merge_relabel_threshold: float = 0.55,
        cluster_merge_main_threshold: float = 0.78,
        cluster_merge_dominant_share: float = 0.6,
        cluster_merge_dominant_threshold: float = 0.6,
        cluster_merge_dominant_minor_threshold: float = 0.5,
        # silence-aware 切点对齐 (spike 405abf6)
        silence_align_enabled: bool = True,
        silence_align_tolerance_sec: float = 2.0,
        silence_align_min_segment_dur_sec: float = 0.1,
        silence_vad_noise_db: str = "-25dB",
        silence_vad_min_silence_sec: float = 0.20,
        # nospk 分层切段 (diarize 开关 D5)
        nospk_split_enabled: bool = True,
        nospk_split_max_segment_sec: float = 12.0,
        nospk_split_min_segment_sec: float = 1.5,
        # 词级时间戳 word_align (MMS CTC-FA, 默认关)
        word_align_enabled: bool = False,
        word_align_language: str = "chi",
        word_align_model_path: str = "./models/qwen3_diarize/ctc_forced_aligner/model.onnx",
        word_align_provider: str = "auto",
        word_align_batch_size: int = 16,
        word_align_cuda_batch_size: int = 1,
        word_align_preflight_enabled: bool = True,
        word_align_preflight_free_mib: int = 4608,
        word_align_sidecar_enabled: bool = True,
        # Card A2: MLX 批处理 ASR 后端选项 (默认 gguf 零行为变化); A3: diarize 步长秒; C2: vLLM HTTP 侧车
        asr_backend="gguf", mlx_model_id="Qwen/Qwen3-ASR-1.7B", mlx_quant_bits=4,
        mlx_batch_size=16, mlx_chunk_sec=30.0, diarize_step_sec=1.0,
        vllm_base_url="http://127.0.0.1:8000", vllm_model_id="Qwen/Qwen3-ASR-1.7B",
        vllm_api_key="", vllm_max_concurrency=32, vllm_chunk_sec=30.0,
        vllm_timeout_sec=120.0, vllm_endpoint="chat",
    ):
        self.asr_model_dir = asr_model_dir
        self.segmentation_model = segmentation_model
        self.embedding_model = embedding_model
        self.num_speakers = num_speakers
        self.cluster_threshold = cluster_threshold
        self.num_threads = num_threads
        self.provider = provider
        self.language = language
        self.temperature = temperature
        self.spurious_min_total = spurious_min_total
        self.spurious_min_share = spurious_min_share
        self.short_segment_guard_enabled = short_segment_guard_enabled
        self.short_segment_drop_sec = short_segment_drop_sec
        self.short_segment_aba_max_mid_sec = short_segment_aba_max_mid_sec
        self.short_segment_merge_same = short_segment_merge_same
        self.cluster_merge_enabled = cluster_merge_enabled
        self.cluster_merge_min_main_share = cluster_merge_min_main_share
        self.cluster_merge_relabel_threshold = cluster_merge_relabel_threshold
        self.cluster_merge_main_threshold = cluster_merge_main_threshold
        self.cluster_merge_dominant_share = cluster_merge_dominant_share
        self.cluster_merge_dominant_threshold = cluster_merge_dominant_threshold
        self.cluster_merge_dominant_minor_threshold = cluster_merge_dominant_minor_threshold
        self.silence_align_enabled = silence_align_enabled
        self.silence_align_tolerance_sec = silence_align_tolerance_sec
        self.silence_align_min_segment_dur_sec = silence_align_min_segment_dur_sec
        self.silence_vad_noise_db = silence_vad_noise_db
        self.silence_vad_min_silence_sec = silence_vad_min_silence_sec
        self.nospk_split_enabled = nospk_split_enabled
        self.nospk_split_max_segment_sec = nospk_split_max_segment_sec
        self.nospk_split_min_segment_sec = nospk_split_min_segment_sec
        self.word_align_enabled = word_align_enabled
        self.word_align_language = word_align_language
        self.word_align_model_path = word_align_model_path
        self.word_align_provider = word_align_provider
        self.word_align_batch_size = word_align_batch_size
        self.word_align_cuda_batch_size = word_align_cuda_batch_size
        self.word_align_preflight_enabled = word_align_preflight_enabled
        self.word_align_preflight_free_mib = word_align_preflight_free_mib
        self.word_align_sidecar_enabled = word_align_sidecar_enabled
        self.asr_backend = asr_backend
        self.mlx_model_id, self.mlx_quant_bits = mlx_model_id, mlx_quant_bits
        self.mlx_batch_size, self.mlx_chunk_sec = mlx_batch_size, mlx_chunk_sec
        self.diarize_step_sec = diarize_step_sec
        self.vllm_base_url, self.vllm_model_id = vllm_base_url, vllm_model_id
        self.vllm_api_key, self.vllm_max_concurrency = vllm_api_key, vllm_max_concurrency
        self.vllm_chunk_sec, self.vllm_timeout_sec = vllm_chunk_sec, vllm_timeout_sec
        self.vllm_endpoint = vllm_endpoint
        # Card A3: mlx 后端所有 ASR 调用钉在同一专职线程 (Metal stream 线程亲和)
        self._mlx_exec = MlxThreadExecutor() if asr_backend == "mlx" else None

        # 引擎单例 — 第一次 transcribe 时构造, 后续复用
        self._asr_engine = None
        # PR3 sherpa embedding extractor 单例 — 同 worker 多 task 复用, 省 ~5-10s/task
        self._embedding_extractor_fn = None
        # word_align MMS aligner 单例 — 同 worker 多 task 复用 MMS ONNX session
        self._word_aligner = None
        # CPU fallback aligner (lazy) — CUDA poison 后或资源不足时走它
        self._word_aligner_cpu = None

    # ==================== 引擎管理 ====================

    def _ensure_embedding_extractor_fn(self):
        """惰性构造 embedding extractor fn (per-worker singleton, 首次 3-5s 后续复用).

        Card A3 / C1: 有效 diarize backend 为 ort_cpu / ort_cuda 时分别复用对应 ORT
        TitaNet 缓存 session (免重复加载 CPU sherpa 模型); 其余保持 sherpa。
        """
        if self._embedding_extractor_fn is None:
            from src.core.runtime import detect_runtime
            from src.core.qwen3.diarize_ort import (
                build_ort_cpu_embedding_extractor_fn,
                build_ort_cuda_embedding_extractor_fn,
            )

            diarize_backend = detect_runtime().recommend_diarize_backend()
            if diarize_backend == "ort_cpu":
                logger.info(
                    f"首次构造 ort_cpu TitaNet embedding extractor(model={self.embedding_model})"
                )
                self._embedding_extractor_fn = build_ort_cpu_embedding_extractor_fn(
                    self.embedding_model
                )
            elif diarize_backend == "ort_cuda":
                logger.info(
                    f"首次构造 ort_cuda TitaNet embedding extractor(model={self.embedding_model})"
                )
                self._embedding_extractor_fn = build_ort_cuda_embedding_extractor_fn(
                    self.embedding_model
                )
            else:
                logger.info(
                    f"首次构造 sherpa embedding extractor(embedding_model={self.embedding_model})"
                )
                self._embedding_extractor_fn = build_embedding_extractor_fn(self)
        return self._embedding_extractor_fn

    def _ensure_word_aligner(self):
        """惰性构造 MMS word_align aligner (per-worker singleton, 首次 ~1-2s warm;
        provider="auto" 由 WordAligner 按 runtime 解析: Mac/Cpu→CPU EP, Cuda→CUDA EP)."""
        if self._word_aligner is None:
            from src.core.qwen3.word_align import WordAligner

            logger.info(
                f"首次构造 word_align MMS aligner(model_path={self.word_align_model_path})"
            )
            self._word_aligner = WordAligner(
                model_path=self.word_align_model_path,
                provider=self.word_align_provider,
                language=self.word_align_language,
                batch_size=self.word_align_batch_size,
                cuda_batch_size=self.word_align_cuda_batch_size,
            )
        return self._word_aligner

    def _ensure_word_aligner_cpu(self):
        """惰性构造 CPU word_align aligner (per-worker 单例) — CUDA poison / fallback 用.

        显式 provider="cpu" + batch_size=word_align_batch_size (16), 与 primary 互不影响;
        CPU session 独立 CUDA 上下文, OOM 后仍可用.
        """
        if self._word_aligner_cpu is None:
            from src.core.qwen3.word_align import WordAligner

            logger.info("构造 CPU word_align aligner (CUDA fallback/poison 路径)")
            self._word_aligner_cpu = WordAligner(
                model_path=self.word_align_model_path,
                provider="cpu",
                language=self.word_align_language,
                batch_size=self.word_align_batch_size,
                cuda_batch_size=self.word_align_cuda_batch_size,
            )
        return self._word_aligner_cpu

    def _poison_cuda_word_align(self, task_id: str):
        """OOM 后 poison pool 级 CUDA word_align: 置 class flag (全实例余生走 CPU)
        + dispose CUDA session 尝试回收显存 (ORT 未必真还, 打 delta 仅观测)."""
        Qwen3DiarizeTranscriber._cuda_word_align_poisoned = True
        before = used_vram_mib()
        try:
            if self._word_aligner is not None:
                self._word_aligner.close()
                self._word_aligner = None
        except Exception as exc:  # dispose 失败不致命
            logger.warning(f"[{task_id}] dispose CUDA word_align session 失败: {exc}")
        after = used_vram_mib()
        if before is not None and after is not None:
            logger.warning(
                f"[{task_id}] CUDA word_align POISONED — 该 worker 余生走 CPU. "
                f"dispose 显存 delta: {before}→{after} MiB (回收 {before - after} MiB; "
                f"ORT BFCArena 未必真还, 仅观测)"
            )
        else:
            logger.warning(
                f"[{task_id}] CUDA word_align POISONED — 该 worker 余生走 CPU "
                f"(已 dispose session; nvidia-smi 不可用, 显存回收量未测)"
            )

    def _word_align_segments(
        self, audio_path, asr_chunks, merged_segments, effective_lang, task_id,
        audio_16k: Optional[np.ndarray] = None,
    ):
        """词级时间戳挂段 + CUDA→CPU fallback + OOM poison. 同步, executor 跑.
        流程: 已 poison → CPU; 否则 primary (可能 CUDA); CUDA 资源错误 → poison +
        dispose + CPU 重试; CPU 也失败/非资源错误 → 段不带词不挂 (A/2A-CQ).
        """
        from src.core.qwen3.word_align import is_resource_error

        cls = Qwen3DiarizeTranscriber
        try:
            effective_lang = normalize_word_align_language(effective_lang)
        except ValueError as exc:
            logger.warning(f"[{task_id}] word_align 语种拒绝, 段不带词: {exc}")
            return merged_segments, {
                "enabled": True, "error": str(exc), "word_align_error": str(exc),
                "language": effective_lang, "provider": "none",
                "partial": False, "failed_windows": 0, "total_windows": 0,
            }

        def _failure(exc, *, provider=None, extra=None):
            """统一对齐失败出口：保留 ASR 段，明确记录错误且不挂伪词。"""
            error = f"{type(exc).__name__}: {exc}"
            stats = {
                "enabled": True, "error": error, "word_align_error": error,
                "language": effective_lang, "provider": provider,
                "partial": False, "failed_windows": 0, "total_windows": 0,
                **(extra or {}),
            }
            logger.warning(f"[{task_id}] word_align 失败, 段不带词: {error}")
            return merged_segments, stats
        # 音频惰性加载: sidecar 命中路径主进程不需要 (sidecar 自读文件), 仅进程内对齐
        # (CPU 兜底 / 非 CUDA / sidecar 关) 才加载, 避免 sidecar happy path 白读一遍.
        _audio_cache: dict = {}

        def _audio():
            if audio_16k is not None:
                return audio_16k
            if "a" not in _audio_cache:
                _audio_cache["a"], _ = _load_audio_mono_16k(audio_path)
            return _audio_cache["a"]

        def _run(aligner, provider_label, extra=None):
            words, stats = aligner.align_chunks(_audio(), asr_chunks, language=effective_lang)
            segs = attach_words_to_segments(merged_segments, words)
            stats = {
                **stats, "enabled": True, "language": effective_lang,
                "provider": provider_label, **(extra or {}),
            }
            failed = int(stats.get("failed_windows", 0))
            total = int(stats.get("total_windows", 0))
            if 0 < failed < total:
                stats["partial"] = True
                stats["error"] = (
                    "WORD-ALIGN-PARTIAL-FAILURE: "
                    f"{failed}/{total} windows failed"
                )
            if stats.get("failed_windows"):
                logger.warning(
                    f"[{task_id}] word_align 部分 window 失败 "
                    f"({stats['failed_windows']}/{stats.get('total_windows', 0)}), 该段不带词"
                )
            logger.info(
                f"[{task_id}] word_align: provider={provider_label} "
                f"windows={stats.get('total_windows', 0)} failed={stats.get('failed_windows', 0)} "
                f"words={stats.get('total_words', 0)} lang={effective_lang}"
            )
            return segs, stats

        # 0) Lane 2 (#18): cuda + sidecar 启用 → CUDA word_align 走独立 sidecar 进程
        #    (进程内永不建 CUDA session, codex #7; 非 CUDA 落下面进程内路径).
        #    主进程 in-proc poison 在此分支无意义 (CUDA 不在主进程跑).
        if self.word_align_sidecar_enabled and self._word_align_primary_is_cuda():
            return self._word_align_via_sidecar(
                audio_path, asr_chunks, merged_segments, effective_lang, task_id, _run,
            )

        # 1) 已 poison → 直走 CPU
        if cls._cuda_word_align_poisoned:
            try:
                return _run(self._ensure_word_aligner_cpu(), "cpu", {"cuda_poisoned": True})
            except Exception as exc:
                return _failure(exc, provider="cpu", extra={"cuda_poisoned": True})

        # 2) 试 primary (可能 CUDA)
        aligner = None
        try:
            aligner = self._ensure_word_aligner()  # 构造便宜, session 在 align 时才 build
            # 2.5) VRAM preflight (#17): primary 解析成 CUDA 且显存不足 → 直走 CPU 不等
            #      OOM (上下文可能已不健康); 探不到/preflight 关 → 不误杀 (codex #11 TOCTOU);
            #      primary 非 CUDA (Mac/CPU) 跳过, 省一次 nvidia-smi.
            if self.word_align_preflight_enabled and aligner.is_cuda:
                free = free_vram_mib()
                if not has_headroom(free, self.word_align_preflight_free_mib):
                    logger.warning(
                        f"[{task_id}] word_align CUDA preflight 显存不足 "
                        f"(free={free} MiB < {self.word_align_preflight_free_mib} MiB), "
                        f"走 CPU (不等 OOM)"
                    )
                    return _run(
                        self._ensure_word_aligner_cpu(), "cpu",
                        {"preflight_skipped_cuda": True, "free_vram_mib": free},
                    )
                logger.info(
                    f"[{task_id}] word_align CUDA preflight OK "
                    f"(free={free} MiB ≥ {self.word_align_preflight_free_mib} MiB)"
                )
            return _run(aligner, aligner.effective_provider)
        except Exception as exc:
            # 3) CUDA 资源错误 → poison + 转 CPU (用返回的 aligner 引用判 is_cuda,
            #    不靠 self._word_aligner: 测试可能 patch _ensure_word_aligner 不写实例字段)
            if is_resource_error(exc) and aligner is not None and aligner.is_cuda:
                logger.warning(f"[{task_id}] word_align CUDA 资源错误, poison + 转 CPU: {exc}")
                self._poison_cuda_word_align(task_id)
                try:
                    return _run(self._ensure_word_aligner_cpu(), "cpu", {"cuda_oom_fallback": True})
                except Exception as cpu_exc:
                    return _failure(cpu_exc, provider="cpu", extra={"cuda_oom_fallback": True})
            # 4) 非资源错误 / primary 非 CUDA → 段不带词
            return _failure(exc, provider=getattr(aligner, "effective_provider", None))

    def _word_align_primary_is_cuda(self) -> bool:
        """primary word_align provider 是否解析成 CUDA (决定 sidecar vs 进程内).

        不构造 WordAligner (省), 直接解析 provider="auto" → runtime EP 判定.
        """
        from src.core.qwen3.word_align import resolve_word_align_providers

        providers = resolve_word_align_providers(self.word_align_provider)
        return any("CUDA" in p for p in providers)

    @staticmethod
    def _chunk_to_dict(c) -> dict:
        """ASRChunkItem / dict → {start, end, text} (sidecar JSON 传输, 不传对象)."""
        if isinstance(c, dict):
            return {"start": c.get("start"), "end": c.get("end"), "text": c.get("text")}
        return {"start": getattr(c, "start", None), "end": getattr(c, "end", None),
                "text": getattr(c, "text", None)}

    def _word_align_via_sidecar(
        self, audio_path, asr_chunks, merged_segments, effective_lang, task_id, _run,
    ):
        """Lane 2: CUDA word_align 经独立 sidecar 进程出词 + 降级链 (A3).

        preflight 不足 → 主进程 CPU (连 sidecar 都不拉, 省启动). sidecar
        超时/资源错误/不可用 → 主进程 CPU 兜底; 普通对齐错误 → 无词 (sidecar 健康).
        进程内永不建 CUDA session (codex #7). _run 用于 CPU 兜底 (复用进程内 CPU aligner).
        """
        from src.core.qwen3.word_align_sidecar import (
            SidecarAlignError,
            SidecarResourceError,
            SidecarTimeout,
            SidecarUnavailable,
        )

        def _run_failure(exc, provider, extra=None):
            error = f"{type(exc).__name__}: {exc}"
            logger.warning(f"[{task_id}] word_align 失败, 段不带词: {error}")
            return merged_segments, {
                "enabled": True, "error": error, "word_align_error": error,
                "language": effective_lang, "provider": provider,
                "partial": False, "failed_windows": 0, "total_windows": 0,
                **(extra or {}),
            }

        # preflight (#17 复用): 显存不足 → 主进程 CPU, 不拉 CUDA sidecar (codex #11 TOCTOU:
        # 仍非保证, sidecar 内 OOM 退休 + CPU 兜底兜住).
        client = get_word_align_sidecar_client()
        if self.word_align_preflight_enabled:
            free = free_vram_mib()
            if free is not None:
                # nvidia-smi 的 free 是整卡值；热 sidecar 自己持有的显存已包含在其中，
                # 但复用的 session 不需要再次加载这部分模型显存。只加回 sidecar PID 的
                # 占用，不把同卡其它进程的显存误当成可用空间。
                sidecar_pid = client.running_pid
                if sidecar_pid is not None:
                    sidecar_used_mib = process_vram_mib(sidecar_pid)
                    if sidecar_used_mib is not None:
                        free += sidecar_used_mib
            if not has_headroom(free, self.word_align_preflight_free_mib):
                logger.warning(
                    f"[{task_id}] word_align CUDA preflight 显存不足 "
                    f"(free={free} MiB < {self.word_align_preflight_free_mib} MiB), "
                    f"走主进程 CPU (不拉 sidecar)"
                )
                try:
                    return _run(
                        self._ensure_word_aligner_cpu(), "cpu",
                        {"preflight_skipped_cuda": True, "free_vram_mib": free},
                    )
                except Exception as exc:
                    return _run_failure(
                        exc, "cpu", {"preflight_skipped_cuda": True, "free_vram_mib": free},
                    )
        chunks_json = [self._chunk_to_dict(c) for c in asr_chunks]
        try:
            words, stats = client.align(audio_path, chunks_json, effective_lang)
        except (SidecarTimeout, SidecarResourceError, SidecarUnavailable) as exc:
            # sidecar 不可用/超时/退休 → 主进程 CPU 兜底 (A3)
            logger.warning(
                f"[{task_id}] word_align sidecar 失败 ({type(exc).__name__}), 转主进程 CPU: {exc}"
            )
            try:
                return _run(
                    self._ensure_word_aligner_cpu(), "cpu",
                    {"sidecar_fallback": type(exc).__name__},
                )
            except Exception as cpu_exc:
                return _run_failure(cpu_exc, "cpu", {"sidecar_fallback": type(exc).__name__})
        except SidecarAlignError as exc:
            # sidecar 返回的普通窗口失败仍走统一无词出口，避免静默冒充成功。
            return _run_failure(exc, "cuda_sidecar")
        except Exception as exc:
            # OSError、畸形 JSON 等协议/进程边界异常不可穿透已完成的 ASR 任务。
            logger.warning(
                f"[{task_id}] word_align sidecar 未约定异常 ({type(exc).__name__}), 转主进程 CPU: {exc}"
            )
            try:
                return _run(
                    self._ensure_word_aligner_cpu(), "cpu",
                    {"sidecar_fallback": type(exc).__name__},
                )
            except Exception as cpu_exc:
                return _run_failure(cpu_exc, "cpu", {"sidecar_fallback": type(exc).__name__})

        segs = attach_words_to_segments(merged_segments, words)
        failed = int(stats.get("failed_windows", 0))
        total = int(stats.get("total_windows", 0))
        stats = {
            **stats, "enabled": True, "language": effective_lang, "provider": "cuda_sidecar",
            "partial": 0 < failed < total,
        }
        if stats["partial"]:
            stats["error"] = (
                "WORD-ALIGN-PARTIAL-FAILURE: "
                f"{failed}/{total} windows failed"
            )
        logger.info(
            f"[{task_id}] word_align via sidecar: "
            f"windows={stats.get('total_windows', 0)} failed={stats.get('failed_windows', 0)} "
            f"words={stats.get('total_words', 0)} lang={effective_lang}"
        )
        return segs, stats

    def _asr_executor(self):
        """mlx 专用单线程执行器 (Metal stream 亲和); gguf/未建 → None (默认线程池)."""
        return self._mlx_exec.executor if self._mlx_exec is not None else None

    def _ensure_engine(self):
        """惰性构造 ASR 引擎 (加载耗时大, 进程内复用): gguf 模块级 build_engine 直调
        (既有 30+ 处 patch 兼容不变); mlx 走 build_mlx_engine (见 asr_mlx.py).
        """
        if self._asr_engine is None:
            if self.asr_backend == "mlx":
                logger.info(
                    f"首次构造 MLX ASR 引擎(model_id={self.mlx_model_id}, "
                    f"quant={self.mlx_quant_bits}, batch={self.mlx_batch_size})"
                )
                self._asr_engine = build_mlx_engine(
                    model_id=self.mlx_model_id,
                    quant_bits=self.mlx_quant_bits,
                    batch_size=self.mlx_batch_size,
                    chunk_sec=self.mlx_chunk_sec,
                )
            elif self.asr_backend == "vllm":
                logger.info(
                    f"首次构造 vLLM HTTP ASR 引擎(base_url={self.vllm_base_url}, "
                    f"model_id={self.vllm_model_id}, concurrency={self.vllm_max_concurrency}, "
                    f"endpoint={self.vllm_endpoint})"
                )
                self._asr_engine = build_vllm_engine(
                    base_url=self.vllm_base_url,
                    model_id=self.vllm_model_id,
                    api_key=self.vllm_api_key,
                    max_concurrency=self.vllm_max_concurrency,
                    chunk_sec=self.vllm_chunk_sec,
                    timeout_sec=self.vllm_timeout_sec,
                    endpoint=self.vllm_endpoint,
                )
            else:
                logger.info(f"首次构造 Qwen3-ASR 引擎(asr_model_dir={self.asr_model_dir})")
                self._asr_engine = build_engine(self.asr_model_dir)
        return self._asr_engine

    def _run_asr_for_backend(self, audio_path, engine, context, *, audio=None):
        """按 asr_backend 分发单次 ASR; GGUF 保留 vendor 自加载语义。"""
        if self.asr_backend == "mlx":
            return run_asr_mlx(
                audio_path, engine, audio=audio,
                language=self.language, temperature=self.temperature, context=context,
            )
        if self.asr_backend == "vllm":
            return run_asr_vllm(
                audio_path, engine, audio=audio,
                language=self.language, temperature=self.temperature, context=context,
            )
        return run_asr(
            audio_path, engine,
            language=self.language, temperature=self.temperature, context=context,
        )

    def cleanup(self):
        """释放引擎资源 (幂等; mlx 引擎清统一内存 cache, gguf 无 cleanup 则跳过)."""
        engine, self._asr_engine = self._asr_engine, None
        engine_cleanup = getattr(engine, "cleanup", None)
        if self._mlx_exec is not None:
            # Card A3: 在引擎同款专职线程上跑 cleanup (Metal stream 亲和), 随后释放线程池
            self._mlx_exec.run_and_close(engine_cleanup)
            logger.info("ASR 引擎已释放 (cleanup)")
        elif callable(engine_cleanup):
            engine_cleanup()
            logger.info("ASR 引擎已释放 (cleanup)")

    async def initialize(self):
        """提前触发引擎加载 (可选, 不调也会 transcribe 时 lazy 加载).

        同时 eager warm embedding extractor (省首个 cluster_merge task 3-5s build
        overhead; 失败仅告警不阻塞); 打 runtime summary; Linux+CUDA validate() fail-fast.
        """
        from src.core.runtime import describe_runtime, detect_runtime

        runtime = detect_runtime()
        runtime.validate()
        logger.info(
            f"[qwen3] {describe_runtime(runtime)} "
            f"effective_num_threads={self.num_threads}"
        )

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self._asr_executor(), self._ensure_engine)
        try:
            await loop.run_in_executor(None, self._ensure_embedding_extractor_fn)
        except Exception as exc:
            logger.warning(
                f"sherpa embedding extractor 预热失败, 留给首次 cluster_merge lazy 加载: {exc}"
            )

    # ==================== 进度回调 ====================

    @staticmethod
    async def _report_progress(callback: Optional[Callable], pct: int, task_id: str):
        if callback is None:
            return
        try:
            if asyncio.iscoroutinefunction(callback):
                await callback(pct)
            else:
                callback(pct)
            logger.debug(f"[{task_id}] 进度: {pct}%")
        except Exception as e:
            logger.warning(f"[{task_id}] progress_callback 异常 (忽略): {e}")

    # ==================== 主入口 ====================

    async def transcribe(
        self,
        audio_path: str,
        task_id: str,
        progress_callback: Optional[Callable] = None,
        output_format: str = "json",
        options: Optional["TranscribeOptions"] = None,
    ) -> Union[Tuple[TranscriptionResult, dict], dict]:
        """执行 ASR + 可选 Diarize/后处理，返回标准结果或 SRT dict。"""
        options = options or TranscribeOptions()
        language = (options.language or "").strip()
        context = build_qwen_context(options.terms)
        start_time = time.time()
        loop = asyncio.get_event_loop()

        await self._report_progress(progress_callback, 5, task_id)

        # 引擎在线程池 lazy 加载, 不阻塞 event loop (mlx 后端钉在专职单线程)
        engine = await loop.run_in_executor(self._asr_executor(), self._ensure_engine)

        await self._report_progress(progress_callback, 10, task_id)

        do_diarize = options.diarize
        do_word_align = options.word_align and output_format == "json"
        decoded = None
        if self.asr_backend != "gguf" or do_diarize or do_word_align:
            decoded = await loop.run_in_executor(None, decode_audio_16k, audio_path)
        asr_kwargs = (
            {"audio": decoded.samples}
            if self.asr_backend != "gguf" and decoded is not None else {}
        )

        if do_diarize:
            # 非默认步长才传 step_samples，保持既有测试桩兼容。
            diarize_kwargs = (
                {"step_samples": max(1, int(round(self.diarize_step_sec * 16000)))}
                if self.diarize_step_sec != 1.0 else {}
            )
            if decoded is not None:
                diarize_kwargs["audio"] = decoded.samples
            asr_future = loop.run_in_executor(
                self._asr_executor(),
                lambda: self._run_asr_for_backend(audio_path, engine, context, **asr_kwargs),
            )
            diarize_future = loop.run_in_executor(
                None,
                lambda: run_diarization_dispatched(
                    audio_path,
                    segmentation_model=self.segmentation_model,
                    embedding_model=self.embedding_model,
                    num_speakers=self.num_speakers,
                    cluster_threshold=self.cluster_threshold,
                    num_threads=self.num_threads,
                    provider=self.provider,
                    **diarize_kwargs,
                ),
            )

            # 收齐两路再抛首个异常，避免孤儿线程继续占用 engine。
            gathered = await asyncio.gather(
                asr_future, diarize_future, return_exceptions=True
            )
            asr_result, turns = gathered
            failures = []
            if isinstance(asr_result, BaseException):
                failures.append(("asr", asr_result))
            if isinstance(turns, BaseException):
                failures.append(("diarize", turns))
            if failures:
                for name, exc in failures:
                    logger.error(
                        f"[{task_id}] QWEN3-PARALLEL-BRANCH-FAILED branch={name} "
                        f"{type(exc).__name__}: {exc}"
                    )
                raise failures[0][1]
        else:
            # diarize=False 真跳过说话人分离与后处理。
            if self.num_speakers is not None:
                logger.info(
                    f"[{task_id}] diarize=false: config num_speakers={self.num_speakers} 闲置不生效"
                )
            asr_result = await loop.run_in_executor(
                self._asr_executor(),
                lambda: self._run_asr_for_backend(audio_path, engine, context, **asr_kwargs),
            )
            turns = []
        await self._report_progress(progress_callback, 80, task_id)

        if do_diarize:
            # 过滤假说话人(短时长 spurious cluster)
            filtered_turns = filter_spurious_speakers(
                turns,
                min_speaker_total=self.spurious_min_total,
                min_speaker_share=self.spurious_min_share,
                audio_duration=asr_result.duration,
            )

            if self.cluster_merge_enabled:
                try:
                    # extractor lazy singleton: 同 worker 多 task 复用, 省 ~5-10s/task
                    extractor_fn = await loop.run_in_executor(
                        None, self._ensure_embedding_extractor_fn
                    )
                    filtered_turns, cluster_log = await loop.run_in_executor(
                        None,
                        lambda: apply_cluster_centroid_merge_to_turns(
                            filtered_turns, audio_path, self, extractor_fn=extractor_fn,
                            audio_16k=decoded.samples if decoded is not None else None,
                        ),
                    )
                    merge_events = [e for e in cluster_log if e.get("action", "").startswith("main_merged") or e.get("action") == "minor_to_main"]
                    if merge_events:
                        logger.info(
                            f"[{task_id}] cluster_merge: {len(merge_events)} merge events, "
                            f"final clusters={len(set(t['speaker'] for t in filtered_turns))}"
                        )
                except Exception as exc:
                    logger.warning(
                        f"[{task_id}] QWEN3-CLUSTER-MERGE-FAILED cluster_merge 失败, 跳过: {exc}"
                    )

            # 文本切分到 turns。优先使用 Qwen3-ASR 内部 chunk 时间窗，避免整段线性切字漂移。
            if asr_result.chunks:
                merged_segments = merge_asr_chunks_and_diarize(asr_result.chunks, filtered_turns)
            else:
                merged_segments = merge_asr_and_diarize(asr_result.text, filtered_turns)

            # short-segment guard 对 JSON/SRT 使用同一组干净段。
            merged_segments, guard_stats = apply_short_segment_guard_to_segments(
                merged_segments, self
            )
            if guard_stats.get("enabled"):
                logger.info(
                    f"[{task_id}] short-guard: drop={guard_stats.get('drop', {}).get('dropped_total', 0)} "
                    f"aba={guard_stats.get('aba', {}).get('changed', 0)} "
                    f"merge_same={guard_stats.get('merge', {}).get('merged', 0)} "
                    f"final_segments={len(merged_segments)}"
                )
        else:
            # diarize=False: 无 turn 边界, 段直接来自 ASR chunk 时间窗
            # (无 chunks 时单段全文兜底). 内部 speaker 恒 0 (Segment.speaker:int
            # 超长段分层切分 (词级→静音) 由 split_long_segments 在 silence_align 后接管.
            filtered_turns = []
            chunk_items = [c for c in asr_result.chunks if getattr(c, "text", "")]
            if chunk_items:
                merged_segments = [
                    Segment(
                        start=float(c.start),
                        end=float(c.end),
                        speaker=0,
                        text=str(c.text),
                    )
                    for c in sorted(chunk_items, key=lambda c: (float(c.start), float(c.end)))
                ]
            elif asr_result.text:
                merged_segments = [
                    Segment(start=0.0, end=float(asr_result.duration), speaker=0, text=asr_result.text)
                ]
            else:
                merged_segments = []

        # silence-aware 切点对齐 (spike 405abf6): 段切点吸附到最近静音中点
        # (60min +33pp); short-guard 之后的干净段上跑, ffmpeg 失败不阻塞主流程.
        merged_segments, silence_stats = await loop.run_in_executor(
            None,
            apply_silence_align_to_segments,
            merged_segments,
            audio_path,
            asr_result.duration,
            self,
        )
        if silence_stats.get("enabled"):
            if silence_stats.get("error"):
                logger.warning(
                    f"[{task_id}] silence-align: ffmpeg 失败, 跳过 ({silence_stats['error']})"
                )
            else:
                logger.info(
                    f"[{task_id}] silence-align: "
                    f"snap_starts={silence_stats.get('snapped_starts', 0)}/{silence_stats.get('total_starts', 0)} "
                    f"snap_ends={silence_stats.get('snapped_ends', 0)}/{silence_stats.get('total_ends', 0)} "
                    f"skip_zero={silence_stats.get('skipped_zero_dur', 0)} "
                    f"tol={silence_stats.get('tolerance_sec')}s "
                    f"speech_regions={silence_stats.get('speech_regions_count', 0)}"
                )

        # word_align 仅 JSON；失败/OOM 不阻塞转录。
        word_align_stats: dict = {"enabled": False}
        if do_word_align:
            await self._report_progress(progress_callback, 85, task_id)
            effective_lang = language or self.word_align_language
            merged_segments, word_align_stats = await loop.run_in_executor(
                None,
                self._word_align_segments,
                audio_path, asr_result.chunks, merged_segments, effective_lang, task_id,
                decoded.samples if decoded is not None else None,
            )
        decoded = None  # 大数组不驻留到后续切段与结果序列化

        # nospk 超长段在 word_align 后按词隙或静音切分。
        if not do_diarize:
            merged_segments, nospk_split_stats = await loop.run_in_executor(
                None,
                apply_nospk_split_to_segments,
                merged_segments,
                audio_path,
                asr_result.duration,
                self,
            )
            if nospk_split_stats.get("enabled"):
                if nospk_split_stats.get("error"):
                    logger.warning(
                        f"[{task_id}] nospk-split: ffmpeg 失败, 跳过 ({nospk_split_stats['error']})"
                    )
                else:
                    logger.info(
                        f"[{task_id}] nospk-split: "
                        f"split={nospk_split_stats.get('split_segments', 0)} "
                        f"produced={nospk_split_stats.get('produced_segments', 0)} "
                        f"word={nospk_split_stats.get('word_split', 0)} "
                        f"silence={nospk_split_stats.get('silence_split', 0)} "
                        f"hard={nospk_split_stats.get('hard_cuts', 0)} "
                        f"final_segments={len(merged_segments)}"
                    )
        else:
            nospk_split_stats = {"enabled": False, "skipped": "diarize_on"}

        # Speaker ID 稳定化: raw cluster int 按总时长降序重映射成 0/1/2/... (Speaker1
        # 恒为说话最多的人, 跨 backend/平台一致, docs/开发/gpu加速/2026-05-22-cuda-
        # diarize-accuracy.md §1); diarize=False 跳过 (内部恒 0 无需重映射).
        if do_diarize:
            merged_segments = relabel_segments_by_duration_desc(merged_segments)

        await self._report_progress(progress_callback, 90, task_id)

        file_hash = await calculate_file_hash(audio_path)
        processing_time = time.time() - start_time

        raw_result = {
            "asr_text": asr_result.text,
            "asr_rtf": asr_result.rtf,
            "asr_duration": asr_result.duration,
            "asr_elapsed": asr_result.elapsed,
            "asr_chunks": [
                {
                    "index": c.index,
                    "start": c.start,
                    "end": c.end,
                    "text": c.text,
                }
                for c in asr_result.chunks
            ],
            "turns": turns,
            "filtered_turns": filtered_turns,
            "word_align": word_align_stats,
            "diarize": do_diarize,
            "nospk_split": nospk_split_stats,
            "engine": "qwen3",
            # Card A2: 后端身份与 MLX 元数据 (缓存/排查用; gguf 时 ASRResult 元字段为 None)
            "asr_backend": getattr(asr_result, "backend", "gguf"),
        }
        if getattr(asr_result, "model_id", None) is not None:
            raw_result["asr_model_id"] = asr_result.model_id
            raw_result["asr_model_revision"] = asr_result.model_revision
            raw_result["asr_metadata"] = asr_result.metadata

        # 转 TranscriptionSegment, speaker int -> "Speaker{i+1}" (JSON/SRT 共用; SRT
        # 也携真 segments 支撑缓存命中重建与 diarize=false 投影, T-A/T-B); word_align
        # 挂的 words 转 WordTimestamp, confidence 暂留 None (MMS score 非 0-1 校准置信度).
        segments = [
            TranscriptionSegment(
                start_time=round(s.start, 2),
                end_time=round(s.end, 2),
                text=s.text,
                # diarize=False 出口转 null (D8): 未做说话人区分, 与"真只有一人"可区分
                speaker=f"Speaker{s.speaker + 1}" if do_diarize else None,
                words=(
                    [
                        WordTimestamp(
                            text=w["text"],
                            start=round(float(w["start"]), 3),
                            end=round(float(w["end"]), 3),
                            confidence=None,
                        )
                        for w in s.words
                    ]
                    if s.words
                    else None
                ),
            )
            for s in merged_segments
        ]
        # diarize=False: speakers 恒 [] (投影/fresh 两路保证一致, T-D #3)
        speakers = sorted(set(seg.speaker for seg in segments)) if do_diarize else []

        if output_format == "srt":
            srt_content = segments_to_srt(merged_segments, include_speaker=do_diarize)
            await self._report_progress(progress_callback, 100, task_id)
            rtf = processing_time / asr_result.duration if asr_result.duration > 0 else 0.0
            logger.info(
                f"[{task_id}] Qwen3 转录完成 (SRT): "
                f"duration={asr_result.duration:.2f}s, "
                f"耗时={processing_time:.2f}s, "
                f"RTF={rtf:.3f}"
            )
            return {
                "format": "srt",
                "content": srt_content,
                "file_name": os.path.basename(audio_path),
                "file_hash": file_hash,
                "duration": asr_result.duration,
                "processing_time": processing_time,
                "raw_result": raw_result,
                "segments": segments,
            }

        transcription_result = TranscriptionResult(
            task_id=task_id,
            file_name=os.path.basename(audio_path),
            file_hash=file_hash,
            duration=asr_result.duration,
            segments=segments,
            speakers=speakers,
            processing_time=processing_time,
        )

        await self._report_progress(progress_callback, 100, task_id)
        logger.info(
            f"[{task_id}] Qwen3 转录完成 (JSON): "
            f"segments={len(segments)}, speakers={len(speakers)}, "
            f"duration={asr_result.duration:.2f}s, 耗时={processing_time:.2f}s"
        )
        return (transcription_result, raw_result)


# ==================== 全局单例(C3 配置接通后从 config 读路径) ====================

_qwen3_singleton: Optional[Qwen3DiarizeTranscriber] = None


def get_qwen3_transcriber() -> Qwen3DiarizeTranscriber:
    """获取 Qwen3 转录器单例 (从 config.qwen3 读模型路径 + preset)"""
    global _qwen3_singleton
    if _qwen3_singleton is not None:
        return _qwen3_singleton

    from src.core.config import config

    q = config.qwen3
    _qwen3_singleton = Qwen3DiarizeTranscriber(
        asr_model_dir=q.asr_model_dir,
        segmentation_model=q.segmentation_model,
        embedding_model=q.embedding_model,
        num_speakers=q.num_speakers,
        cluster_threshold=q.cluster_threshold,
        num_threads=q.num_threads,
        provider=q.provider,
        language=q.language,
        temperature=q.temperature,
        short_segment_guard_enabled=q.short_segment_guard_enabled,
        short_segment_drop_sec=q.short_segment_drop_sec,
        short_segment_aba_max_mid_sec=q.short_segment_aba_max_mid_sec,
        short_segment_merge_same=q.short_segment_merge_same,
        cluster_merge_enabled=q.cluster_merge_enabled,
        cluster_merge_min_main_share=q.cluster_merge_min_main_share,
        cluster_merge_relabel_threshold=q.cluster_merge_relabel_threshold,
        cluster_merge_main_threshold=q.cluster_merge_main_threshold,
        cluster_merge_dominant_share=q.cluster_merge_dominant_share,
        cluster_merge_dominant_threshold=q.cluster_merge_dominant_threshold,
        cluster_merge_dominant_minor_threshold=q.cluster_merge_dominant_minor_threshold,
        silence_align_enabled=q.silence_align_enabled,
        silence_align_tolerance_sec=q.silence_align_tolerance_sec,
        silence_align_min_segment_dur_sec=q.silence_align_min_segment_dur_sec,
        silence_vad_noise_db=q.silence_vad_noise_db,
        silence_vad_min_silence_sec=q.silence_vad_min_silence_sec,
        nospk_split_enabled=q.nospk_split_enabled,
        nospk_split_max_segment_sec=q.nospk_split_max_segment_sec,
        nospk_split_min_segment_sec=q.nospk_split_min_segment_sec,
        word_align_enabled=q.word_align_enabled,
        word_align_language=q.word_align_language,
        word_align_model_path=q.word_align_model_path,
        word_align_provider=q.word_align_provider,
        word_align_batch_size=q.word_align_batch_size,
        word_align_cuda_batch_size=q.word_align_cuda_batch_size,
        word_align_preflight_enabled=q.word_align_preflight_enabled,
        word_align_preflight_free_mib=q.word_align_preflight_free_mib,
        word_align_sidecar_enabled=q.word_align_sidecar_enabled,
        asr_backend=q.asr_backend,
        mlx_model_id=q.mlx_model_id, mlx_quant_bits=q.mlx_quant_bits,
        mlx_batch_size=q.mlx_batch_size, mlx_chunk_sec=q.mlx_chunk_sec,
        diarize_step_sec=q.diarize_step_sec,
        vllm_base_url=q.vllm_base_url, vllm_model_id=q.vllm_model_id,
        vllm_api_key=q.vllm_api_key, vllm_max_concurrency=q.vllm_max_concurrency,
        vllm_chunk_sec=q.vllm_chunk_sec, vllm_timeout_sec=q.vllm_timeout_sec,
        vllm_endpoint=q.vllm_endpoint,
    )
    # transcriber 需要 embedding_model 字段 (build_embedding_extractor_fn 鸭子类型读)
    _qwen3_singleton.embedding_model = q.embedding_model
    return _qwen3_singleton


def reset_qwen3_transcriber_singleton():
    """重置单例(仅测试用)"""
    global _qwen3_singleton
    _qwen3_singleton = None
