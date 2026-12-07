"""轻量音频加载 — 16kHz 单声道 float32.

从 diarize.py 抽出 (DRY): diarize / diarize_ort / word_align sidecar 共用. 只依赖
soundfile + 惰性 librosa, **不碰 sherpa / ASR / diarize 机器**, 让 word_align
sidecar 能瘦入口 import 它 (codex #9, 不拖 sherpa).

并发安全 (Refs #71): libsndfile 1.2.0 内置 libmpg123, 其 mpeg_init 全局初始化无锁,
多线程同刻解码会 SIGBUS (Mac Studio IPS 崩溃报告 Thread 1/14 同刻崩在
`libsndfile_arm64.dylib: mpeg_init`)。因此本模块所有 libsndfile 调用与
librosa.load 兜底统一走进程级 _DECODE_LOCK 串行; 声道混音与 librosa.resample
是纯 numpy 计算, 留在锁外。vendor 侧 (qwen_asr_gguf inference/audio.py) 的
load_audio_numpy 共用同一把锁。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import soundfile as sf

TARGET_SAMPLE_RATE = 16000

# 进程级解码互斥锁: 覆盖本模块 sf.read / librosa.load 兜底, 以及 vendor
# qwen_asr_gguf/inference/audio.py 的 sf.info / sf.read (Refs #71 SIGBUS)。
_DECODE_LOCK = threading.Lock()


@dataclass(frozen=True)
class DecodedAudio:
    """单条音频的解码产物 (16kHz 单声道 float32)。

    samples: 单声道波形; sample_rate: 实际采样率 (16k 路径恒为 16000);
    source_path: 解码来源路径 (日志/诊断用)。frozen 保证解码结果不被下游原地改写。
    """

    samples: np.ndarray
    sample_rate: int = 16000
    source_path: str = ""


def decode_audio_16k(audio_path: str) -> DecodedAudio:
    """读音频 → 解码 → 混音单声道 → 重采样 16kHz, 返回 DecodedAudio.

    纯解码段 (sf.read / librosa.load 兜底) 在 _DECODE_LOCK 内串行执行 —
    libsndfile 1.2.0 的 mpeg 解码器初始化非线程安全 (Refs #71 SIGBUS);
    混音 (mean) 与重采样 (librosa.resample) 是纯 numpy/信号处理, 在锁外执行。
    """
    try:
        with _DECODE_LOCK:
            audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    except Exception:
        # soundfile 解不开的容器 (m4a/aac 等) 才走 librosa 兜底。注意 mp3 并非
        # "soundfile 不支持": libsndfile 1.2.0 已原生支持 mp3, 走上面 sf.read 路径,
        # 其内置 mpeg 解码器正是必须 _DECODE_LOCK 串行的原因 (Refs #71)。
        import librosa

        with _DECODE_LOCK:
            audio, _sr = librosa.load(audio_path, sr=TARGET_SAMPLE_RATE, mono=True)
        return DecodedAudio(
            samples=audio.astype(np.float32),
            sample_rate=TARGET_SAMPLE_RATE,
            source_path=audio_path,
        )

    # ---- 锁外: 声道混音 (纯 numpy) ----
    if audio.shape[1] == 1:
        # 单声道零拷贝 view: 3h WAV mean(axis=1) 会再拷一份 691 MB 数组
        samples = audio[:, 0]
    else:
        # 多声道取各声道平均混为单声道 — 与 librosa mono=True 及 Qwen3 ASR 侧
        # (vendor audio.py load_audio_numpy mean(axis=1)) 的混音方式一致;
        # 取单声道 [:, 0] 会丢掉双声道录音的右声道说话人。
        samples = audio.mean(axis=1)

    # ---- 锁外: 重采样 (纯信号处理) ----
    if sample_rate != TARGET_SAMPLE_RATE:
        import librosa

        samples = librosa.resample(
            samples, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE
        )
        sample_rate = TARGET_SAMPLE_RATE
    return DecodedAudio(
        samples=samples, sample_rate=sample_rate, source_path=audio_path
    )


def load_audio_mono_16k(audio_path: str) -> tuple[np.ndarray, int]:
    """读音频并归一为 16kHz 单声道 float32 (decode_audio_16k 的 tuple 兼容视图).

    签名与返回语义和抽出 DecodedAudio 之前完全一致, 既有调用方 (diarize /
    diarize_ort / word_align sidecar) 无需改动。
    """
    decoded = decode_audio_16k(audio_path)
    return decoded.samples, decoded.sample_rate
