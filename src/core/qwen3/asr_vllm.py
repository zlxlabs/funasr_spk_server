"""Qwen3 vLLM HTTP 侧车并发批解码后端 (Card C2).

设计原则:
- 与 ~/vllm/.venv (`vllm serve Qwen/Qwen3-ASR-1.7B`) 物理进程隔离，彻底避免
  vLLM (PyTorch 2.10/cuDNN) 与主服务 (onnxruntime-gpu) 同进程动态库冲突与显存争抢。
- 复用 asr_mlx.py 的低能量音频切分 (`split_audio_low_energy_chunks`) 与跨块文本拼接
  (`_join_chunk_texts`)，通过 httpx.AsyncClient 并发把整段音频的全部 30s 切片
  压入 vLLM 连续批处理队列，严格保序拼回 ASRResult(backend="vllm")。
- 支持两种 OpenAI 兼容端点:
  - "chat" (`/v1/chat/completions`, 默认): 支持 system context 传热词/专有名词 (`terms`)
    与 `data:audio/wav;base64,...` 音频，自动剥离 `language <X><asr_text>` 前缀。
  - "transcriptions" (`/v1/audio/transcriptions`): 标准 multipart 音频转写接口。
"""
from __future__ import annotations

import asyncio
import base64
import io
import time
import wave
from typing import Any, Optional, Sequence, Tuple

import httpx
import numpy as np
import psutil
from loguru import logger

from src.core.qwen3.asr import ASRChunkItem, ASRResult
from src.core.qwen3.asr_mlx import _join_chunk_texts, split_audio_low_energy_chunks
from src.core.qwen3.audio_io import load_audio_mono_16k

VLLM_REQUEST_FAILED = "QWEN3-VLLM-REQUEST-FAILED"
VLLM_LENGTH_TRUNCATED = "QWEN3-VLLM-LENGTH-TRUNCATED"
_ASR_TEXT_TAG = "<asr_text>"

# 与 vLLM Qwen3ASRForConditionalGeneration.supported_languages 对齐的完整 58 语种映射
_VLLM_SUPPORTED_ISO_LANGUAGES = {
    "af": "afrikaans", "ar": "arabic", "hy": "armenian", "az": "azerbaijani",
    "be": "belarusian", "bs": "bosnian", "bg": "bulgarian", "ca": "catalan",
    "zh": "chinese", "hr": "croatian", "cs": "czech", "da": "danish",
    "nl": "dutch", "en": "english", "et": "estonian", "fi": "finnish",
    "fr": "french", "gl": "galician", "de": "german", "el": "greek",
    "he": "hebrew", "hi": "hindi", "hu": "hungarian", "is": "icelandic",
    "id": "indonesian", "it": "italian", "ja": "japanese", "kn": "kannada",
    "kk": "kazakh", "ko": "korean", "lv": "latvian", "lt": "lithuanian",
    "mk": "macedonian", "ms": "malay", "mr": "marathi", "mi": "maori",
    "ne": "nepali", "no": "norwegian", "fa": "persian", "pl": "polish",
    "pt": "portuguese", "ro": "romanian", "ru": "russian", "sr": "serbian",
    "sk": "slovak", "sl": "slovenian", "es": "spanish", "sw": "swahili",
    "sv": "swedish", "tl": "tagalog", "ta": "tamil", "th": "thai",
    "tr": "turkish", "uk": "ukrainian", "ur": "urdu", "vi": "vietnamese",
    "cy": "welsh",
}
_LANG_NAME_TO_ISO = {name: code for code, name in _VLLM_SUPPORTED_ISO_LANGUAGES.items()}
_LANG_NAME_TO_ISO.update(
    {
        "cantonese": "zh",
        "mandarin": "zh",
        "yue": "zh",
        "cmn": "zh",
        "fil": "tl",
        "nb": "no",
        "nn": "no",
        "iw": "he",
        "in": "id",
    }
)


def encode_pcm16_wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    """将 16kHz 单声道 float32 波形编码为标准 PCM16 WAV 字节（零外部依赖）。"""
    arr = np.asarray(audio, dtype=np.float32)
    pcm = np.clip(arr, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def strip_qwen3_asr_tags(text: str) -> str:
    """剥离 Qwen3-ASR 原始输出的 'language <lang><asr_text>' 前缀并去首尾空白。"""
    if not text:
        return ""
    if _ASR_TEXT_TAG in text:
        _, text = text.rsplit(_ASR_TEXT_TAG, 1)
    return text.strip()


_AUTO_LANGUAGE_SENTINELS = frozenset({"", "auto", "none"})


def _normalize_vllm_language(language: Optional[str]) -> Optional[str]:
    """零外部依赖的语种规范化: None/空串/'auto'/'none' → None (原生中英自动检测)。"""
    if language is None:
        return None
    stripped = str(language).strip()
    if stripped.lower() in _AUTO_LANGUAGE_SENTINELS:
        return None
    return stripped


def _normalize_iso_language(language: Optional[str]) -> Optional[str]:
    """将配置/请求语种归一化为 vLLM /v1/audio/transcriptions 接受的 ISO 码（auto→None）。

    完整覆盖 vLLM Qwen3-ASR 58 语种与 BCP-47 地区/文字标签（如 zh-CN / en_US / pt-BR / yue-HK）；
    传入不受支持的显式语种时直接 fail-loud 抛 ValueError，绝不静默回退自动检测。
    """
    forced = _normalize_vllm_language(language)
    if forced is None:
        return None
    low = forced.lower().replace("_", "-")
    if low in _VLLM_SUPPORTED_ISO_LANGUAGES:
        return low
    if low in _LANG_NAME_TO_ISO:
        return _LANG_NAME_TO_ISO[low]
    primary = low.split("-", 1)[0]
    if primary in _VLLM_SUPPORTED_ISO_LANGUAGES:
        return primary
    if primary in _LANG_NAME_TO_ISO:
        return _LANG_NAME_TO_ISO[primary]
    raise ValueError(
        f"{VLLM_REQUEST_FAILED}: 不支持的 vLLM transcriptions 语种 {language!r}"
    )


def build_vllm_chat_payload(
    wav_bytes: bytes,
    *,
    model_id: str,
    language: Optional[str] = None,
    context: str = "",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """构造 vLLM /v1/chat/completions Qwen3-ASR 请求体。"""
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    messages: list[dict[str, Any]] = []
    ctx = (context or "").strip()
    if ctx:
        messages.append({"role": "system", "content": ctx})
    user_content: list[dict[str, Any]] = [
        {"type": "audio_url", "audio_url": {"url": f"data:audio/wav;base64,{b64}"}}
    ]
    forced = _normalize_vllm_language(language)
    if forced is not None:
        # 显式语种提示（auto/None 时不附加文本，走模型原生中英文自动检测）
        user_content.append({"type": "text", "text": f"Transcribe in {forced}."})
    messages.append({"role": "user", "content": user_content})
    return {
        "model": model_id,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }


class VllmAsrEngine:
    """vLLM OpenAI 兼容 HTTP 异步并发客户端（单实例复用，线程安全）。"""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        model_id: str = "Qwen/Qwen3-ASR-1.7B",
        api_key: str = "",
        max_concurrency: int = 32,
        chunk_sec: float = 30.0,
        timeout_sec: float = 120.0,
        endpoint: str = "chat",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key or ""
        self.max_concurrency = max(1, int(max_concurrency))
        self.chunk_sec = float(chunk_sec)
        self.timeout_sec = float(timeout_sec)
        self.endpoint = endpoint if endpoint in ("chat", "transcriptions") else "chat"
        self._transport = transport

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _send_one_chunk(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        chunk_idx: int,
        wav_bytes: bytes,
        *,
        language: Optional[str],
        context: str,
        temperature: float,
    ) -> str:
        """发送单个音频切片，遇瞬态 5xx / 网络抖动重试一次，持续失败 fail-loud。"""
        max_attempts = 2
        last_err = ""
        for attempt in range(1, max_attempts + 1):
            try:
                async with sem:
                    if self.endpoint == "transcriptions":
                        data: dict[str, str] = {
                            "model": self.model_id,
                            "temperature": str(float(temperature)),
                        }
                        iso_lang = _normalize_iso_language(language)
                        if iso_lang is not None:
                            data["language"] = iso_lang
                        if context and context.strip():
                            data["prompt"] = context.strip()
                        resp = await client.post(
                            f"{self.base_url}/v1/audio/transcriptions",
                            data=data,
                            files={"file": (f"chunk_{chunk_idx}.wav", wav_bytes, "audio/wav")},
                            headers=self._headers(),
                        )
                    else:
                        payload = build_vllm_chat_payload(
                            wav_bytes,
                            model_id=self.model_id,
                            language=language,
                            context=context,
                            temperature=temperature,
                        )
                        resp = await client.post(
                            f"{self.base_url}/v1/chat/completions",
                            json=payload,
                            headers=self._headers(),
                        )

                if resp.status_code == 200:
                    try:
                        body = resp.json()
                    except ValueError as exc:
                        last_err = f"invalid JSON body: {exc}"
                        break
                    if not isinstance(body, dict):
                        last_err = f"malformed JSON root type: {type(body).__name__}"
                        break
                    if self.endpoint == "transcriptions":
                        raw_text = body.get("text")
                        if not isinstance(raw_text, str):
                            last_err = f"malformed transcriptions response (missing string 'text'): {str(body)[:200]}"
                            break
                    else:
                        choices = body.get("choices")
                        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                            last_err = f"malformed chat response (missing choices[0]): {str(body)[:200]}"
                            break
                        choice = choices[0]
                        if choice.get("finish_reason") == "length":
                            raise RuntimeError(
                                f"{VLLM_LENGTH_TRUNCATED}: chat response reached max_tokens "
                                f"for chunk={chunk_idx}"
                            )
                        msg = choice.get("message")
                        raw_text = msg.get("content") if isinstance(msg, dict) else None
                        if not isinstance(raw_text, str):
                            last_err = f"malformed chat response (missing string message.content): {str(body)[:200]}"
                            break
                    return strip_qwen3_asr_tags(raw_text)

                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code >= 500 and attempt < max_attempts:
                    await asyncio.sleep(0.2 * attempt)
                    continue
                break
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < max_attempts:
                    await asyncio.sleep(0.2 * attempt)
                    continue
                break

        raise RuntimeError(
            f"{VLLM_REQUEST_FAILED}: chunk={chunk_idx} endpoint={self.endpoint} "
            f"url={self.base_url} failed after {max_attempts} attempts: {last_err}"
        )

    async def transcribe_chunks_async(
        self,
        chunks: Sequence[Tuple[np.ndarray, float]],
        *,
        sr: int = 16000,
        language: Optional[str] = None,
        context: str = "",
        temperature: float = 0.0,
    ) -> list[str]:
        """并发提交全部音频切片并按原顺序返回清洗后的文本列表。"""
        if not chunks:
            return []
        sem = asyncio.Semaphore(self.max_concurrency)
        limits = httpx.Limits(
            max_connections=self.max_concurrency + 8,
            max_keepalive_connections=self.max_concurrency,
        )
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self.timeout_sec),
            "limits": limits,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            tasks = [
                self._send_one_chunk(
                    client,
                    sem,
                    idx,
                    encode_pcm16_wav_bytes(wav, sr=sr),
                    language=language,
                    context=context,
                    temperature=temperature,
                )
                for idx, (wav, _offset) in enumerate(chunks)
            ]
            return list(await asyncio.gather(*tasks))

    def cleanup(self) -> None:
        """兼容 Qwen3DiarizeTranscriber.cleanup 钩子（无本地 GPU 显存需释放）。"""
        return None


def build_vllm_engine(
    *,
    base_url: str = "http://127.0.0.1:8000",
    model_id: str = "Qwen/Qwen3-ASR-1.7B",
    api_key: str = "",
    max_concurrency: int = 32,
    chunk_sec: float = 30.0,
    timeout_sec: float = 120.0,
    endpoint: str = "chat",
) -> VllmAsrEngine:
    """构造 VllmAsrEngine 实例（供 Qwen3DiarizeTranscriber._ensure_engine 调用）。"""
    return VllmAsrEngine(
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        max_concurrency=max_concurrency,
        chunk_sec=chunk_sec,
        timeout_sec=timeout_sec,
        endpoint=endpoint,
    )


def run_asr_vllm(
    audio_path: str,
    engine: VllmAsrEngine,
    *,
    language: Optional[str] = None,
    temperature: float = 0.0,
    context: str = "",
    audio: Optional[np.ndarray] = None,
) -> ASRResult:
    """在同步 worker 线程内运行 vLLM 并发批解码并返回标准 ASRResult。"""
    t0 = time.perf_counter()
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    if audio is None:
        audio, sr = load_audio_mono_16k(audio_path)
    else:
        sr = 16000
    duration_sec = float(len(audio)) / float(sr) if sr > 0 else 0.0
    if len(audio) == 0:
        rss_after_mb = proc.memory_info().rss / (1024 * 1024)
        return ASRResult(
            text="",
            items=[],
            chunks=[],
            duration=0.0,
            elapsed=time.perf_counter() - t0,
            rtf=0.0,
            peak_rss_mb=max(rss_before_mb, rss_after_mb),
            rss_delta_mb=rss_after_mb - rss_before_mb,
            backend="vllm",
            model_id=engine.model_id,
            metadata={"endpoint": engine.endpoint, "n_chunks": 0},
        )

    raw_chunks = split_audio_low_energy_chunks(
        audio, sr=sr, max_chunk_sec=engine.chunk_sec
    )
    texts = asyncio.run(
        engine.transcribe_chunks_async(
            raw_chunks,
            sr=sr,
            language=language,
            context=context,
            temperature=temperature,
        )
    )

    chunk_items: list[ASRChunkItem] = []
    for idx, ((wav, offset_sec), text) in enumerate(zip(raw_chunks, texts)):
        dur = float(len(wav)) / float(sr)
        chunk_items.append(ASRChunkItem(index=idx, start=offset_sec, end=offset_sec + dur, text=text))

    full_text = _join_chunk_texts([item.text for item in chunk_items])
    elapsed = time.perf_counter() - t0
    rtf = elapsed / duration_sec if duration_sec > 0 else 0.0
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    logger.info(
        f"[qwen3-vllm] 完成 {len(chunk_items)} chunks ({duration_sec:.1f}s 音频) "
        f"耗时 {elapsed:.2f}s (RTF={rtf:.4f}, "
        f"concurrency={engine.max_concurrency}, endpoint={engine.endpoint})"
    )
    return ASRResult(
        text=full_text,
        items=[],
        chunks=chunk_items,
        duration=duration_sec,
        elapsed=elapsed,
        rtf=rtf,
        peak_rss_mb=max(rss_before_mb, rss_after_mb),
        rss_delta_mb=rss_after_mb - rss_before_mb,
        backend="vllm",
        model_id=engine.model_id,
        metadata={
            "endpoint": engine.endpoint,
            "n_chunks": len(chunk_items),
            "max_concurrency": engine.max_concurrency,
        },
    )
