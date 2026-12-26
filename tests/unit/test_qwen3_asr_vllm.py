"""Qwen3 vLLM HTTP 侧车批解码后端单测 (Card C2).

覆盖核心行为契约:
1. PCM16 WAV 编码头与采样数准确, `<asr_text>` 语种前缀清洗干净。
2. VllmAsrEngine 并发调度多 chunk (受 max_concurrency 限流), 严格保序返回,
   自动透传 terms/context 到 system 消息, 支持 auto 语种与 transcriptions 端点。
3. 瞬态 5xx/连接抖动重试一次; 持续失败 fail-loud 抛 QWEN3-VLLM-REQUEST-FAILED。
4. Config 校验: asr_backend=vllm 非法 URL/空模型名 fail-fast; env 覆盖生效。
5. 缓存配方隔离: build_qwen3_run_recipe 对 vllm 生成 vllm-<hash>, 不与 gguf/mlx 混命中。
"""
from __future__ import annotations

import asyncio
import json
import wave
import io
from unittest.mock import patch

import httpx
import numpy as np
import pytest


def test_encode_pcm16_wav_bytes_and_strip_asr_tags():
    from src.core.qwen3.asr_vllm import encode_pcm16_wav_bytes, strip_qwen3_asr_tags

    audio = np.array([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=np.float32)
    raw = encode_pcm16_wav_bytes(audio, sr=16000)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 5

    assert strip_qwen3_asr_tags("language Chinese<asr_text>你好，世界。") == "你好，世界。"
    assert strip_qwen3_asr_tags("language English<asr_text>Hello NeurIPS 2026.") == "Hello NeurIPS 2026."
    assert strip_qwen3_asr_tags("  普通文本无标签  ") == "普通文本无标签"
    assert strip_qwen3_asr_tags("") == ""


def test_vllm_chat_engine_concurrent_ordered_with_context_and_concurrency_cap(tmp_path, monkeypatch):
    """并发发多 chunk 到 mock /v1/chat/completions: 保序、透传 context、限流不超并发上限."""
    from types import SimpleNamespace

    import soundfile as sf
    from src.core.qwen3 import asr_vllm
    from src.core.qwen3.asr_vllm import VllmAsrEngine, run_asr_vllm

    # 写 65s 音频 + chunk_sec=30s → 切成 3~4 段
    sr = 16000
    audio = np.zeros(sr * 65, dtype=np.float32)
    wav_path = tmp_path / "long_65s.wav"
    sf.write(str(wav_path), audio, sr)

    in_flight = 0
    peak_in_flight = 0
    seen_payloads: list[dict] = []
    call_idx = 0
    both_entered = asyncio.Event()
    second_finished = asyncio.Event()
    third_entered_while_pair_active = False
    completion_order: list[int] = []
    _timeout = 2.0
    third_attempted = asyncio.Event()
    third_acquired = asyncio.Event()
    acquire_attempts = 0

    class ObservedSemaphore(asyncio.Semaphore):
        """只观察第三次获取，排队与放行仍由真实信号量执行。"""

        async def acquire(self):
            nonlocal acquire_attempts
            acquire_attempts += 1
            if acquire_attempts != 3:
                return await super().acquire()
            assert self.locked(), "第 3 个请求获取并发槽时必须被挡住"
            # 回调运行前，真实 acquire() 已把当前任务排入等待队列并挂起。
            asyncio.get_running_loop().call_soon(third_attempted.set)
            acquired = await super().acquire()
            third_acquired.set()
            return acquired

    monkeypatch.setattr(asr_vllm, "asyncio", SimpleNamespace(
        Semaphore=ObservedSemaphore, gather=asyncio.gather, run=asyncio.run,
    ))

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight, call_idx, third_entered_while_pair_active
        assert request.url.path == "/v1/chat/completions"
        assert request.headers.get("authorization") == "Bearer secret-k"
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        my_idx = call_idx
        call_idx += 1

        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        if my_idx >= 2 and in_flight > 2:
            third_entered_while_pair_active = True
        try:
            # 第 3 个请求实际排队后，再让第二个请求先完成，确定性验证限流与保序。
            if my_idx == 0:
                await asyncio.wait_for(both_entered.wait(), timeout=_timeout)
                await asyncio.wait_for(second_finished.wait(), timeout=_timeout)
            elif my_idx == 1:
                both_entered.set()
                await asyncio.wait_for(third_attempted.wait(), timeout=_timeout)
                assert not third_acquired.is_set(), "前两个请求在途时第 3 个请求不得拿到并发槽"
                assert not third_entered_while_pair_active, "前两个请求在途时第 3 个请求不得进入"
                assert in_flight == 2, f"释放前前两个请求必须同时在途，实际 in_flight={in_flight}"
            completion_order.append(my_idx)
        finally:
            if my_idx == 1:
                both_entered.set()
                second_finished.set()
            in_flight -= 1

        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": f"language Chinese<asr_text>第{my_idx}段文本"}}
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    engine = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        api_key="secret-k",
        max_concurrency=2,
        chunk_sec=30.0,
        timeout_sec=10.0,
        endpoint="chat",
        transport=transport,
    )

    res = run_asr_vllm(
        str(wav_path), engine, language="auto", temperature=0.0, context="专有名词: 人工智能"
    )
    assert res.backend == "vllm"
    assert len(res.chunks) >= 3
    assert third_acquired.is_set(), "排队的第 3 个请求最终必须拿到并发槽"
    assert peak_in_flight == 2
    assert not third_entered_while_pair_active
    assert completion_order.index(1) < completion_order.index(0)
    assert [c.text for c in res.chunks] == [f"第{i}段文本" for i in range(len(res.chunks))]
    assert res.text == "".join(f"第{i}段文本" for i in range(len(res.chunks)))
    # 验证 context 进入 system message 且 audio_url 为 data:audio/wav;base64
    first_msgs = seen_payloads[0]["messages"]
    assert first_msgs[0] == {"role": "system", "content": "专有名词: 人工智能"}
    user_parts = first_msgs[1]["content"]
    assert user_parts[0]["type"] == "audio_url"
    assert user_parts[0]["audio_url"]["url"].startswith("data:audio/wav;base64,")


def test_vllm_transcriptions_endpoint_and_language_mapping(tmp_path):
    """endpoint='transcriptions' 走 /v1/audio/transcriptions; language=auto 不传, Chinese→zh."""
    import soundfile as sf
    from src.core.qwen3.asr_vllm import VllmAsrEngine, run_asr_vllm

    wav_path = tmp_path / "short_5s.wav"
    sf.write(str(wav_path), np.zeros(16000 * 5, dtype=np.float32), 16000)

    seen_bodies: list[bytes] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        seen_bodies.append(request.content)
        return httpx.Response(200, json={"text": "Hello world."})

    engine = VllmAsrEngine(
        base_url="http://127.0.0.1:8000/",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="transcriptions",
        transport=httpx.MockTransport(handler),
    )

    r_auto = run_asr_vllm(str(wav_path), engine, language="auto")
    assert r_auto.text == "Hello world."
    assert b'name="language"' not in seen_bodies[0]

    r_zh = run_asr_vllm(str(wav_path), engine, language="Chinese")
    assert r_zh.text == "Hello world."
    assert b'name="language"' in seen_bodies[1]
    assert b"\r\n\r\nzh\r\n" in seen_bodies[1]

    # 扩展语种表 (Dutch -> nl) 与 BCP-47 地区码 (zh-CN / en_US / pt-BR / yue-HK) 规范化
    r_nl = run_asr_vllm(str(wav_path), engine, language="Dutch")
    assert r_nl.text == "Hello world."
    assert b"\r\n\r\nnl\r\n" in seen_bodies[2]

    for idx, (lang_in, expected_iso) in enumerate(
        [("zh-CN", b"zh"), ("en_US", b"en"), ("pt-BR", b"pt"), ("yue-HK", b"zh")],
        start=3,
    ):
        r_reg = run_asr_vllm(str(wav_path), engine, language=lang_in)
        assert r_reg.text == "Hello world."
        assert b"\r\n\r\n" + expected_iso + b"\r\n" in seen_bodies[idx]

    # 显式传入不支持的语种必须 fail-loud，绝不静默回退自动检测
    with pytest.raises(ValueError, match="QWEN3-VLLM-REQUEST-FAILED"):
        run_asr_vllm(str(wav_path), engine, language="Klingon")


def test_vllm_chunk_text_boundary_preserves_english_spacing_and_cjk_join(tmp_path):
    """跨 chunk 拼接：英文边界补空格防粘连，中文边界保持紧密拼接。"""
    import soundfile as sf
    from src.core.qwen3.asr_vllm import VllmAsrEngine, run_asr_vllm

    wav_path = tmp_path / "en_45s.wav"
    sf.write(str(wav_path), np.zeros(16000 * 45, dtype=np.float32), 16000)

    idx = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal idx
        text = f"chunk{idx}word"
        idx += 1
        return httpx.Response(200, json={"text": text})

    engine = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        max_concurrency=1,
        chunk_sec=30.0,
        endpoint="transcriptions",
        transport=httpx.MockTransport(handler),
    )
    res = run_asr_vllm(str(wav_path), engine, language="en")
    assert len(res.chunks) >= 2
    assert res.text == " ".join(f"chunk{i}word" for i in range(len(res.chunks)))


def test_vllm_malformed_200_response_fails_loud_while_valid_empty_text_succeeds(tmp_path):
    """HTTP 200 但响应结构异常必须 fail-loud; 真实静音空串 {"text": ""} 正常返回空串."""
    import soundfile as sf
    from src.core.qwen3.asr_vllm import VLLM_REQUEST_FAILED, VllmAsrEngine, run_asr_vllm

    wav_path = tmp_path / "m.wav"
    sf.write(str(wav_path), np.zeros(16000 * 2, dtype=np.float32), 16000)

    # 1. chat 返回 200 但 choices 为空 → 必须 fail-loud
    eng_bad_chat = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="chat",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": []})),
    )
    with pytest.raises(RuntimeError, match=VLLM_REQUEST_FAILED):
        run_asr_vllm(str(wav_path), eng_bad_chat, language="auto")

    # 2. transcriptions 返回 200 但缺 text 字段 → 必须 fail-loud
    eng_bad_tx = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="transcriptions",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"error": "bad"})),
    )
    with pytest.raises(RuntimeError, match=VLLM_REQUEST_FAILED):
        run_asr_vllm(str(wav_path), eng_bad_tx, language="auto")

    # 3. transcriptions 返回合法空串 (静音) → 正常返回 ""
    eng_silence = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="transcriptions",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"text": ""})),
    )
    assert run_asr_vllm(str(wav_path), eng_silence, language="auto").text == ""




def test_vllm_chat_length_finish_reason_fails_loud(tmp_path):
    """chat 端点长度截断不能当作完整转写交付。"""
    import soundfile as sf
    from src.core.qwen3.asr_vllm import VllmAsrEngine, run_asr_vllm

    wav_path = tmp_path / "truncated.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
    engine = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="chat",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={
                    "choices": [{
                        "finish_reason": "length",
                        "message": {"content": "不完整文本"},
                    }]
                },
            )
        ),
    )

    with pytest.raises(RuntimeError, match="QWEN3-VLLM-LENGTH-TRUNCATED"):
        run_asr_vllm(str(wav_path), engine, language="auto")


def test_vllm_chat_stop_finish_reason_remains_successful(tmp_path):
    import soundfile as sf
    from src.core.qwen3.asr_vllm import VllmAsrEngine, run_asr_vllm

    wav_path = tmp_path / "complete.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
    engine = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="chat",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                200,
                json={
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": "完整文本"},
                    }]
                },
            )
        ),
    )

    assert run_asr_vllm(str(wav_path), engine, language="auto").text == "完整文本"




def test_vllm_4xx_error_preserves_server_diagnostic(tmp_path):
    import soundfile as sf
    from src.core.qwen3.asr_vllm import VLLM_REQUEST_FAILED, VllmAsrEngine, run_asr_vllm

    wav_path = tmp_path / "bad_request.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
    engine = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="chat",
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                400, text="terms exceed model context window"
            )
        ),
    )

    with pytest.raises(RuntimeError) as exc:
        run_asr_vllm(str(wav_path), engine, language="auto")
    assert VLLM_REQUEST_FAILED in str(exc.value)
    assert "terms exceed model context window" in str(exc.value)


def test_vllm_transient_503_retries_once_and_persistent_500_fails_loud(tmp_path, monkeypatch):
    import soundfile as sf
    from types import SimpleNamespace
    from src.core.qwen3 import asr_vllm
    from src.core.qwen3.asr_vllm import VLLM_REQUEST_FAILED, VllmAsrEngine, run_asr_vllm

    sleeps = []

    async def record_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(asr_vllm, "asyncio", SimpleNamespace(
        sleep=record_sleep, Semaphore=asyncio.Semaphore, gather=asyncio.gather, run=asyncio.run
    ))

    wav_path = tmp_path / "s.wav"
    sf.write(str(wav_path), np.zeros(16000 * 2, dtype=np.float32), 16000)

    # 1. 首次 503，重试成功
    attempts = 0

    async def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{"message": {"content": "恢复成功"}}]})

    eng_ok = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="chat",
        transport=httpx.MockTransport(flaky),
    )
    assert run_asr_vllm(str(wav_path), eng_ok, language="auto").text == "恢复成功"
    assert attempts == 2

    # 2. 持续 500 必须 fail-loud 抛错，绝不静默返回空串
    async def always_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    eng_bad = VllmAsrEngine(
        base_url="http://127.0.0.1:8000",
        model_id="Qwen/Qwen3-ASR-1.7B",
        endpoint="chat",
        transport=httpx.MockTransport(always_500),
    )
    with pytest.raises(RuntimeError, match=VLLM_REQUEST_FAILED):
        run_asr_vllm(str(wav_path), eng_bad, language="auto")
    assert sleeps == [0.2, 0.2]


def test_vllm_config_env_override_validation_and_cache_recipe(monkeypatch):
    from src.core.config import Config
    from src.core.database import build_qwen3_run_recipe
    from src.core.qwen3.vllm_config import VLLM_CONFIG_INVALID, validate_qwen3_vllm_runtime

    monkeypatch.setenv("FUNASR_DEFAULT_ENGINE", "qwen3")
    monkeypatch.setenv("FUNASR_QWEN3_ASR_BACKEND", "vllm")
    monkeypatch.setenv("FUNASR_QWEN3_VLLM_BASE_URL", "http://127.0.0.1:8012")
    monkeypatch.setenv("FUNASR_QWEN3_VLLM_MODEL_ID", "Qwen/Qwen3-ASR-1.7B")
    monkeypatch.setenv("FUNASR_QWEN3_VLLM_MAX_CONCURRENCY", "16")
    monkeypatch.setenv("FUNASR_QWEN3_VLLM_CHUNK_SEC", "25.0")
    monkeypatch.setenv("FUNASR_QWEN3_VLLM_ENDPOINT", "transcriptions")

    cfg = Config.load_from_file(strict=False)
    assert cfg.qwen3.asr_backend == "vllm"
    assert cfg.qwen3.vllm_base_url == "http://127.0.0.1:8012"
    assert cfg.qwen3.vllm_max_concurrency == 16
    assert cfg.qwen3.vllm_chunk_sec == 25.0
    assert cfg.qwen3.vllm_endpoint == "transcriptions"

    errs: list[str] = []
    validate_qwen3_vllm_runtime(cfg, errs)
    assert errs == []

    # 非法 base_url 必须 fail-fast
    cfg.qwen3.vllm_base_url = "ftp://bad"
    validate_qwen3_vllm_runtime(cfg, errs)
    assert any(VLLM_CONFIG_INVALID in e for e in errs)

    # 缓存配方隔离: vllm 返回 vllm-<12hex>, 与 gguf/mlx 互异, 且更换 base_url 必变配方
    r_vllm = build_qwen3_run_recipe(
        asr_backend="vllm",
        diarize=True,
        diarize_backend="ort_cuda",
        step_sec=2.0,
        vllm_base_url="http://127.0.0.1:8000",
        vllm_model_id="Qwen/Qwen3-ASR-1.7B",
        vllm_chunk_sec=30.0,
        vllm_endpoint="chat",
    )
    r_vllm_other_url = build_qwen3_run_recipe(
        asr_backend="vllm",
        diarize=True,
        diarize_backend="ort_cuda",
        step_sec=2.0,
        vllm_base_url="http://127.0.0.1:8018",
        vllm_model_id="Qwen/Qwen3-ASR-1.7B",
        vllm_chunk_sec=30.0,
        vllm_endpoint="chat",
    )
    r_gguf = build_qwen3_run_recipe(
        asr_backend="gguf", diarize=True, diarize_backend="ort_cuda", step_sec=2.0
    )
    assert r_vllm is not None and r_vllm.startswith("vllm-")
    assert r_vllm != r_gguf
    assert r_vllm != r_vllm_other_url
