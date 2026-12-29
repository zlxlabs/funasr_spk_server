"""Batch 3A 启动配置与 doctor 诊断契约。"""
from __future__ import annotations

import json

import pytest

import src.core.config as config_module
import src.core.runtime as runtime_module
from src.core.config import Config, Qwen3Config
from src.core.doctor_diagnostics import build_doctor_report


def _config(tmp_path, data=None):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data or {}), encoding="utf-8")
    return str(path)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(__import__("os").environ):
        if key.startswith("FUNASR_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("FUNASR_NOTIFICATION_ENABLED", "false")
    monkeypatch.setenv("FUNASR_AUTH_ENABLED", "false")


def test_cuda_prod_cpu_ort_fails_fast(monkeypatch, tmp_path):
    monkeypatch.setenv("FUNASR_PROFILE", "cuda_prod")
    monkeypatch.setattr(runtime_module, "_available_ort_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="RUNTIME-CUDA-REQUIRED"):
        Config.load_from_file(_config(tmp_path))


def test_cuda_dev_cpu_ort_also_fails_fast(monkeypatch, tmp_path):
    monkeypatch.setenv("FUNASR_PROFILE", "cuda_dev")
    monkeypatch.setattr(runtime_module, "_available_ort_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(ValueError, match="RUNTIME-CUDA-REQUIRED"):
        Config.load_from_file(_config(tmp_path))


def test_tensorrt_requirement_checks_tensorrt_ep(monkeypatch):
    monkeypatch.setattr(runtime_module, "_available_ort_providers", lambda: ["CUDAExecutionProvider"])
    with pytest.raises(RuntimeError, match="RUNTIME-TENSORRT-REQUIRED"):
        runtime_module.CudaRuntime().validate("tensorrt")
    monkeypatch.setattr(
        runtime_module,
        "_available_ort_providers",
        lambda: ["CUDAExecutionProvider", "TensorrtExecutionProvider"],
    )
    runtime_module.CudaRuntime().validate("tensorrt")


def test_cpu_profile_and_non_gguf_do_not_require_cuda(monkeypatch, tmp_path):
    monkeypatch.setenv("FUNASR_PROFILE", "mac_dev")
    monkeypatch.setattr(runtime_module, "_available_ort_providers", lambda: ["CPUExecutionProvider"])
    assert Config.load_from_file(_config(tmp_path)).server.port == 8867

    monkeypatch.setenv("FUNASR_QWEN3_ASR_BACKEND", "vllm")
    monkeypatch.setenv("FUNASR_DEFAULT_ENGINE", "qwen3")
    cfg = Config.load_from_file(_config(tmp_path))
    assert cfg.qwen3.asr_backend == "vllm"


@pytest.mark.parametrize("value", [None, "", "   ", "\t\n", " AUTO "])
def test_automatic_diarize_backend_normalizes_in_schema(value):
    assert runtime_module.normalize_diarize_backend(value) is None
    assert Qwen3Config(diarize_backend=value).diarize_backend is None


@pytest.mark.parametrize("value", ["", "   ", "\t\n", " AUTO "])
def test_diarize_backend_auto_and_errors_from_env(monkeypatch, tmp_path, value):
    monkeypatch.setenv("FUNASR_DEFAULT_ENGINE", "qwen3")
    monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", value)
    assert runtime_module.CudaRuntime().recommend_diarize_backend() == "ort_cuda"
    assert runtime_module.CpuRuntime().recommend_diarize_backend() == "ort_cpu"
    path = _config(tmp_path, {"runtime": "cpu", "qwen3": {"diarize_backend": "ort_cuda"}})
    cfg = Config.load_from_file(path)
    assert cfg.qwen3.diarize_backend is None
    assert cfg.resolve_runtime().recommend_diarize_backend() == "ort_cpu"

    for bad, marker in [
        ("mystery", "QWEN3-UNKNOWN-DIARIZE-BACKEND"),
        (" SHERPA ", "QWEN3-RETIRED-DIARIZE-BACKEND"),
    ]:
        monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", bad)
        with pytest.raises(ValueError, match=marker):
            runtime_module.normalize_diarize_backend(bad)
        with pytest.raises(ValueError, match=marker):
            Qwen3Config(diarize_backend=bad)
        with pytest.raises(ValueError, match=marker):
            Config.load_from_file(path)


def test_threads_auto_resolves_to_runtime_recommendation(monkeypatch, tmp_path):
    monkeypatch.setenv("FUNASR_QWEN3_NUM_THREADS", "auto")
    monkeypatch.setattr(runtime_module, "detect_runtime", lambda *_: runtime_module.CpuRuntime())
    cfg = Config.load_from_file(_config(tmp_path))
    assert cfg.qwen3.num_threads == runtime_module.CpuRuntime().recommend_num_threads()


def test_diarize_backend_env_is_single_source_for_runtime_and_cache(monkeypatch, tmp_path):
    from src.core.database import _qwen3_effective_run_recipe, build_qwen3_run_recipe
    from src.models.schemas import TranscribeOptions

    path = _config(tmp_path, {"runtime": "mac_ane", "qwen3": {"diarize_backend": "ort_cpu"}})
    monkeypatch.setenv("FUNASR_RUNTIME", " CPU ")
    monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", " AUTO ")
    cfg = Config.load_from_file(path)
    monkeypatch.setattr(config_module, "config", cfg)
    assert cfg.runtime == "cpu"
    assert cfg.qwen3.diarize_backend is None
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cpu"
    cpu_recipe = build_qwen3_run_recipe(diarize_backend="ort_cpu")
    assert cpu_recipe is not None
    assert _qwen3_effective_run_recipe(TranscribeOptions()) == cpu_recipe

    monkeypatch.delenv("FUNASR_RUNTIME")
    monkeypatch.delenv("FUNASR_QWEN3_DIARIZE_BACKEND")
    assert runtime_module.detect_runtime().name == "cpu"
    assert _qwen3_effective_run_recipe(TranscribeOptions()) == cpu_recipe

    cfg = Config.load_from_file(path)
    monkeypatch.setattr(config_module, "config", cfg)
    assert runtime_module.detect_runtime().name == "mac_ane"
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cpu"
    assert _qwen3_effective_run_recipe(TranscribeOptions()) == build_qwen3_run_recipe(
        asr_backend="gguf", diarize=True, diarize_backend="ort_cpu", step_sec=1.0,
    )


@pytest.mark.asyncio
async def test_configured_diarize_backend_switch_rejects_old_sqlite_cache_row(monkeypatch, tmp_path):
    from src.core.database import DatabaseManager, cache_params
    from src.models.schemas import TranscribeOptions, TranscriptionResult, TranscriptionSegment

    monkeypatch.setattr(
        runtime_module, "_available_ort_providers",
        lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
    )
    monkeypatch.setitem(config_module.PROFILES, "test_runtime", {"runtime": "cuda"})
    path = _config(tmp_path, {"runtime": "cpu", "transcription": {"default_engine": "qwen3"}})
    db = DatabaseManager(db_path=str(tmp_path / "cache.db"))
    await db.init_db()
    options = TranscribeOptions()
    result = TranscriptionResult(
        task_id="t", file_name="audio.wav", file_hash="same-file", duration=1.0,
        processing_time=0.1, speakers=["Speaker1"],
        segments=[TranscriptionSegment(start_time=0, end_time=1, text="test", speaker="Speaker1")],
    )

    monkeypatch.setattr(config_module, "config", Config.load_from_file(path))
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cpu"
    cpu_tag = cache_params("qwen3", options)
    assert cpu_tag.startswith("qwen3+run:")
    await db.save_result(result, engine=cpu_tag)
    assert await db.get_cached_result(result.file_hash, engine=cpu_tag, options=options) is not None

    monkeypatch.setenv("FUNASR_PROFILE", "test_runtime")
    monkeypatch.setattr(config_module, "config", Config.load_from_file(path))
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cuda"
    cuda_tag = cache_params("qwen3", options)
    assert cuda_tag != cpu_tag
    assert await db.get_cached_result(result.file_hash, engine=cuda_tag, options=options) is None
    nospk = options.model_copy(update={"diarize": False})
    assert cache_params("qwen3", nospk) == "qwen3+nospk"

    monkeypatch.setenv("FUNASR_QWEN3_DIARIZE_BACKEND", "ort_cpu")
    monkeypatch.setattr(config_module, "config", Config.load_from_file(path))
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cpu"
    assert cache_params("qwen3", options) == cpu_tag


@pytest.mark.asyncio
async def test_auto_detected_ort_does_not_hit_legacy_bare_sherpa_cache(monkeypatch, tmp_path):
    from src.core.database import DatabaseManager, cache_params
    from src.models.schemas import TranscribeOptions, TranscriptionResult, TranscriptionSegment

    monkeypatch.setattr(runtime_module.sys, "platform", "linux")
    monkeypatch.setattr(runtime_module, "_has_cuda_runtime_available", lambda: True)
    monkeypatch.setattr(
        runtime_module, "_available_ort_providers",
        lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
    )
    path = _config(tmp_path, {"transcription": {"default_engine": "qwen3"}})
    db = DatabaseManager(db_path=str(tmp_path / "auto_cuda_cache.db"))
    await db.init_db()
    options = TranscribeOptions()
    result = TranscriptionResult(
        task_id="t", file_name="audio.wav", file_hash="auto-cuda-file", duration=1.0,
        processing_time=0.1, speakers=["Speaker1"],
        segments=[TranscriptionSegment(start_time=0, end_time=1, text="legacy", speaker="Speaker1")],
    )
    await db.save_result(result, engine="qwen3")
    assert await db.get_cached_result(result.file_hash, engine="qwen3", options=options) is not None

    cfg = Config.load_from_file(path)
    monkeypatch.setattr(config_module, "config", cfg)
    assert cfg.runtime == ""
    assert cfg.qwen3.diarize_backend is None
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cuda"
    cuda_tag = cache_params("qwen3", options)
    assert cuda_tag.startswith("qwen3+run:")
    assert await db.get_cached_result(result.file_hash, engine=cuda_tag, options=options) is None

    monkeypatch.setattr(runtime_module, "_has_cuda_runtime_available", lambda: False)
    assert runtime_module.detect_runtime().recommend_diarize_backend() == "ort_cpu"
    cpu_tag = cache_params("qwen3", options)
    assert cpu_tag.startswith("qwen3+run:") and cpu_tag != cuda_tag
    assert await db.get_cached_result(result.file_hash, engine=cpu_tag, options=options) is None


def test_doctor_backend_matrix_skips_gguf_asr_artifact_for_mlx():
    artifact = {"exists": True, "type": "file", "size": 1}
    report = build_doctor_report(
        engine="qwen3",
        runtime="cpu",
        asr_backend="mlx",
        configured_provider="CoreMLExecutionProvider",
        available_providers=["CPUExecutionProvider"],
        qwen_artifacts={
            "asr_model_dir": {"exists": False, "type": "missing", "size": 0},
            "segmentation_model": artifact,
            "embedding_model": artifact,
        },
        funasr_dynamic_cache="deferred",
        word_align_artifact=artifact,
    )
    assert report["provider"]["effective"] == "not_applicable"
    assert "qwen_artifact_unavailable:asr_model_dir" not in report["errors"]


def test_doctor_probe_accepts_coreml_execution_provider_alias(monkeypatch, tmp_path, capsys):
    from src.core.doctor_config_probe import run_config_probe

    monkeypatch.setenv("FUNASR_QWEN3_ASR_ENCODER_PROVIDER", "CoreMLExecutionProvider")
    assert run_config_probe(_config(tmp_path)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider"] == "coreml"


def test_doctor_provider_matching_is_case_insensitive():
    artifact = {"exists": True, "type": "file", "size": 1}
    report = build_doctor_report(
        engine="qwen3",
        runtime="mac_ane",
        configured_provider="CoreMLExecutionProvider",
        available_providers=["coremlexecutionprovider"],
        qwen_artifacts={
            "asr_model_dir": {"exists": True, "type": "directory", "size": 1},
            "segmentation_model": artifact,
            "embedding_model": artifact,
        },
        funasr_dynamic_cache="deferred",
        word_align_artifact=artifact,
        platform_name="darwin",
    )
    assert report["errors"] == []
