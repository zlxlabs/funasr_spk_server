"""doctor_config_snapshot 与 doctor_config_probe 白名单脱敏单元测试。"""
from __future__ import annotations

import json
import os

import pytest

import src.core.config as config_module
from src.core.config import Config
from src.core.doctor_config_probe import run_config_probe
from src.core.doctor_diagnostics import doctor_config_snapshot


@pytest.fixture(autouse=True)
def _clean_funasr_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("FUNASR_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("FUNASR_NOTIFICATION_ENABLED", "false")
    monkeypatch.setenv("FUNASR_AUTH_ENABLED", "false")


def _write_minimal_config(tmp_path) -> str:
    config_path = tmp_path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    return str(config_path)


def test_doctor_config_snapshot_sanitizes_unknown_provider_and_runtime_override(
    tmp_path, monkeypatch
):
    """未知 provider / runtime_override 收敛为 unknown；合法值与空 runtime_override 保持契约。"""
    secret_provider = "secret-provider-env-value"
    secret_runtime = "secret-runtime-env-value"
    config_path = _write_minimal_config(tmp_path)

    monkeypatch.setenv("FUNASR_QWEN3_ASR_ENCODER_PROVIDER", secret_provider)
    monkeypatch.setenv("FUNASR_RUNTIME", secret_runtime)
    cfg = Config.load_from_file(config_path, strict=True)
    snapshot = doctor_config_snapshot(cfg)
    serialized = json.dumps(snapshot)

    assert snapshot["provider"] == "unknown"
    assert snapshot["runtime_override"] == "unknown"
    assert secret_provider not in serialized
    assert secret_runtime not in serialized

    for raw_provider, expected_provider in [
        ("auto", "auto"),
        ("cpu", "cpu"),
        ("cuda", "cuda"),
        ("tensorrt", "tensorrt"),
        ("trt", "trt"),
        ("coreml_ane_fe", "coreml_ane_fe"),
        ("coreml_ane_full", "coreml_ane_full"),
        ("coreml", "coreml"),
        ("CoreMLExecutionProvider", "coreml"),
        ("dml", "dml"),
        ("coreml_execution", "coreml_execution"),
    ]:
        cfg.qwen3.asr_encoder_provider = raw_provider
        assert doctor_config_snapshot(cfg)["provider"] == expected_provider

    for raw_runtime, expected_runtime in [
        (None, ""),
        ("", ""),
        ("   ", ""),
        ("cpu", "cpu"),
        (" CUDA ", "cuda"),
        ("mac_ane", "mac_ane"),
    ]:
        if raw_runtime is None:
            monkeypatch.delenv("FUNASR_RUNTIME", raising=False)
        else:
            monkeypatch.setenv("FUNASR_RUNTIME", raw_runtime)
        assert doctor_config_snapshot(Config.load_from_file(config_path, strict=True))["runtime_override"] == expected_runtime


def test_config_probe_stdout_does_not_leak_unknown_provider_or_runtime_env(
    tmp_path, monkeypatch, capsys
):
    """run_config_probe 真实 IPC stdout 不泄露未知 provider 或 FUNASR_RUNTIME 原始值。"""
    secret_provider = "probe-leak-provider-secret"
    secret_runtime = "probe-leak-runtime-secret"
    config_path = _write_minimal_config(tmp_path)

    monkeypatch.setenv("FUNASR_QWEN3_ASR_ENCODER_PROVIDER", secret_provider)
    monkeypatch.setenv("FUNASR_RUNTIME", secret_runtime)

    run_config_probe(config_path)
    out = capsys.readouterr().out
    payload = json.loads(out)

    assert payload["provider"] == "unknown"
    assert payload["runtime_override"] == "unknown"
    assert secret_provider not in out
    assert secret_runtime not in out
