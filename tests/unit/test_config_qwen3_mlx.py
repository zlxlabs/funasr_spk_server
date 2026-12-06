"""Card A2 — Qwen3 MLX 后端配置 mixin 与启动校验测试.

覆盖:
1. Qwen3Config 5 个 MLX 字段默认值 (asr_backend=gguf 向后兼容)
2. env 覆盖 (FUNASR_QWEN3_ASR_BACKEND / MLX_MODEL_ID / MLX_QUANT_BITS / BATCH_SIZE / CHUNK_SEC)
3. Literal / Field 约束: quant_bits ∈ {0,4,8}, batch >= 1, chunk > 0, 非法值 ValidationError
4. validate_qwen3_mlx_runtime: default_engine=qwen3 + asr_backend=mlx 在非 mac_ane /
   缺依赖时向 errors 追加 QWEN3-MLX-UNSUPPORTED-RUNTIME / QWEN3-MLX-DEPENDENCY-MISSING
5. asr_backend=gguf 完全 no-op (零新增错误)
6. Config.load_from_file 全链路: env → config.qwen3.asr_backend=mlx
"""
from __future__ import annotations

import os
import types
from unittest.mock import patch

import pytest
from pydantic import ValidationError

import src.core.config as config_module
from src.core.config import Config, Qwen3Config
from src.core.qwen3.mlx_config import (
    MLX_DEPENDENCY_MISSING,
    MLX_UNSUPPORTED_RUNTIME,
    Qwen3MlxConfigMixin,
    apply_qwen3_mlx_env_overrides,
    validate_qwen3_mlx_runtime,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """隔离 dev .env / 真实 MLX 安装状态对断言的污染 (同 test_config_qwen3_vendor_fields)."""
    for key in list(os.environ.keys()):
        if key.startswith("FUNASR_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("FUNASR_NOTIFICATION_ENABLED", "false")
    monkeypatch.setenv("FUNASR_AUTH_ENABLED", "false")


def _fake_runtime(name: str):
    return types.SimpleNamespace(name=name)


class TestQwen3MlxFieldsDefaults:
    def test_five_fields_default_values(self):
        cfg = Qwen3Config()
        assert cfg.asr_backend == "gguf"
        assert cfg.mlx_model_id == "Qwen/Qwen3-ASR-1.7B"
        assert cfg.mlx_quant_bits == 4
        assert cfg.mlx_batch_size == 16
        assert cfg.mlx_chunk_sec == 30.0

    def test_mixin_is_base_of_qwen3_config(self):
        assert issubclass(Qwen3Config, Qwen3MlxConfigMixin)

    def test_existing_gguf_fields_untouched(self):
        """mixin 继承后既有字段行为不变 (向后兼容哨兵; auto sentinel 在构造时已 resolve)."""
        cfg = Qwen3Config()
        assert isinstance(cfg.num_threads, int)
        assert cfg.provider == "cpu"
        assert cfg.word_align_enabled is False


class TestQwen3MlxFieldConstraints:
    def test_invalid_asr_backend_rejected(self):
        with pytest.raises(ValidationError):
            Qwen3Config(asr_backend="trt")

    def test_invalid_quant_bits_rejected(self):
        for bad in (1, 2, 16):
            with pytest.raises(ValidationError):
                Qwen3Config(mlx_quant_bits=bad)

    def test_batch_size_must_be_positive(self):
        with pytest.raises(ValidationError):
            Qwen3Config(mlx_batch_size=0)
        with pytest.raises(ValidationError):
            Qwen3Config(mlx_batch_size=-3)

    def test_chunk_sec_must_be_positive(self):
        with pytest.raises(ValidationError):
            Qwen3Config(mlx_chunk_sec=0.0)
        with pytest.raises(ValidationError):
            Qwen3Config(mlx_chunk_sec=-1.0)

    def test_valid_nondefaults_accepted(self):
        cfg = Qwen3Config(
            asr_backend="mlx", mlx_model_id="org/other", mlx_quant_bits=8,
            mlx_batch_size=1, mlx_chunk_sec=12.5,
        )
        assert (cfg.asr_backend, cfg.mlx_model_id, cfg.mlx_quant_bits) == ("mlx", "org/other", 8)
        assert (cfg.mlx_batch_size, cfg.mlx_chunk_sec) == (1, 12.5)


class TestQwen3MlxEnvOverrides:
    def test_env_overrides_all_five_fields(self, monkeypatch):
        monkeypatch.setenv("FUNASR_QWEN3_ASR_BACKEND", "mlx")
        monkeypatch.setenv("FUNASR_QWEN3_MLX_MODEL_ID", "org/model-x")
        monkeypatch.setenv("FUNASR_QWEN3_MLX_QUANT_BITS", "8")
        monkeypatch.setenv("FUNASR_QWEN3_MLX_BATCH_SIZE", "4")
        monkeypatch.setenv("FUNASR_QWEN3_MLX_CHUNK_SEC", "20.5")

        data: dict = {"qwen3": {}}
        apply_qwen3_mlx_env_overrides(data["qwen3"], Config._override_if_set)
        cfg = Qwen3Config(**data["qwen3"])
        assert cfg.asr_backend == "mlx"
        assert cfg.mlx_model_id == "org/model-x"
        assert cfg.mlx_quant_bits == 8
        assert cfg.mlx_batch_size == 4
        assert cfg.mlx_chunk_sec == 20.5

    def test_no_env_keeps_defaults(self, monkeypatch):
        data: dict = {"qwen3": {}}
        apply_qwen3_mlx_env_overrides(data["qwen3"], Config._override_if_set)
        assert data["qwen3"] == {}, "无 env 时不得注入任何键 (上层留空字段语义)"

    def test_bad_env_int_raises_valueerror(self, monkeypatch):
        monkeypatch.setenv("FUNASR_QWEN3_MLX_BATCH_SIZE", "abc")
        data: dict = {"qwen3": {}}
        with pytest.raises(ValueError):
            apply_qwen3_mlx_env_overrides(data["qwen3"], Config._override_if_set)

    def test_load_from_file_full_chain_env_wins(self, monkeypatch, tmp_path):
        """全链路: env 覆盖穿透 Config.load_from_file (config.json 无 MLX 字段)."""
        import json

        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({"_comment": "x"}))
        monkeypatch.setenv("FUNASR_QWEN3_ASR_BACKEND", "mlx")
        monkeypatch.setenv("FUNASR_DEFAULT_ENGINE", "funasr")  # 避免 qwen3 fail-fast 退出

        with patch.object(Config, "_load_json_config", return_value={}):
            cfg = Config.load_from_file()
        assert cfg.qwen3.asr_backend == "mlx"


class TestValidateQwen3MlxRuntime:
    def _config(self, engine="qwen3", asr_backend="mlx"):
        return Config(
            transcription={"default_engine": engine},
            qwen3={"asr_backend": asr_backend},
        )

    def test_mlx_on_cuda_appends_unsupported_runtime(self):
        errors: list[str] = []
        validate_qwen3_mlx_runtime(self._config(), _fake_runtime("cuda"), errors)
        assert any(MLX_UNSUPPORTED_RUNTIME in e for e in errors)

    def test_mlx_on_cpu_appends_unsupported_runtime(self):
        errors: list[str] = []
        validate_qwen3_mlx_runtime(self._config(), _fake_runtime("cpu"), errors)
        assert any(MLX_UNSUPPORTED_RUNTIME in e for e in errors)

    def test_mlx_on_mac_ane_no_runtime_error(self):
        errors: list[str] = []
        validate_qwen3_mlx_runtime(self._config(), _fake_runtime("mac_ane"), errors)
        assert not any(MLX_UNSUPPORTED_RUNTIME in e for e in errors)

    def test_missing_dependency_appends_marker(self, monkeypatch):
        real_find = __import__("importlib.util", fromlist=["find_spec"]).find_spec

        def fake_find(name, *a, **kw):
            if name in ("mlx", "mlx_qwen3_asr"):
                return None
            return real_find(name, *a, **kw)

        import src.core.qwen3.mlx_config as mlx_cfg_mod

        monkeypatch.setattr(mlx_cfg_mod.importlib.util, "find_spec", fake_find)
        errors: list[str] = []
        validate_qwen3_mlx_runtime(self._config(), _fake_runtime("mac_ane"), errors)
        assert any(MLX_DEPENDENCY_MISSING in e for e in errors)
        assert not any(MLX_UNSUPPORTED_RUNTIME in e for e in errors)

    def test_nonfinite_marker_constant_literals(self):
        """卡面锁定字面量必须原样存在 (失败可见性 grep 锚点)."""
        assert MLX_UNSUPPORTED_RUNTIME == "QWEN3-MLX-UNSUPPORTED-RUNTIME"
        assert MLX_DEPENDENCY_MISSING == "QWEN3-MLX-DEPENDENCY-MISSING"

    def test_gguf_backend_is_noop_even_on_cuda_without_deps(self, monkeypatch):
        """asr_backend=gguf: 非 mac_ane + 缺依赖也绝不追加任何错误 (零影响哨兵)."""
        real_find = __import__("importlib.util", fromlist=["find_spec"]).find_spec

        def fake_find(name, *a, **kw):
            if name in ("mlx", "mlx_qwen3_asr"):
                return None
            return real_find(name, *a, **kw)

        import src.core.qwen3.mlx_config as mlx_cfg_mod

        monkeypatch.setattr(mlx_cfg_mod.importlib.util, "find_spec", fake_find)
        errors: list[str] = []
        validate_qwen3_mlx_runtime(self._config(asr_backend="gguf"), _fake_runtime("cuda"), errors)
        assert errors == []

    def test_non_qwen3_engine_is_noop(self):
        errors: list[str] = []
        validate_qwen3_mlx_runtime(
            self._config(engine="funasr"), _fake_runtime("cuda"), errors
        )
        assert errors == []

    def test_validate_config_fails_fast_on_mlx_cpu(self, monkeypatch):
        """config.py 接线后: default_engine=qwen3 + mlx + cpu runtime → _validate_config exit(1).

        显式 monkeypatch detect_runtime → CpuRuntime, 保证 Linux/Mac 双平台行为一致
        (Mac 上即使装了 mlx, cpu runtime 仍必须 fail-fast).
        """
        import src.core.runtime as runtime_mod

        monkeypatch.setattr(runtime_mod, "detect_runtime", lambda: runtime_mod.CpuRuntime())
        captured: dict = {}

        def fake_exit(code):
            captured["code"] = code
            raise SystemExit(code)

        monkeypatch.setattr(config_module.sys, "exit", fake_exit)
        cfg = Config(
            transcription={"default_engine": "qwen3"},
            qwen3={"asr_backend": "mlx"},
        )
        with pytest.raises(SystemExit):
            Config._validate_config(cfg)
        assert captured["code"] == 1, "mlx + 非 mac_ane 必须 fail-fast exit(1)"

    def test_validate_config_gguf_qwen3_on_cpu_no_exit(self, monkeypatch):
        """gguf 反向哨兵: qwen3 + gguf + cpu runtime 不因 MLX 校验挂掉 (历史行为)."""
        import src.core.runtime as runtime_mod

        monkeypatch.setattr(runtime_mod, "detect_runtime", lambda: runtime_mod.CpuRuntime())
        cfg = Config(
            transcription={"default_engine": "qwen3"},
            qwen3={"asr_backend": "gguf"},
        )
        Config._validate_config(cfg)  # 不抛即通过
