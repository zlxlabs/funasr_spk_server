"""
A2 上 — Qwen3Config num_threads/provider "auto" sentinel via Pydantic model_validator

设计 (decision D1):
- num_threads="auto" → 在 Pydantic model_validator 时一次性解析 = detect_runtime().recommend_num_threads()
- provider="auto" → 解析成 "cpu" (sherpa embedding extractor 在所有 runtime 都用 cpu;
  cuda runtime 上 sherpa diarize 已被 ort_cuda 替代, embedding 只在 cluster_merge 用一次)
- 字段类型仍是 int (Pydantic Union 解析时 "8" 字符串数字也会转 int, 只有 "auto" 走 fallback str)
- 下游 5 个消费点 (transcriber:58/237/399/575, inproc_pool:117) 零改动, 永远拿到 int

覆盖:
1. num_threads="auto" + mock Mac runtime → 4
2. num_threads="auto" + mock CudaRuntime(4vCPU) → 2
3. num_threads="auto" + mock CudaRuntime(8vCPU) → 4
4. num_threads=2 (显式 int) → 2 (不被覆盖)
5. provider="auto" + 任意 runtime → "cpu"
6. provider="cuda" (显式) → "cuda" (不被覆盖)
7. [回归] build_embedding_extractor_fn 用 cfg.num_threads, 不硬编码 4
8. [回归] Qwen3DiarizeTranscriber.__init__ 默认 num_threads=4 (跟 Qwen3Config 一致)
"""
import os
import pytest

from src.core.config import Qwen3Config
import src.core.runtime as runtime_module


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """避免 FUNASR_RUNTIME / dev .env 污染 runtime 探测"""
    for key in list(os.environ.keys()):
        if key.startswith("FUNASR_"):
            monkeypatch.delenv(key, raising=False)


def _mock_runtime(monkeypatch, runtime_obj):
    """patch detect_runtime() 返回指定 runtime 实例"""
    monkeypatch.setattr(runtime_module, "detect_runtime", lambda *_: runtime_obj)


class TestNumThreadsAuto:
    def test_auto_on_mac_runtime_resolves_to_4(self, monkeypatch):
        _mock_runtime(monkeypatch, runtime_module.MacRuntime())
        cfg = Qwen3Config(num_threads="auto")
        assert cfg.num_threads == 4
        assert isinstance(cfg.num_threads, int)

    def test_auto_on_cuda_4vcpu_resolves_to_2(self, monkeypatch):
        _mock_runtime(monkeypatch, runtime_module.CudaRuntime())
        monkeypatch.setattr(runtime_module, "_cpu_count", lambda: 4)
        cfg = Qwen3Config(num_threads="auto")
        assert cfg.num_threads == 2

    def test_auto_on_cuda_8vcpu_resolves_to_4(self, monkeypatch):
        _mock_runtime(monkeypatch, runtime_module.CudaRuntime())
        monkeypatch.setattr(runtime_module, "_cpu_count", lambda: 8)
        cfg = Qwen3Config(num_threads="auto")
        assert cfg.num_threads == 4

    def test_explicit_int_not_overridden(self, monkeypatch):
        """num_threads=2 (显式 int) 不被 "auto" 解析覆盖"""
        _mock_runtime(monkeypatch, runtime_module.CudaRuntime())
        monkeypatch.setattr(runtime_module, "_cpu_count", lambda: 32)
        cfg = Qwen3Config(num_threads=2)
        assert cfg.num_threads == 2

    def test_default_is_auto_resolving_to_runtime(self, monkeypatch):
        """Qwen3Config() 不传 num_threads → 默认 "auto" → 按当前 runtime 解析"""
        _mock_runtime(monkeypatch, runtime_module.MacRuntime())
        cfg = Qwen3Config()
        assert cfg.num_threads == 4  # MacRuntime 固定 4

    def test_standalone_qwen3_config_passes_none_and_follows_funasr_runtime(self, monkeypatch):
        """Standalone Qwen3Config() omits context so detect_runtime receives None and honors FUNASR_RUNTIME."""
        import subprocess
        import sys

        seen = []

        def _spy_detect_runtime(forced=None, **kwargs):
            seen.append(forced)
            return runtime_module.MacRuntime()

        monkeypatch.setattr(runtime_module, "detect_runtime", _spy_detect_runtime)
        assert Qwen3Config(num_threads="auto").num_threads == 4
        assert seen == [None]

        env = {k: v for k, v in os.environ.items() if not k.startswith("FUNASR_")}
        env["FUNASR_RUNTIME"] = "mac_ane"
        env["FUNASR_NOTIFICATION_ENABLED"] = "false"
        env["FUNASR_AUTH_ENABLED"] = "false"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import src.core.runtime as rt; "
                    "rt._cpu_count = lambda: 2; "
                    "from src.core.config import Qwen3Config; "
                    "print(Qwen3Config().num_threads)"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == "4"


class TestProviderAuto:
    def test_provider_auto_resolves_to_cpu_on_mac(self, monkeypatch):
        _mock_runtime(monkeypatch, runtime_module.MacRuntime())
        cfg = Qwen3Config(provider="auto")
        assert cfg.provider == "cpu"

    def test_provider_auto_resolves_to_cpu_on_cuda(self, monkeypatch):
        """cuda runtime 上 sherpa embedding 仍用 cpu (sherpa diarize 已被 ort_cuda 替代)"""
        _mock_runtime(monkeypatch, runtime_module.CudaRuntime())
        cfg = Qwen3Config(provider="auto")
        assert cfg.provider == "cpu"

    def test_explicit_provider_not_overridden(self, monkeypatch):
        _mock_runtime(monkeypatch, runtime_module.CudaRuntime())
        cfg = Qwen3Config(provider="cuda")
        assert cfg.provider == "cuda"


class TestDownstreamRegression:
    """Protect the shared embedding session and the transcriber thread default."""

    @pytest.mark.parametrize("backend,num_threads", [("ort_cpu", 1), ("ort_cpu", 7), ("ort_cuda", 7)])
    def test_cluster_merge_reuses_diarization_titanet_session(self, monkeypatch, backend, num_threads):
        from unittest.mock import Mock

        import numpy as np
        import onnxruntime as ort

        from src.core.qwen3 import diarize_ort
        from src.core.qwen3_transcriber import build_embedding_extractor_fn

        _mock_runtime(monkeypatch, runtime_module.CpuRuntime(diarize_backend=backend))
        cfg = Qwen3Config(embedding_model="embedding.onnx", num_threads=num_threads)
        monkeypatch.setattr(diarize_ort, "_TITANET_SESSION_CACHE", {})
        monkeypatch.setattr(diarize_ort, "_PYANNOTE_SESSION_CACHE", {})
        construct = Mock(side_effect=lambda *a, **k: object())
        monkeypatch.setattr(ort, "InferenceSession", construct)
        monkeypatch.setattr(diarize_ort, "run_segmentation_chunks", lambda *a, **k: ([], []))

        extractor = build_embedding_extractor_fn(cfg)
        kwargs = {"num_threads": cfg.num_threads} if backend == "ort_cpu" else {}
        runner = getattr(diarize_ort, f"run_diarization_{backend}")
        audio = np.zeros(16000, dtype=np.float32)
        assert runner("audio.wav", "seg.onnx", cfg.embedding_model, audio=audio, **kwargs) == []
        assert extractor._qwen3_ort_extractor
        assert [c.args[0] for c in construct.call_args_list] == [cfg.embedding_model, "seg.onnx"]
        if backend == "ort_cpu":
            embedding_opts = construct.call_args_list[0].kwargs["sess_options"]
            assert embedding_opts.intra_op_num_threads == 1
            assert construct.call_args_list[1].kwargs["sess_options"].intra_op_num_threads == num_threads

    def test_qwen3_diarize_transcriber_default_num_threads_matches_config(self):
        """Qwen3DiarizeTranscriber.__init__ 默认 num_threads 跟 Qwen3Config 默认值一致 (4)

        (Qwen3Config 默认是 "auto" sentinel, 解析后是 4 on Mac;
         transcriber __init__ 默认作为非 factory 路径的兜底, 应跟 mac default 4 一致, 不是历史的 8.)
        """
        import inspect
        from src.core.qwen3_transcriber import Qwen3DiarizeTranscriber

        sig = inspect.signature(Qwen3DiarizeTranscriber.__init__)
        assert sig.parameters["num_threads"].default == 4
