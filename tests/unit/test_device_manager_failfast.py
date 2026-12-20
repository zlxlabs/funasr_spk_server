import sys
import types

import pytest

try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    sys.modules["torch"] = types.SimpleNamespace(
        __version__="test",
        backends=types.SimpleNamespace(
            mps=types.SimpleNamespace(is_available=lambda: False, is_built=lambda: False)
        ),
    )

from src.core.device_manager import DeviceManager


def test_explicit_unsupported_device_fails_fast_without_cpu_fallback(monkeypatch):
    monkeypatch.setattr(
        DeviceManager,
        "detect_available_devices",
        lambda: pytest.fail("unsupported device must be rejected before probing devices"),
    )

    with pytest.raises(ValueError, match=r"FUNASR-UNSUPPORTED-DEVICE.*cuda"):
        DeviceManager.select_device({"funasr": {"device": "cuda"}})


def test_explicit_cpu_remains_supported(monkeypatch):
    monkeypatch.setattr(DeviceManager, "detect_available_devices", lambda: ["cpu"])

    assert DeviceManager.select_device({"funasr": {"device": "cpu"}}) == "cpu"
