import importlib
import importlib.util
import sys
import types

import pytest

_MISSING = object()


@pytest.fixture
def device_manager(monkeypatch):
    """按需加载 DeviceManager；缺失 torch 时仅在用例内注入桩并在 teardown 还原。"""
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        core_pkg = importlib.import_module("src.core")
        had_dm_attr = "device_manager" in core_pkg.__dict__
        prev_dm_attr = core_pkg.__dict__.get("device_manager")
        prev_dm_mod = sys.modules.pop("src.core.device_manager", _MISSING)
        fake_torch = types.SimpleNamespace(
            __version__="test",
            backends=types.SimpleNamespace(
                mps=types.SimpleNamespace(is_available=lambda: False, is_built=lambda: False)
            ),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        try:
            dm_mod = importlib.import_module("src.core.device_manager")
            yield dm_mod.DeviceManager
        finally:
            if prev_dm_mod is _MISSING:
                sys.modules.pop("src.core.device_manager", None)
            else:
                sys.modules["src.core.device_manager"] = prev_dm_mod
            if had_dm_attr:
                setattr(core_pkg, "device_manager", prev_dm_attr)
            else:
                core_pkg.__dict__.pop("device_manager", None)
        return

    from src.core.device_manager import DeviceManager

    yield DeviceManager


def test_explicit_unsupported_device_fails_fast_without_cpu_fallback(monkeypatch, device_manager):
    monkeypatch.setattr(
        device_manager,
        "detect_available_devices",
        lambda: pytest.fail("unsupported device must be rejected before probing devices"),
    )

    with pytest.raises(ValueError, match=r"FUNASR-UNSUPPORTED-DEVICE.*cuda"):
        device_manager.select_device({"funasr": {"device": "cuda"}})


def test_explicit_cpu_remains_supported(monkeypatch, device_manager):
    monkeypatch.setattr(device_manager, "detect_available_devices", lambda: ["cpu"])

    assert device_manager.select_device({"funasr": {"device": "cpu"}}) == "cpu"
