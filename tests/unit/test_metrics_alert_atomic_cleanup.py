"""metrics_alert._save_state_atomically 失败清理孤儿临时文件单元测试。"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("FUNASR_NOTIFICATION_ENABLED", "false")

import pytest

ROOT = Path(__file__).resolve().parents[2]
_MODULE_NAME = "metrics_alert_atomic_cleanup_under_test"


def _load_metrics_alert():
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(
        _MODULE_NAME, ROOT / "scripts" / "metrics_alert.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_save_state_atomically_cleans_temp_file_on_dump_error(tmp_path):
    """json.dump 序列化失败时清理临时文件并原样抛出 TypeError，且不破坏既有状态文件。"""
    metrics_alert = _load_metrics_alert()
    state_path = tmp_path / "alert_state.json"
    state_path.write_text('{"ok": true}', encoding="utf-8")

    with pytest.raises(TypeError):
        metrics_alert._save_state_atomically(str(state_path), {"bad": object()})

    orphans = list(tmp_path.glob(".alert_state.json.*"))
    assert orphans == []
    assert state_path.read_text(encoding="utf-8") == '{"ok": true}'


def test_save_state_atomically_cleans_temp_file_on_replace_error(tmp_path, monkeypatch):
    """os.replace 失败时清理临时文件并原样抛出 PermissionError，且不破坏既有状态文件。"""
    metrics_alert = _load_metrics_alert()
    state_path = tmp_path / "alert_state.json"
    state_path.write_text('{"ok": true}', encoding="utf-8")

    def fail_replace(_src, _dst):
        raise PermissionError("replace denied")

    monkeypatch.setattr(metrics_alert.os, "replace", fail_replace)

    with pytest.raises(PermissionError, match="replace denied"):
        metrics_alert._save_state_atomically(str(state_path), {"active": {"server_down": 1}})

    orphans = list(tmp_path.glob(".alert_state.json.*"))
    assert orphans == []
    assert state_path.read_text(encoding="utf-8") == '{"ok": true}'
