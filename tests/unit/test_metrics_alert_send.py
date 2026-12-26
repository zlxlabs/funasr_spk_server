"""metrics_alert 发送路径: 先发后记、fail-loud、selftest。

公开入口是 scripts/metrics_alert.py 的 main(); 只 mock 探测/发送的最外层调用,
不直接喂 evaluate_alerts 的内部 helper。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

# 无 .env 时 NotificationConfig.enabled 默认 True，import config 会 sys.exit。
# setdefault 不覆盖已有值（CI / 本机若已配 webhook 保持原样）。
os.environ.setdefault("FUNASR_NOTIFICATION_ENABLED", "false")

import httpx
import pytest
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
_MODULE_NAME = "metrics_alert_under_test"


def _load_metrics_alert():
    """按文件路径加载脚本模块 (scripts/ 不是 package)。"""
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


class _UnreachableClient:
    """httpx.Client 替身: /health 与 /metrics 都连不上 → server_down。"""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, url, params=None):
        raise httpx.ConnectError("unreachable")


@pytest.fixture
def metrics_alert():
    return _load_metrics_alert()


@pytest.fixture
def alert_env(monkeypatch, tmp_path, metrics_alert):
    """打开告警开关、把 state 指到临时文件、探测恒不可达。"""
    from src.core.config import config

    state_path = tmp_path / "alert_state.json"
    monkeypatch.setattr(config.observability, "alert_enabled", True)
    monkeypatch.setattr(config.notification, "enabled", True)
    monkeypatch.setattr(config.notification, "webhook_url", "https://example.invalid/webhook")
    monkeypatch.setenv("FUNASR_ALERT_STATE_PATH", str(state_path))
    monkeypatch.setattr(metrics_alert.httpx, "Client", _UnreachableClient)
    return state_path


def _error_records():
    """收集 loguru ERROR 记录, 供断言 ALERT-SEND-FAILED。"""
    records: list[str] = []
    sink_id = logger.add(lambda m: records.append(str(m)), level="ERROR")
    return records, sink_id


def test_send_failure_nonzero_and_state_not_recorded(monkeypatch, metrics_alert, alert_env):
    """mock send 失败 → 退出码非 0, state 不记录该告警, 打 ALERT-SEND-FAILED。"""
    from unittest.mock import AsyncMock

    state_path = alert_env
    monkeypatch.setattr(
        metrics_alert, "send_custom_notification", AsyncMock(return_value=False)
    )
    records, sink_id = _error_records()
    try:
        rc = metrics_alert.main([])
    finally:
        logger.remove(sink_id)

    assert rc != 0
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert "server_down" not in state.get("active", {})
    assert any("ALERT-SEND-FAILED" in r for r in records)


def test_send_success_zero_and_state_recorded(monkeypatch, metrics_alert, alert_env):
    """mock send 成功 → 退出 0 且 state 记录; 发送时 state 还不能已记该告警。"""
    from src.observability.alerting import load_state

    state_path = alert_env.parent / "missing" / "nested" / "state.json"
    monkeypatch.setenv("FUNASR_ALERT_STATE_PATH", str(state_path))
    monkeypatch.setattr(metrics_alert.time, "time", lambda: 1000.0)
    monkeypatch.setattr(metrics_alert, "probe_once", lambda *args, **kwargs: {
        "reachable": False, "health_status": None,
        "metrics": {"flat": {}, "labeled": {"funasr_errors_total": {"engine_error": 42.0}}},
        "health_status_code": None, "metrics_status_code": 200,
    })
    assert not state_path.parent.exists()
    order: list[str] = []

    async def send_ok(title, content, msg_type="text"):
        order.append("send")
        if state_path.exists():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            assert "server_down" not in st.get("active", {})
        return True

    monkeypatch.setattr(metrics_alert, "send_custom_notification", send_ok)
    rc = metrics_alert.main([])
    assert rc == 0
    assert order == ["send"]
    assert state_path.exists()
    assert load_state(str(state_path)) == {
        "active": {"server_down": {"since": 1000.0, "last_notified": 1000.0}},
        "error_total_seen": 42.0,
    }


def test_notification_disabled_with_alert_nonzero(monkeypatch, metrics_alert, alert_env):
    """通知未启用时在采集前失败，打 ALERT-DELIVERY-NOT-CONFIGURED。"""
    from src.core.config import config

    state_path = alert_env
    monkeypatch.setattr(config.notification, "enabled", False)
    records, sink_id = _error_records()
    try:
        rc = metrics_alert.main([])
    finally:
        logger.remove(sink_id)

    assert rc != 0
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert "server_down" not in state.get("active", {})
    assert any("ALERT-DELIVERY-NOT-CONFIGURED" in r for r in records)


def test_selftest_rejects_disabled_alerting(monkeypatch, metrics_alert):
    """显式 self-test 在告警关闭时必须失败并明确诊断。"""
    from src.core.config import config
    from unittest.mock import Mock

    monkeypatch.setattr(config.observability, "alert_enabled", False)
    probe = Mock(side_effect=AssertionError("probe called"))
    sender = Mock(side_effect=AssertionError("send called"))
    monkeypatch.setattr(metrics_alert, "probe_once", probe)
    monkeypatch.setattr(metrics_alert, "send_custom_notification", sender)
    records, sink_id = _error_records()
    try:
        rc = metrics_alert.main(["--self-test"])
    finally:
        logger.remove(sink_id)

    assert rc != 0
    assert any("ALERT-SELFTEST-DISABLED" in r for r in records)
    probe.assert_not_called()
    sender.assert_not_called()


def test_selftest_failure_nonzero(monkeypatch, metrics_alert):
    """--selftest 发送失败 → 非 0, SELFTEST-NOTIFICATION-FAILED。"""
    from unittest.mock import AsyncMock
    from src.core.config import config

    monkeypatch.setattr(config.observability, "alert_enabled", True)
    monkeypatch.setattr(config.notification, "enabled", True)
    monkeypatch.setattr(config.notification, "webhook_url", "https://example.invalid/webhook")
    monkeypatch.setattr(
        metrics_alert,
        "probe_once",
        lambda *args, **kwargs: {
            "health_status": "healthy", "health_status_code": 200,
            "metrics": {"flat": {}, "labeled": {}}, "metrics_status_code": 200,
        },
    )
    monkeypatch.setattr(
        metrics_alert, "send_custom_notification", AsyncMock(return_value=False)
    )
    records, sink_id = _error_records()
    try:
        rc = metrics_alert.main(["--selftest"])
    finally:
        logger.remove(sink_id)

    assert rc != 0
    assert any("SELFTEST-NOTIFICATION-FAILED" in r for r in records)


def test_selftest_metrics_403_is_failure_even_when_notification_succeeds(monkeypatch, metrics_alert):
    """健康 200、指标 403、通知成功时仍必须失败且不泄露 webhook。"""
    from unittest.mock import AsyncMock
    from src.core.config import config

    monkeypatch.setattr(config.observability, "alert_enabled", True)
    monkeypatch.setattr(config.notification, "enabled", True)
    monkeypatch.setattr(config.notification, "webhook_url", "https://secret-token.example/webhook")
    monkeypatch.setattr(
        metrics_alert, "probe_once",
        lambda *args, **kwargs: {
            "health_status": "healthy", "health_status_code": 200,
            "metrics": None, "metrics_status_code": 403,
        },
    )
    monkeypatch.setattr(metrics_alert, "send_custom_notification", AsyncMock(return_value=True))
    records, sink_id = _error_records()
    try:
        rc = metrics_alert.main(["--selftest"])
    finally:
        logger.remove(sink_id)

    assert rc != 0
    output = "".join(records)
    assert "SELFTEST-METRICS-FAILED" in output
    assert "secret-token" not in output


def test_alert_enabled_without_delivery_prerequisites_fails_before_probe(monkeypatch, metrics_alert):
    """启用告警但无投递前置条件时，即使无事件也应在采集前失败。"""
    from unittest.mock import Mock
    from src.core.config import config

    monkeypatch.setattr(config.observability, "alert_enabled", True)
    monkeypatch.setattr(config.notification, "enabled", False)
    monkeypatch.setattr(config.notification, "webhook_url", "")
    probe = Mock(side_effect=AssertionError("probe called"))
    monkeypatch.setattr(metrics_alert, "probe_once", probe)
    records, sink_id = _error_records()
    try:
        rc = metrics_alert.main([])
    finally:
        logger.remove(sink_id)

    assert rc != 0
    assert any("ALERT-DELIVERY-NOT-CONFIGURED" in r for r in records)
    probe.assert_not_called()
