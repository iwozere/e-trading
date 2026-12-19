"""Unit tests for `SystemMonitoringService.get_network_metrics`."""

from types import SimpleNamespace

import pytest

from src.api.services import monitoring_service
from src.api.services.monitoring_service import SystemMonitoringService

_KEYS = {"bytes_sent", "bytes_recv", "packets_sent", "packets_recv", "errors_in", "errors_out", "drops_in", "drops_out"}


def test_network_metrics_maps_psutil_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    counters = SimpleNamespace(bytes_sent=1, bytes_recv=2, packets_sent=3, packets_recv=4, errin=5, errout=6, dropin=7, dropout=8)
    monkeypatch.setattr(monitoring_service.psutil, "net_io_counters", lambda: counters)

    metrics = SystemMonitoringService().get_network_metrics()

    assert metrics == {
        "bytes_sent": 1,
        "bytes_recv": 2,
        "packets_sent": 3,
        "packets_recv": 4,
        "errors_in": 5,
        "errors_out": 6,
        "drops_in": 7,
        "drops_out": 8,
    }


def test_network_metrics_zero_when_no_interfaces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(monitoring_service.psutil, "net_io_counters", lambda: None)

    metrics = SystemMonitoringService().get_network_metrics()

    assert set(metrics) == _KEYS
    assert all(value == 0 for value in metrics.values())
