"""Tests that notification analytics report what the delivery log holds."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

from src.notification.service.analytics import NotificationAnalytics, TrendAnalysis

CUTOFF = datetime(2026, 12, 1, tzinfo=UTC)


def _repo() -> SimpleNamespace:
    log = Mock()
    log.get_active_channels.return_value = ["telegram", "email"]
    log.get_response_time_data.side_effect = lambda cutoff_date, channel: [300, 100, 200] if channel == "telegram" else []
    log.get_channel_delivery_rates.return_value = {
        "telegram": {
            "total_attempts": 4, "successful_attempts": 3, "failed_attempts": 1,
            "success_rate": 0.75, "avg_response_time_ms": None,
        }
    }  # fmt: skip
    log.get_time_series_data.return_value = [
        {"timestamp": "2026-12-02T00:00:00", "total_attempts": 4, "success_rate": 0.75, "avg_response_time_ms": None},
        {"timestamp": "2026-12-03T00:00:00", "total_attempts": 2, "success_rate": 1.0, "avg_response_time_ms": 120.0},
    ]
    return SimpleNamespace(delivery_status=log)


def test_response_breakdown_skips_channels_without_data():
    breakdown = NotificationAnalytics()._get_channel_response_breakdown(_repo(), CUTOFF)
    assert breakdown == {"telegram": {"count": 3, "average_ms": 200, "median_ms": 200, "min_ms": 100, "max_ms": 300}}


def test_metric_time_series_uses_logged_values():
    analytics = NotificationAnalytics()
    values = {
        metric: [point.value for point in analytics._get_metric_time_series(_repo(), metric, CUTOFF, None)]
        for metric in ("success_rate", "response_time", "message_count")
    }
    assert values == {"success_rate": [0.75, 1.0], "response_time": [120.0], "message_count": [4.0, 2.0]}


def test_channel_statistics_and_score_without_response_times():
    analytics = NotificationAnalytics()
    stats = analytics._get_channel_statistics(_repo(), "telegram", CUTOFF)
    assert (stats["total_messages"], stats["failed_deliveries"], stats["avg_response_time_ms"]) == (4, 1, None)
    assert analytics._get_channel_statistics(_repo(), "sms", CUTOFF)["total_messages"] == 0

    flat = TrendAnalysis("m", [], "stable", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert 0 <= analytics._calculate_performance_score(stats, flat, flat) <= 1
