"""Tests for the strategy configuration, realized PnL and mixin option endpoints."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.api.services.strategy_service import StrategyManagementService, StrategyOperationError
from src.api.services.unified_analytics_service import UnifiedAnalyticsService
from src.strategy.entry.entry_mixin_factory import ENTRY_MIXIN_REGISTRY
from src.strategy.exit.exit_mixin_factory import EXIT_MIXIN_REGISTRY
from src.web_ui.config.trading_bot_config import get_available_entry_mixins, get_available_exit_mixins


def _service(config: dict) -> tuple[StrategyManagementService, SimpleNamespace]:
    instance = SimpleNamespace(config=config, name=config["name"], status="stopped")
    service = StrategyManagementService(Mock(strategy_instances={config["id"]: instance}))
    service.is_available = True
    return service, instance


CONFIG = {
    "id": "s1",
    "name": "Old",
    "symbol": "BTCUSDT",
    "broker": {"type": "mock", "trading_mode": "paper"},
    "strategy": {"type": "CustomStrategy"},
    "overrides": {"symbol": "BTCUSDT"},
}


def test_get_strategy_config_returns_copy():
    service, instance = _service(CONFIG)
    config = service.get_strategy_config("s1")
    assert config == CONFIG
    assert config is not instance.config
    assert service.get_strategy_config("nope") is None


@pytest.mark.asyncio
async def test_update_strategy_renames_and_keeps_unknown_sections():
    service, instance = _service(CONFIG)
    await service.update_strategy("s1", {key: value for key, value in CONFIG.items() if key != "overrides"} | {"name": "New"})
    assert instance.name == "New"
    assert instance.config["overrides"] == {"symbol": "BTCUSDT"}


@patch("src.api.main.strategy_service")
def test_strategy_config_endpoint(mock_service, authenticated_client_trader):
    mock_service.get_strategy_config.return_value = CONFIG
    assert authenticated_client_trader.get("/api/strategies/s1/config").json() == CONFIG

    mock_service.get_strategy_config.return_value = None
    assert authenticated_client_trader.get("/api/strategies/s1/config").status_code == 404

    mock_service.get_strategy_config.side_effect = StrategyOperationError("Strategy manager not available")
    assert authenticated_client_trader.get("/api/strategies/s1/config").status_code == 503


@patch("src.api.main.strategy_service")
def test_strategy_config_endpoint_refuses_viewer(mock_service, authenticated_client_viewer):
    assert authenticated_client_viewer.get("/api/strategies/s1/config").status_code == 403


@patch("src.api.main.trading_service")
def test_pnl_endpoint_shows_all_bots_to_admin_only(mock_trading, authenticated_client_admin):
    mock_trading.get_daily_realized_pnl.return_value = []
    assert authenticated_client_admin.get("/api/analytics/pnl?days=7").json() == {"days": 7, "daily": []}
    mock_trading.get_daily_realized_pnl.assert_called_once_with(days=7, user_id=None)
    assert authenticated_client_admin.get("/api/analytics/pnl?days=0").status_code == 422


@patch("src.api.main.trading_service")
def test_pnl_endpoint_limits_viewer_to_own_bots(mock_trading, authenticated_client_viewer):
    mock_trading.get_daily_realized_pnl.return_value = []
    assert authenticated_client_viewer.get("/api/analytics/pnl").status_code == 200
    assert mock_trading.get_daily_realized_pnl.call_args.kwargs["user_id"] is not None


def test_offered_mixins_exist():
    assert {m["value"] for m in get_available_entry_mixins()} <= set(ENTRY_MIXIN_REGISTRY)
    assert {m["value"] for m in get_available_exit_mixins()} <= set(EXIT_MIXIN_REGISTRY)


def test_health_score_only_uses_real_data():
    service = UnifiedAnalyticsService()
    assert service._calculate_system_health_score({"error": "down"})["overall_score"] is None
    stats = {"delivery_rates": {"overall_statistics": {"total_messages": 4, "success_rate": 0.75}}}
    score = service._calculate_system_health_score(stats)
    assert (score["overall_score"], score["health_status"]) == (0.75, "good")
