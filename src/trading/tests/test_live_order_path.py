"""
Tests for the live order path of BaseTradingBot and the broker live-order guard.

Covers:
  - exits are never blocked for being profitable (pre_exit_checks)
  - live orders go through the async broker API on the broker's event loop
  - fills (size/price) come from the broker, rejected orders leave no position
  - one order in flight per bot
  - kill switch, per-order and daily notional caps
  - position reconciliation after a restart
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple
from unittest.mock import MagicMock

import pytest

from src.trading.base_trading_bot import BaseTradingBot
from src.trading.broker.mock_broker import MockBroker
from src.trading.broker.models import Order, OrderSide, OrderStatus, OrderType
from src.trading.dto.created_trade import CreatedTrade
from src.trading.risk.controller import RiskController


class _Repo:
    """In-memory trade repository with the interface BaseTradingBot uses."""

    def __init__(self) -> None:
        self.created: List[Dict[str, Any]] = []
        self.updated: List[Dict[str, Any]] = []

    def create_trade(self, trade_data: Dict[str, Any]) -> CreatedTrade:
        row = dict(trade_data, id=str(len(self.created) + 1))
        self.created.append(row)
        return CreatedTrade.synthetic(row["id"], row)

    def update_trade(self, trade_id: str, update_data: Dict[str, Any]) -> None:
        self.updated.append(dict(update_data, id=trade_id))

    def update_bot_instance(self, bot_id: str, data: Dict[str, Any]) -> None:
        pass

    def get_bot_instance(self, bot_id: str) -> Dict[str, Any] | None:
        return None

    def create_bot_instance(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {"id": 1}

    def get_open_trades(self, bot_id: str, status: str = "open") -> List[Dict[str, Any]]:
        return []

    def get_open_positions_for_bot(self, bot_id: str) -> List[Dict[str, Any]]:
        return []


class _FillAtBroker(MockBroker):
    """Mock broker that fills at a fixed price, optionally partly, or rejects."""

    def __init__(self, fill_price: float, fill_ratio: float = 1.0, reject: bool = False) -> None:
        super().__init__(cash=1_000_000.0)
        self.fill_price = fill_price
        self.fill_ratio = fill_ratio
        self.reject = reject
        self.placed: List[Order] = []

    async def place_order(self, order: Order) -> str:
        self.placed.append(order)
        assert order.order_id is not None
        if self.reject:
            order.status = OrderStatus.REJECTED
            order.metadata["rejection_reason"] = "test reject"
        else:
            order.filled_quantity = order.quantity * self.fill_ratio
            order.average_price = self.fill_price
            order.status = OrderStatus.FILLED if self.fill_ratio >= 1.0 else OrderStatus.PARTIALLY_FILLED
            signed = order.filled_quantity if order.side == OrderSide.BUY else -order.filled_quantity
            self.positions[order.symbol] = self.positions.get(order.symbol, 0) + signed
        self.orders.append(order)
        return order.order_id

    async def cancel_order(self, order_id: str) -> bool:
        for order in self.orders:
            if order.order_id == order_id and order.status == OrderStatus.PARTIALLY_FILLED:
                order.status = OrderStatus.CANCELLED
        return True


@pytest.fixture()
def broker_loop() -> Iterator[asyncio.AbstractEventLoop]:
    """An event loop running in a background thread, like StrategyInstance's loop."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()


def _live_bot(broker: MockBroker, loop: asyncio.AbstractEventLoop | None, tmp_path: Path) -> Tuple[BaseTradingBot, _Repo]:
    """Live-mode bot wired to ``broker`` with fast order polling."""
    repo = _Repo()
    bot = BaseTradingBot(
        config={
            "trading_pair": "AAPL",
            "initial_balance": 100_000.0,
            "data": {"data_source": "file"},
            "trading": {"order_timeout_s": 1.0, "order_poll_s": 0.01},
            "risk": {"risk_per_trade": 0.5, "max_position": 1e9},
        },
        strategy_class=MagicMock(),
        parameters={},
        broker=broker,
        paper_trading=False,
        bot_id=f"live_test_{tmp_path.name}",
        trade_repository=repo,
        trade_notification_hook=lambda *args: None,
    )
    bot.notify_error = MagicMock()  # type: ignore[method-assign]
    if loop is not None:
        bot.attach_broker_loop(loop)
    return bot, repo


class TestPreExitChecks:
    """Exits are blocked only for malformed sizes or prices."""

    def test_profitable_exit_allowed(self) -> None:
        assert RiskController({}).pre_exit_checks(held_size=10, exit_size=10, exit_price=1_000.0)

    def test_oversized_exit_blocked(self) -> None:
        assert not RiskController({}).pre_exit_checks(held_size=10, exit_size=11, exit_price=100.0)

    @pytest.mark.parametrize("held,size,price", [(0, 1, 100.0), (10, 0, 100.0), (10, 10, 0.0)])
    def test_invalid_inputs_blocked(self, held: float, size: float, price: float) -> None:
        assert not RiskController({}).pre_exit_checks(held_size=held, exit_size=size, exit_price=price)


class TestLiveOrderPath:
    """Live orders use the async broker API and record broker fills."""

    def test_buy_records_broker_fill(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=101.0)
        bot, repo = _live_bot(broker, broker_loop, tmp_path)

        bot.execute_trade("buy", price=100.0, size=10)

        assert len(broker.placed) == 1
        sent = broker.placed[0]
        assert sent.side == OrderSide.BUY and sent.order_type == OrderType.MARKET and sent.quantity == 10
        assert sent.client_order_id is not None and len(sent.client_order_id) <= 36
        position = bot.active_positions["AAPL"]
        assert position["entry_price"] == 101.0 and position["size"] == 10
        assert repo.created[0]["entry_price"] == 101.0

    def test_profitable_sell_closes_full_position(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=100.0)
        bot, repo = _live_bot(broker, broker_loop, tmp_path)
        bot.execute_trade("buy", price=100.0, size=10)

        broker.fill_price = 150.0
        bot.execute_trade("sell", price=150.0, size=3)  # sell signals close the whole position

        assert broker.placed[-1].side == OrderSide.SELL and broker.placed[-1].quantity == 10
        assert "AAPL" not in bot.active_positions
        assert repo.updated[0]["exit_price"] == 150.0
        assert repo.updated[0]["gross_pnl"] == pytest.approx(500.0)

    def test_rejected_order_leaves_no_position(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        bot, repo = _live_bot(_FillAtBroker(fill_price=100.0, reject=True), broker_loop, tmp_path)

        bot.execute_trade("buy", price=100.0, size=10)

        assert "AAPL" not in bot.active_positions
        assert repo.created == []
        bot.notify_error.assert_called()  # type: ignore[attr-defined]

    def test_partial_exit_keeps_remainder_open(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=100.0)
        bot, repo = _live_bot(broker, broker_loop, tmp_path)
        bot.execute_trade("buy", price=100.0, size=10)

        broker.fill_ratio = 0.4
        bot.execute_trade("sell", price=110.0, size=10)

        assert bot.active_positions["AAPL"]["size"] == pytest.approx(6.0)
        assert repo.updated == []
        bot.notify_error.assert_called()  # type: ignore[attr-defined]

    def test_no_broker_loop_places_nothing(self, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=100.0)
        bot, repo = _live_bot(broker, None, tmp_path)

        bot.execute_trade("buy", price=100.0, size=10)

        assert broker.placed == [] and repo.created == []
        assert "AAPL" not in bot.active_positions

    def test_second_order_skipped_while_one_in_flight(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=100.0)
        bot, _repo = _live_bot(broker, broker_loop, tmp_path)

        assert bot._order_gate.acquire(blocking=False)
        try:
            bot.execute_trade("buy", price=100.0, size=10)
        finally:
            bot._order_gate.release()

        assert broker.placed == []


class TestReconcile:
    """Startup reconciliation reports bot/broker disagreements."""

    def test_mismatch_reported(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=100.0)
        broker.positions["AAPL"] = 5
        bot, _repo = _live_bot(broker, broker_loop, tmp_path)

        messages = asyncio.run_coroutine_threadsafe(bot.reconcile_with_broker(), broker_loop).result(timeout=5)

        assert len(messages) == 1 and "bot has 0.0, broker has 5.0" in messages[0]

    def test_match_is_silent(self, broker_loop: asyncio.AbstractEventLoop, tmp_path: Path) -> None:
        broker = _FillAtBroker(fill_price=100.0)
        bot, _repo = _live_bot(broker, broker_loop, tmp_path)
        bot.execute_trade("buy", price=100.0, size=10)

        messages = asyncio.run_coroutine_threadsafe(bot.reconcile_with_broker(), broker_loop).result(timeout=5)

        assert messages == []


class TestLiveOrderGuard:
    """BaseBroker.check_live_order_guard: kill switch and notional caps."""

    @staticmethod
    def _order(quantity: float = 10, price: float = 100.0) -> Order:
        return Order(
            symbol="AAPL", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=quantity,
            metadata={"reference_price": price},
        )

    @staticmethod
    def _broker(**limits: Any) -> MockBroker:
        return MockBroker(config={"name": "guard", "type": "mock", "trading_mode": "paper", "live_limits": limits})

    def test_no_limits_allows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRADING_KILL_SWITCH", raising=False)
        assert self._broker().check_live_order_guard(self._order())[0]

    def test_kill_switch_file_blocks(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRADING_KILL_SWITCH", raising=False)
        switch = tmp_path / "KILL"
        broker = self._broker(kill_switch_file=str(switch))
        assert broker.check_live_order_guard(self._order())[0]
        switch.touch()
        allowed, reason = broker.check_live_order_guard(self._order())
        assert not allowed and "Kill switch" in reason

    def test_kill_switch_env_blocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TRADING_KILL_SWITCH", "1")
        assert not self._broker().check_live_order_guard(self._order())[0]

    def test_max_order_notional(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRADING_KILL_SWITCH", raising=False)
        broker = self._broker(max_order_notional=500.0)
        assert not broker.check_live_order_guard(self._order(quantity=10, price=100.0))[0]
        assert broker.check_live_order_guard(self._order(quantity=4, price=100.0))[0]

    def test_daily_notional_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRADING_KILL_SWITCH", raising=False)
        broker = self._broker(max_daily_notional=2_500.0)
        assert broker.check_live_order_guard(self._order())[0]  # 1,000
        assert broker.check_live_order_guard(self._order())[0]  # 2,000
        assert not broker.check_live_order_guard(self._order())[0]  # 3,000 > cap

    def test_cap_without_price_refuses(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRADING_KILL_SWITCH", raising=False)
        order = Order(symbol="ZZZ", side=OrderSide.BUY, order_type=OrderType.MARKET, quantity=1)
        assert not self._broker(max_order_notional=1_000.0).check_live_order_guard(order)[0]
