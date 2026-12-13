"""Tests for the realized PnL query and its per-day aggregation."""

from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

from sqlalchemy.orm import Session

from src.data.db.repos.repo_trading import BotsRepo, TradesRepo
from src.data.db.repos.repo_users import UsersRepo
from src.data.db.services.trading_service import TradingService
from src.data.db.tests.repos.conftest import ensure_user_for_telegram


def test_daily_realized_pnl(db_session: Session):
    trades = TradesRepo(db_session)
    users = UsersRepo(db_session)
    owner, other = (
        ensure_user_for_telegram(users, f"pnl-user-{n}", defaults_user={"email": f"pnl{n}@example.com"}) for n in (1, 2)
    )
    bots = BotsRepo(db_session)
    owner_bot, other_bot = (bots.upsert_bot({"user_id": u.id, "status": "stopped", "config": {}}) for u in (owner, other))
    now = datetime.now(UTC).replace(tzinfo=None)

    def add(bot, pnl: str | None, trade_type: str = "paper", status: str = "closed", days_ago: int = 0) -> None:
        trades.add({
            "bot_id": bot.id, "trade_type": trade_type, "status": status, "symbol": "BTCUSDT", "interval": "1h",
            "direction": "long", "entry_logic_name": "e", "exit_logic_name": "x",
            "exit_time": now - timedelta(days=days_ago), "net_pnl": Decimal(pnl) if pnl else None,
        })  # fmt: skip

    add(owner_bot, "10.5")
    add(owner_bot, "-4", trade_type="live")
    add(owner_bot, "3", days_ago=1)
    add(owner_bot, "99", status="open")
    add(owner_bot, None)
    add(owner_bot, "50", days_ago=5)
    add(other_bot, "7")

    service = TradingService()
    service._db = SimpleNamespace(uow=lambda: nullcontext(SimpleNamespace(trades=trades)))  # type: ignore[assignment]
    rows = service.get_daily_realized_pnl(days=3, user_id=owner.id)

    assert [row["paper"] for row in rows] == [0.0, 3.0, 10.5]
    assert rows[-1] == {"date": now.date().isoformat(), "live": -4.0, "paper": 10.5, "live_trades": 1, "paper_trades": 1}
    assert service.get_daily_realized_pnl(days=1)[0]["paper"] >= 17.5
