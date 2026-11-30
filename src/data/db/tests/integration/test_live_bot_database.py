"""
Test LiveTradingBot Database Integration
---------------------------------------

Checks the bot and trade persistence the live trading bot relies on: creating a bot row, updating it by id, and
finding its open trades again after a restart.

IMPORTANT: This test uses isolated test database fixtures, NOT production database.
"""

import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.db.models.model_trading import BotInstance
from src.data.db.models.model_users import User
from src.data.db.repos.repo_trading import BotsRepo, TradesRepo

_BOT_CONFIG = {"symbol": "BTCUSDT", "broker": {"type": "binance", "trading_mode": "paper"}}


@pytest.fixture
def owner(db_session) -> User:
    """A user to own the test bots (trading_bots.user_id is a required foreign key)."""
    user = User(email="live_bot_owner@example.com")
    db_session.add(user)
    db_session.flush()
    return user


def _create_bot(db_session, owner: User, **overrides) -> BotInstance:
    bot_data = {
        "user_id": owner.id,
        "status": "running",
        "config": _BOT_CONFIG,
        "current_balance": 1000.0,
        "extra_metadata": {"trading_pair": "BTCUSDT", "interval": "1h"},
    }
    bot_data.update(overrides)
    bot = BotsRepo(db_session).upsert_bot(bot_data)
    db_session.flush()
    return bot


class TestLiveBotDatabase:
    """Test LiveTradingBot database integration using isolated test database."""

    def test_bot_initialization_database(self, db_session, owner):
        """A new bot gets a database-assigned integer id and can be read back."""
        bot = _create_bot(db_session, owner)

        assert isinstance(bot.id, int)
        retrieved = db_session.get(BotInstance, bot.id)
        assert retrieved is not None
        assert retrieved.user_id == owner.id
        assert retrieved.config == _BOT_CONFIG

    def test_upsert_updates_existing_bot(self, db_session, owner):
        """Upserting with an existing id updates that bot instead of creating a new one."""
        bot = _create_bot(db_session, owner)

        updated = BotsRepo(db_session).upsert_bot({"id": bot.id, "status": "stopped", "error_count": 2})
        db_session.flush()

        assert updated.id == bot.id
        assert updated.status == "stopped"
        assert updated.error_count == 2
        assert db_session.query(BotInstance).filter(BotInstance.user_id == owner.id).count() == 1

    def test_restart_recovery(self, db_session, owner):
        """An open trade recorded for a bot is found again when the bot restarts."""
        bot = _create_bot(db_session, owner)
        trading_pair = "BTCUSDT"
        trades_repo = TradesRepo(db_session)

        trades_repo.add(
            {
                "bot_id": bot.id,
                "trade_type": "paper",
                "strategy_name": "TestStrategy",
                "entry_logic_name": "RSIEntry",
                "exit_logic_name": "ATRExit",
                "symbol": trading_pair,
                "interval": "1h",
                "entry_time": datetime.now(UTC),
                "buy_order_created": datetime.now(UTC),
                "entry_price": 50000.0,
                "entry_value": 1000.0,
                "size": 0.02,
                "direction": "long",
                "status": "open",
                "extra_metadata": {"test": True},
            }
        )
        db_session.flush()

        # Simulate restart - load open positions
        open_trades = [t for t in trades_repo.open_trades(trading_pair) if t.bot_id == bot.id]

        assert len(open_trades) == 1
        assert open_trades[0].symbol == trading_pair
        assert open_trades[0].status == "open"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
