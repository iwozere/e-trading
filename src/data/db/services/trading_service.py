"""
Trading Service
---------------
Orchestrates trading DB operations (bots, trades, positions, metrics)
via the repository layer. Returns plain dicts/primitives.

All operations use a single Unit-of-Work and BaseDBService inheritance for
error handling and transactions.

Core functionality:
- Bot management (CRUD, status, performance tracking)
- Trade tracking (open/close trades, PnL calculations)
- Position management (entry/exit fills, PnL tracking)
- Metrics collection and analysis
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List, Tuple

from src.data.db.services.base_service import BaseDBService, handle_db_error, with_uow
from src.trading.services.bot_config_validator import validate_database_bot_record


# ---------- DTO helpers ----------
def _bot_to_dict(b) -> Dict[str, Any]:
    return {
        "id": b.id,
        "user_id": b.user_id,
        # "type" field removed - all config is in the JSON config field
        "config": b.config,
        "description": b.description,
        "status": b.status,
        "started_at": b.started_at,
        "last_heartbeat": b.last_heartbeat,
        "error_count": b.error_count,
        "current_balance": float(b.current_balance) if b.current_balance is not None else None,
        "total_pnl": float(b.total_pnl) if b.total_pnl is not None else None,
        "extra_metadata": b.extra_metadata,
        "created_at": b.created_at,
        "updated_at": b.updated_at,
    }


def _trade_to_dict(t) -> Dict[str, Any]:
    return {
        "id": t.id,
        "bot_id": t.bot_id,
        "trade_type": t.trade_type,
        "strategy_name": t.strategy_name,
        "entry_logic_name": t.entry_logic_name,
        "exit_logic_name": t.exit_logic_name,
        "symbol": t.symbol,
        "interval": t.interval,
        "entry_time": t.entry_time,
        "exit_time": t.exit_time,
        "entry_price": float(t.entry_price) if t.entry_price is not None else None,
        "exit_price": float(t.exit_price) if t.exit_price is not None else None,
        "size": float(t.size) if t.size is not None else None,
        "direction": t.direction,
        "commission": float(t.commission) if t.commission is not None else None,
        "gross_pnl": float(t.gross_pnl) if t.gross_pnl is not None else None,
        "net_pnl": float(t.net_pnl) if t.net_pnl is not None else None,
        "pnl_percentage": float(t.pnl_percentage) if t.pnl_percentage is not None else None,
        "exit_reason": t.exit_reason,
        "status": t.status,
        "extra_metadata": t.extra_metadata,
        "created_at": t.created_at,
        "updated_at": t.updated_at,
        "position_id": t.position_id,
    }


def _position_to_dict(p) -> Dict[str, Any]:
    return {
        "id": p.id,
        "bot_id": p.bot_id,
        "trade_type": p.trade_type,
        "symbol": p.symbol,
        "direction": p.direction,
        "opened_at": p.opened_at,
        "closed_at": p.closed_at,
        "qty_open": float(p.qty_open) if p.qty_open is not None else 0.0,
        "avg_price": float(p.avg_price) if p.avg_price is not None else None,
        "realized_pnl": float(p.realized_pnl) if p.realized_pnl is not None else 0.0,
        "status": p.status,
        "extra_metadata": p.extra_metadata,
    }


def _metric_to_dict(m) -> Dict[str, Any]:
    return {
        "id": m.id,
        "bot_id": m.bot_id,
        "trade_type": m.trade_type,
        "symbol": m.symbol,
        "interval": m.interval,
        "entry_logic_name": m.entry_logic_name,
        "exit_logic_name": m.exit_logic_name,
        "metrics": m.metrics,
        "calculated_at": m.calculated_at,
        "created_at": m.created_at,
    }


class TradingService(BaseDBService):
    """
    Service layer for trading operations.
    Provides high-level business logic for managing bots, trades,
    positions and metrics.
    """

    def __init__(self):
        """Initialize the trading service."""
        super().__init__()

    @with_uow
    @handle_db_error
    def upsert_bot(self, bot: Dict[str, Any]) -> Dict[str, Any]:
        """Upsert a bot configuration."""
        row = self.repos.bots.upsert_bot(bot)
        return self._bot_to_dict(row)

    @with_uow
    @handle_db_error
    def heartbeat(self, bot_id: int) -> None:
        """Update bot heartbeat."""
        self.repos.bots.heartbeat(bot_id)

    @with_uow
    @handle_db_error
    def get_bot_by_id(self, bot_id: int) -> Dict[str, Any] | None:
        """Get a specific bot by ID."""
        from src.data.db.models.model_trading import BotInstance

        bot = self.repos.s.get(BotInstance, bot_id)
        return self._bot_to_dict(bot) if bot else None

    @with_uow
    @handle_db_error
    def get_enabled_bots(self, user_id: int | None = None) -> List[Dict[str, Any]]:
        """Get all enabled bots, optionally filtered by user."""
        from sqlalchemy import select

        from src.data.db.models.model_trading import BotInstance

        query = select(BotInstance).where(BotInstance.status != "disabled")
        if user_id:
            query = query.where(BotInstance.user_id == user_id)

        bots = self.repos.s.execute(query).scalars().all()
        return [self._bot_to_dict(bot) for bot in bots]

    @with_uow
    @handle_db_error
    def get_bots_by_status(self, status: str, user_id: int | None = None) -> List[Dict[str, Any]]:
        """Get bots by status, optionally filtered by user."""
        from sqlalchemy import select

        from src.data.db.models.model_trading import BotInstance

        query = select(BotInstance).where(BotInstance.status == status)
        if user_id:
            query = query.where(BotInstance.user_id == user_id)

        bots = self.repos.s.execute(query).scalars().all()
        return [self._bot_to_dict(bot) for bot in bots]

    @with_uow
    @handle_db_error
    def update_bot_status(
        self, bot_id: int, status: str, error_message: str | None = None, started_at: datetime | None = None
    ) -> bool:
        """
        Update bot status and optionally increment error count.

        Args:
            bot_id: Bot ID to update
            status: New status ('running', 'stopped', 'error', etc.)
            error_message: Optional error message (used with 'error' status)
            started_at: Optional timestamp when bot was started (used with 'running' status)
        """
        from sqlalchemy import update

        from src.data.db.models.model_trading import BotInstance

        update_data: Dict[str, Any] = {"status": status, "updated_at": datetime.now(UTC)}

        # Set started_at timestamp when bot starts running
        if status == "running" and started_at:
            update_data["started_at"] = started_at

        if status == "error" and error_message:
            # Increment error count and store error in extra_metadata
            bot = self.repos.s.get(BotInstance, bot_id)
            if bot:
                error_count = (bot.error_count or 0) + 1
                metadata = bot.extra_metadata or {}
                metadata["last_error"] = error_message
                metadata["last_error_time"] = datetime.now(UTC).isoformat()

                update_data.update({"error_count": error_count, "extra_metadata": metadata})

        result = self.repos.s.execute(update(BotInstance).where(BotInstance.id == bot_id).values(**update_data))
        return result.rowcount > 0  # type: ignore[attr-defined]

    @with_uow
    @handle_db_error
    def update_bot_performance(
        self, bot_id: int, current_balance: float | None = None, total_pnl: float | None = None
    ) -> bool:
        """Update bot performance metrics."""
        from sqlalchemy import update

        from src.data.db.models.model_trading import BotInstance

        update_data: Dict[str, Any] = {"updated_at": datetime.now(UTC)}

        if current_balance is not None:
            update_data["current_balance"] = current_balance
        if total_pnl is not None:
            update_data["total_pnl"] = total_pnl

        result = self.repos.s.execute(update(BotInstance).where(BotInstance.id == bot_id).values(**update_data))
        return result.rowcount > 0  # type: ignore[attr-defined]

    @with_uow
    @handle_db_error
    def add_trade(self, trade: Dict[str, Any]) -> Dict[str, Any]:
        """Add a new trade."""
        row = self.repos.trades.add(trade)
        return self._trade_to_dict(row)

    @with_uow
    @handle_db_error
    def close_trade(self, trade_id: str, **fields) -> bool:
        """Close a trade."""
        if not fields:
            return False
        self.repos.trades.close_trade(int(trade_id), **fields)
        return True

    @with_uow
    @handle_db_error
    def get_open_trades(self, symbol: str | None = None) -> List[Dict[str, Any]]:
        """Get open trades, optionally filtered by symbol."""
        rows = self.repos.trades.open_trades(symbol)
        return [self._trade_to_dict(t) for t in rows]

    @with_uow
    @handle_db_error
    def get_pnl_summary(self, bot_id: str | None = None) -> Dict[str, Any]:
        """Get PnL summary, optionally filtered by bot."""
        agg = self.repos.trades.pnl_summary(int(bot_id) if bot_id is not None else None)
        return {
            "net_pnl": float(agg.net_pnl or 0),
            "n_trades": int(agg.n_trades or 0),
        }

    @with_uow
    @handle_db_error
    def get_daily_realized_pnl(self, days: int = 30, user_id: int | None = None) -> List[Dict[str, Any]]:
        """
        Get realized net PnL per UTC day, with live and paper trades kept apart.

        Args:
            days: Number of days to return, today included
            user_id: Only this user's bots; None for all bots

        Returns:
            One row per day, oldest first, with ``date``, ``live``, ``paper``,
            ``live_trades`` and ``paper_trades``; days without trades are zero
        """
        first_day = datetime.now(UTC).date() - timedelta(days=days - 1)
        rows: Dict[str, Dict[str, Any]] = {}
        for offset in range(days):
            day = (first_day + timedelta(days=offset)).isoformat()
            rows[day] = {"date": day, "live": 0.0, "paper": 0.0, "live_trades": 0, "paper_trades": 0}

        cutoff = datetime(first_day.year, first_day.month, first_day.day)
        for trade in self.repos.trades.closed_since(cutoff, user_id):
            row = rows.get(trade.exit_time.date().isoformat())  # type: ignore[union-attr]
            if row is None:
                continue
            kind = "live" if trade.trade_type == "live" else "paper"
            row[kind] += float(trade.net_pnl or 0)
            row[f"{kind}_trades"] += 1
        return list(rows.values())

    @with_uow
    @handle_db_error
    def ensure_open_position(
        self,
        *,
        bot_id: str,
        trade_type: str,
        symbol: str,
        direction: str,
        opened_at: datetime | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """Ensure an open position exists."""
        row = self.repos.positions.ensure_open(
            bot_id=int(bot_id),
            trade_type=trade_type,
            symbol=symbol,
            direction=direction,
            opened_at=opened_at,
            metadata=metadata,
        )
        return self._position_to_dict(row)

    @with_uow
    @handle_db_error
    def apply_fill(
        self,
        position_id: str,
        *,
        action: str,
        qty: float,
        price: float,
        ts: datetime | None = None,
        close_when_flat: bool = True,
    ) -> Dict[str, Any]:
        """Apply a fill to a position."""
        row = self.repos.positions.apply_fill(
            position_id=int(position_id),
            action=action,
            qty=qty,
            price=price,
            ts=ts,
            close_when_flat=close_when_flat,
        )
        return self._position_to_dict(row)

    @with_uow
    @handle_db_error
    def close_if_flat(self, position_id: str, ts: datetime | None = None) -> Dict[str, Any]:
        """Close a position if it's flat."""
        row = self.repos.positions.close_if_flat(position_id=position_id, ts=ts)
        return self._position_to_dict(row)

    @with_uow
    @handle_db_error
    def mark_closed(self, position_id: str, ts: datetime | None = None) -> Dict[str, Any]:
        """Mark a position as closed."""
        row = self.repos.positions.mark_closed(position_id=position_id, ts=ts)
        return self._position_to_dict(row)

    @with_uow
    @handle_db_error
    def get_open_positions(
        self,
        *,
        bot_id: str | None = None,
        symbol: str | None = None,
    ) -> List[Dict[str, Any]]:
        """Get open positions, optionally filtered by bot and symbol."""
        rows = self.repos.positions.open_positions(bot_id=int(bot_id) if bot_id is not None else None, symbol=symbol)
        return [self._position_to_dict(p) for p in rows]

    @with_uow
    @handle_db_error
    def add_metric(self, metric: Dict[str, Any]) -> Dict[str, Any]:
        """Add a new metric."""
        row = self.repos.metrics.add(metric)
        return self._metric_to_dict(row)

    @with_uow
    @handle_db_error
    def latest_metrics(self, bot_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get latest metrics for a bot."""
        rows = self.repos.metrics.latest_for_bot(int(bot_id), limit=limit)
        return [self._metric_to_dict(m) for m in rows]

    @with_uow
    @handle_db_error
    def validate_bot_configuration(self, bot_id: int) -> Tuple[bool, List[str], List[str]]:
        """
        Validate a bot's configuration from the database.

        Args:
            bot_id: Bot ID to validate

        Returns:
            Tuple of (is_valid, errors, warnings)
        """
        from src.data.db.models.model_trading import BotInstance

        bot = self.repos.s.get(BotInstance, bot_id)
        if not bot:
            return False, [f"Bot with ID {bot_id} not found"], []

        bot_dict = self._bot_to_dict(bot)
        return validate_database_bot_record(bot_dict)

    @with_uow
    @handle_db_error
    def validate_all_bot_configurations(
        self, user_id: int | None = None
    ) -> Dict[int, Tuple[bool, List[str], List[str]]]:
        """
        Validate configurations for all bots, optionally filtered by user.

        Args:
            user_id: Optional user ID to filter bots

        Returns:
            Dictionary mapping bot_id to (is_valid, errors, warnings)
        """
        bots = self.get_enabled_bots(user_id)
        results = {}

        for bot in bots:
            bot_id = bot["id"]
            is_valid, errors, warnings = validate_database_bot_record(bot)
            results[bot_id] = (is_valid, errors, warnings)

        return results

    # Keep DTO helpers as instance methods for convenience
    def _bot_to_dict(self, b) -> Dict[str, Any]:
        return _bot_to_dict(b)

    def _trade_to_dict(self, t) -> Dict[str, Any]:
        return _trade_to_dict(t)

    def _position_to_dict(self, p) -> Dict[str, Any]:
        return _position_to_dict(p)

    def _metric_to_dict(self, m) -> Dict[str, Any]:
        return _metric_to_dict(m)


# Global service instance
trading_service = TradingService()


# Configuration schema for bot configurations
def get_bot_configuration_schema() -> Dict[str, Any]:
    """
    Get the expected configuration schema for bot configurations.

    Returns the JSON Schema loaded from the YAML schema file.

    Returns:
        Dictionary describing the expected configuration structure
    """
    from src.trading.services.schema_validator import _schema_validator

    return _schema_validator.load_schema("bot_config.yaml")
