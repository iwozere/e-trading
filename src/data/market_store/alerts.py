"""Telegram and email messages of the market data store."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.data.market_store import config
from src.data.market_store.identity import yahoo_symbol
from src.data.market_store.store import records
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MAX_LISTED = 40
#: ``(title, message) -> delivered``.
Send = Callable[[str, str], bool]


def send(title: str, message: str) -> bool:
    """
    Queue a message for the admins on Telegram and by email. Never raises.

    Returns:
        True if the notification service took it.
    """
    try:
        from src.notification.service.client import NotificationServiceClient

        client = NotificationServiceClient(service_url="database://")
        result = asyncio.run(client.send_to_admins(title=title, message=message, channels=list(config.ALERT_CHANNELS)))
    except Exception:  # an alert must never break the download
        _logger.exception("Could not send the alert %r", title)
        return False
    if not result.get("success"):
        _logger.error("Alert %r was not accepted: %s", title, result)
    return bool(result.get("success"))


def open_position_tickers() -> set[str]:
    """
    Return the tickers with an open position: broker statement, Kestrel, trading bots.

    Returns:
        Tickers in the project's form (``BRK-B``); empty, with an error in the log, if the database is unavailable.
    """
    from sqlalchemy import func, select

    try:
        from src.data.db.core.database import session_scope
        from src.data.db.models.model_kestrel import K20Position
        from src.data.db.models.model_trade_ledger import TradeLedgerOpenPosition as Statement
        from src.data.db.models.model_trading import Position

        with session_scope() as session:
            newest = select(func.max(Statement.report_date)).scalar_subquery()
            found = set(session.scalars(select(Statement.symbol).where(Statement.report_date == newest, Statement.position != 0)))
            found |= set(session.scalars(select(K20Position.ticker).where(K20Position.status == "open")))
            found |= set(session.scalars(select(Position.symbol).where(Position.closed_at.is_(None), Position.qty_open != 0)))
    except Exception:  # without the database the holds are still reported, one night later
        _logger.exception("Could not read the open positions")
        return set()
    return {ticker.strip().upper().replace(" ", "-").replace(".", "-") for ticker in found}


def command(root: Path, action: str) -> str:
    """Return a complete shell command for the store's command line."""
    python = PROJECT_ROOT / ".venv" / "bin" / "python"
    return f"cd {PROJECT_ROOT} && {python} src/data/market_store/cli.py --data-root {root} {action}"


def holds_message(due: pd.DataFrame, positions: set[str], root: Path) -> str:
    """
    Describe the securities that need a decision.

    Args:
        due: Holds to report.
        positions: Alpaca tickers with an open position; they come first.
        root: Store root, for the commands.
    """
    ordered = due.assign(urgent=due["symbol"].isin(positions)).sort_values(["urgent", "symbol"], ascending=[False, True])
    lines = [f"{len(due)} ticker(s) are left out of pipeline results until you decide."]
    for row in records(ordered.head(MAX_LISTED)):
        lines.append(f"\n[{row['hold_id']}] {yahoo_symbol(row['symbol'])}: {row['detail']} (since {row['opened_session']})")
        if row["urgent"]:
            lines.append("OPEN POSITION: its stop is not checked from stored prices.")
    if len(ordered) > MAX_LISTED:
        lines.append(f"\n... and {len(ordered) - MAX_LISTED} more.")
    lines += ["\nReplace NUMBER with the number in brackets.", "What accept and reject mean for each case:", command(root, "holds"),
              "Accept:", command(root, "accept NUMBER"), "Reject:", command(root, "reject NUMBER")]
    return "\n".join(lines)
