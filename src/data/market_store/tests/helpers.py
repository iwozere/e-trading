"""Builders shared by the market store tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import pandas as pd

from src.data.market_store import schemas
from src.data.market_store.events import normalise

NOW = datetime(2026, 12, 11, 22, 30, tzinfo=timezone.utc)  # a Friday evening after the close
DAYS = [date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10, 11)]


def bar(security_id: int, day: date, open_: float, close: Optional[float] = None, volume: float = 1000.0) -> dict[str, Any]:
    """One raw bar."""
    close = open_ if close is None else close
    return {"security_id": security_id, "date": day, "open": open_, "high": max(open_, close), "low": min(open_, close), "close": close,
            "volume": volume, "vwap": close, "trade_count": 10.0, "source": "alpaca", "flags": 0, "ingested_at": NOW}


def bars(*rows: dict[str, Any]) -> pd.DataFrame:
    """A ``BARS`` frame."""
    return pd.DataFrame(list(rows), columns=schemas.BARS.names)


def split(event_id: str, symbol: str, day: str, new: float, old: float, **extra: Any) -> dict[str, Any]:
    """An Alpaca split record."""
    return {"id": event_id, "symbol": symbol, "ex_date": day, "process_date": day, "new_rate": new, "old_rate": old, **extra}


def dividend(event_id: str, symbol: str, day: str, rate: float, **extra: Any) -> dict[str, Any]:
    """An Alpaca dividend record."""
    return {"id": event_id, "symbol": symbol, "ex_date": day, "process_date": day, "rate": rate, **extra}


def events(actions: dict[str, list[dict[str, Any]]], ids: dict[str, int]) -> pd.DataFrame:
    """Normalised events with ids."""
    frame, problems = normalise(actions)
    assert problems == []
    return frame.assign(security_id=frame["symbol"].map(ids))


def assets(*rows: tuple[str, bool]) -> pd.DataFrame:
    """An asset list of ``(symbol, listed)``."""
    return pd.DataFrame([{"symbol": s, "name": f"{s} Inc.", "exchange": "NYSE", "listed": listed} for s, listed in rows])


class FakeAlpaca:
    """Stands in for ``AlpacaClient``; tests change its attributes between nights."""

    def __init__(self, listed: pd.DataFrame, prices: dict[str, dict[date, tuple[float, float]]]) -> None:
        self.listed = listed
        self.prices = prices
        self.actions: dict[str, list[dict[str, Any]]] = {}
        self.requests = 0

    def assets(self) -> pd.DataFrame:
        return self.listed.copy()

    def corporate_actions(self, start: date, end: date) -> dict[str, list[dict[str, Any]]]:
        return {k: [r for r in rows if start <= date.fromisoformat(r["process_date"]) <= end] for k, rows in self.actions.items()}

    def daily_bars(self, symbols: list[str], start: date, end: date) -> pd.DataFrame:
        rows = [{"symbol": s, "date": d, "open": o, "high": max(o, c), "low": min(o, c), "close": c, "volume": 1000.0, "vwap": c, "trade_count": 9.0}
                for s in symbols for d, (o, c) in self.prices.get(s, {}).items() if start <= d <= end]
        return pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume", "vwap", "trade_count"])


def fake_yahoo(prices: dict[str, dict[date, tuple[float, float]]], splits: Optional[dict[str, tuple[date, float]]] = None) -> Any:
    """A Yahoo fetch: closes restated for ``splits``, as yfinance delivers them."""
    known = splits or {}

    def fetch(symbols: list[str], interval: str, start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
        out = {}
        for symbol in symbols:
            rows = {d: v for d, v in prices.get(symbol, {}).items() if start.date() <= d < end.date()}
            if not rows:
                continue
            day, ratio = known.get(symbol, (None, 1.0))
            factor = [ratio if day and d < day else 1.0 for d in rows]
            out[symbol] = pd.DataFrame({
                "Open": [o / f for (o, _), f in zip(rows.values(), factor)], "High": [max(v) / f for v, f in zip(rows.values(), factor)],
                "Low": [min(v) / f for v, f in zip(rows.values(), factor)], "Close": [c / f for (_, c), f in zip(rows.values(), factor)],
                "Volume": [1000.0 * f for f in factor], "Dividends": 0.0, "Stock Splits": [ratio if d == day else 0.0 for d in rows],
            }, index=pd.DatetimeIndex([pd.Timestamp(d) for d in rows], tz="America/New_York"))
        return out

    return fetch


def flat(price: float, until: date = DAYS[-1]) -> dict[date, tuple[float, float]]:
    """The same open and close every day."""
    return {d: (price, price) for d in DAYS if d <= until}


def later(days: int) -> datetime:
    """``NOW`` some days later."""
    return NOW + timedelta(days=days)
