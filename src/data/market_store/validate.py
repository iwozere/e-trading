"""Compare the stored raw bars with an independent store (EODHD) — the acceptance check of phase 1."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any

import pandas as pd

from src.data.eodhd_pipeline.store import AmbiguousSymbol, EodhdStore
from src.data.market_store import config
from src.data.market_store.identity import SymbolTable, yahoo_symbol
from src.data.market_store.store import MarketStore

COLUMNS = ["open", "high", "low", "close", "volume"]


def compare_with_eodhd(store: MarketStore, others: Iterable[EodhdStore], start: date, end: date) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compare raw bars of the same ticker and day.

    Args:
        store: The market data store.
        others: EODHD stores (stocks, funds).
        start: First day.
        end: Last day.

    Returns:
        ``(paired bars with a relative difference per column, summary)``.
    """
    ours = store.bars(config.SOURCE_ALPACA, start, end)
    ours = ours[ours["volume"] > 0]
    active = set(ours["security_id"])
    table = SymbolTable(store.symbols())
    names: dict[str, int] = {}
    for row in sorted(table.rows, key=lambda r: r["valid_from"]):  # a renamed security is found under any of its tickers
        if row["security_id"] in active:
            names.setdefault(yahoo_symbol(row["symbol"]), row["security_id"])
    parts = []
    for other in others:
        ids = {}
        for name, security_id in names.items():
            try:
                info = other.resolve(name, end)
            except AmbiguousSymbol:
                continue
            if info is not None and info.last_price_date is not None and info.last_price_date >= start:
                ids[info.security_id] = security_id
        for their_id, frame in other.bulk_daily(ids, start, end).items():
            parts.append(frame[COLUMNS].assign(security_id=ids[their_id], date=pd.DatetimeIndex(frame.index).date))
    theirs = pd.concat(parts, ignore_index=True).drop_duplicates(["security_id", "date"])
    both = ours.merge(theirs[theirs["volume"] > 0], on=["security_id", "date"], suffixes=("", "_eodhd"))
    for column in COLUMNS:
        both[f"{column}_diff"] = (both[f"{column}_eodhd"] / both[column] - 1).abs()
    both.insert(1, "symbol", both["security_id"].map({row["security_id"]: row["symbol"] for row in table.rows if row["valid_to"] is None}))
    summary: dict[str, Any] = {"bars": len(both), "securities": int(both["security_id"].nunique()), "securities_in_store": len(active)}
    for column in COLUMNS:
        difference = both[f"{column}_diff"]
        summary[column] = {"within_0.1%": round(float((difference <= 0.001).mean()), 5), "over_1%": round(float((difference > 0.01).mean()), 5)}
    return both, summary
