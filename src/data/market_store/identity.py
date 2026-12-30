"""
Security ids and tickers over time.

A security keeps its id when its ticker changes. Securities the FMP vintage knows keep the vintage's id, so the
history continues without a break; others get an id from ``NEW_ID_OFFSET`` up. Tickers are stored as Alpaca writes
them (``BRK.B``, ``BAC.PRB``); ``yahoo_symbol`` converts them to the form used elsewhere in the project.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Optional

import pandas as pd

from src.data.market_store import config, schemas
from src.data.market_store.store import empty, records
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

#: Sessions with identical bars that prove an unannounced ticker change.
MIN_MATCHING_BARS = 3
_DERIVED_NAME = re.compile(r"\b(warrants?|rights?|units?)\b", re.IGNORECASE)
_SUFFIXES = {"WS": "WT", "U": "UN", "RT": "RI"}


@dataclass(frozen=True)
class Rename:
    """A ticker change."""

    day: date
    old: str
    new: str


def yahoo_symbol(symbol: str) -> str:
    """Convert an Alpaca symbol to the project's (Yahoo's) form: ``BRK.B`` -> ``BRK-B``, ``BAC.PRB`` -> ``BAC-PB``."""
    if "." not in symbol:
        return symbol
    root, suffix = symbol.split(".", 1)
    if suffix.startswith("PR"):
        return f"{root}-P{suffix[2:]}"
    return f"{root}-{_SUFFIXES.get(suffix, suffix.replace('.', '-'))}"


def is_common(symbol: str, name: Optional[str]) -> bool:
    """
    True for shares and funds, False for preferred shares, warrants, rights and units.

    Nasdaq marks the latter with a fifth letter (``DAVEW``), but some shares also end that way, so the name decides.

    Args:
        symbol: Alpaca symbol.
        name: Name of the listing.
    """
    if "." in symbol:
        suffix = symbol.split(".", 1)[1]
        return len(suffix) == 1 and suffix not in ("U", "V")
    return not (len(symbol) == 5 and symbol[-1] in "WRUZ" and _DERIVED_NAME.search(name or ""))


def renames(events: pd.DataFrame) -> list[Rename]:
    """Return the ticker changes among normalised events, oldest first."""
    rows = events[(events["type"] == "symbol_change") & (events["status"] != "rejected")]
    changes = {Rename(row["ex_date"], row["symbol"], row["child_symbol"]) for row in records(rows)}
    return sorted(changes, key=lambda r: (r.day, r.old, r.new))


def ticker_history(symbol: str, changes: list[Rename], since: date) -> list[tuple[str, Optional[date]]]:
    """
    Walk back from today's ticker.

    Args:
        symbol: Today's ticker.
        changes: Ticker changes, oldest first.
        since: Changes on or before this day are ignored.

    Returns:
        ``[(ticker, first day)]``, newest first; the oldest has no first day.
    """
    out: list[tuple[str, Optional[date]]] = []
    current = symbol
    for change in reversed(changes):
        if change.new == current and change.day > since:
            out.append((current, change.day))
            current = change.old
    return [*out, (current, None)]


def build_symbols(assets: pd.DataFrame, changes: list[Rename], base_day: date, start: date,
                  resolve: Callable[[str], Optional[int]]) -> pd.DataFrame:
    """
    Create the ticker table of a new store.

    Args:
        assets: Listings (``AlpacaClient.assets``).
        changes: Ticker changes since ``base_day``.
        base_day: Last day of the FMP vintage: tickers are matched as they were then.
        start: First stored session.
        resolve: FMP security id of a ticker (Yahoo form) on ``base_day``, or None.

    Returns:
        A ``SYMBOLS`` frame. If two listings lead to the same FMP security, the active one keeps the id.
    """
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    next_id = config.NEW_ID_OFFSET
    ordered = assets.sort_values(["listed", "symbol"], ascending=[False, True])
    for asset in records(ordered):
        periods = ticker_history(asset["symbol"], changes, base_day)
        base = periods[-1][0]
        security_id = resolve(yahoo_symbol(base))
        origin = "fmp"
        if security_id is None or security_id in used:
            security_id, origin = next_id, "new"
            next_id += 1
        used.add(security_id)
        end: Optional[date] = None
        for ticker, first in periods:
            rows.append(_period(security_id, ticker, first or start, end, asset["name"], asset["exchange"], bool(asset["listed"]), origin,
                                yahoo_symbol(base) if origin == "fmp" else None))
            end = first - timedelta(days=1) if first else None
    return pd.DataFrame(rows, columns=schemas.SYMBOLS.names)


def _period(security_id: int, symbol: str, valid_from: date, valid_to: Optional[date], name: Optional[str], exchange: Optional[str],
            listed: bool, origin: str, base_symbol: Optional[str]) -> dict[str, Any]:
    return {"security_id": security_id, "symbol": symbol, "valid_from": valid_from, "valid_to": valid_to, "name": name,
            "exchange": exchange, "listed": listed, "origin": origin, "base_symbol": base_symbol}


class SymbolTable:
    """The ticker table with the nightly updates."""

    def __init__(self, frame: Optional[pd.DataFrame] = None) -> None:
        """
        Args:
            frame: A ``SYMBOLS`` frame (default: empty).
        """
        self.rows: list[dict[str, Any]] = records(empty(schemas.SYMBOLS) if frame is None else frame)

    def frame(self) -> pd.DataFrame:
        """Return the table."""
        return pd.DataFrame(self.rows, columns=schemas.SYMBOLS.names)

    def current(self) -> dict[str, dict[str, Any]]:
        """Return ``{ticker: row}`` of the tickers in use."""
        return {row["symbol"]: row for row in self.rows if row["valid_to"] is None}

    def ticker(self, security_id: int) -> str:
        """Return the newest ticker of a security."""
        rows = [row for row in self.rows if row["security_id"] == security_id]
        return max(rows, key=lambda row: (row["valid_to"] is None, row["valid_from"]))["symbol"]

    def resolver(self) -> Callable[[str, date], Optional[int]]:
        """Return a lookup ``(ticker, day) -> security id``; it prefers the owner on that day, then the current one."""
        periods: dict[str, list[dict[str, Any]]] = {}
        for row in self.rows:
            periods.setdefault(row["symbol"], []).append(row)

        def lookup(symbol: str, day: date) -> Optional[int]:
            owners = periods.get(symbol, [])
            on_day = [row for row in owners if row["valid_from"] <= day and (row["valid_to"] is None or day <= row["valid_to"])]
            now = [row for row in owners if row["valid_to"] is None]
            for choice in (on_day, now, owners if len(owners) == 1 else []):
                if choice:
                    return int(choice[-1]["security_id"])
            return None

        return lookup

    def apply_renames(self, changes: list[Rename], today: date) -> list[Rename]:
        """
        Move securities to their new tickers. Applying the same change twice does nothing.

        Args:
            changes: Ticker changes, oldest first; those after ``today`` wait.
            today: Current day.

        Returns:
            The changes that had an effect.
        """
        applied = []
        for change in changes:
            holder = self.current().get(change.old)
            if holder is None or change.day > today or change.day <= holder["valid_from"]:
                continue
            self._move(holder, change.new, change.day)
            applied.append(change)
        return applied

    def _move(self, holder: dict[str, Any], symbol: str, day: date) -> None:
        previous = self.current().get(symbol)
        if previous is not None:  # the ticker was handed over: its former owner no longer trades under it
            previous["valid_to"], previous["listed"] = day - timedelta(days=1), False
        holder["valid_to"] = day - timedelta(days=1)
        self.rows.append(holder | {"symbol": symbol, "valid_from": day, "valid_to": None})

    def update_listings(self, assets: pd.DataFrame) -> list[str]:
        """
        Refresh names, exchanges and listing state.

        Returns:
            Active tickers nobody holds yet: new listings, or ticker changes nobody announced.
        """
        listings = {row["symbol"]: row for row in records(assets)}
        current = self.current()
        for symbol, row in current.items():
            listing = listings.get(symbol)
            row["listed"] = bool(listing and listing["listed"])
            if listing:
                row["name"], row["exchange"] = listing["name"], listing["exchange"]
        return sorted(symbol for symbol, listing in listings.items() if listing["listed"] and symbol not in current)

    def drop_unseen(self, seen: set[str]) -> None:
        """Remove delisted securities that have no bar at all; used once, when a new store is filled."""
        gone = {row["security_id"] for symbol, row in self.current().items() if not row["listed"] and symbol not in seen}
        self.rows = [row for row in self.rows if row["security_id"] not in gone]

    def add_new(self, symbols: list[str], assets: pd.DataFrame, bars: pd.DataFrame, stored: pd.DataFrame, today: date) -> list[Rename]:
        """
        Register tickers nobody holds, once they have traded.

        A ticker whose bars equal those of a security that is no longer listed is that security under a new name.

        Args:
            symbols: From ``update_listings``.
            assets: Listings.
            bars: Downloaded bars with ``symbol``.
            stored: Bars already in the store.
            today: Current day.

        Returns:
            The unannounced ticker changes found.
        """
        listings = {row["symbol"]: row for row in records(assets)}
        gone = {row["security_id"]: row for row in self.current().values() if not row["listed"]}
        known = stored[stored["security_id"].isin(gone) & (stored["volume"] > 0)]
        prints: dict[tuple[Any, ...], int] = dict(zip(zip(known["date"], known["close"], known["volume"]), known["security_id"]))
        next_id = max([config.NEW_ID_OFFSET - 1, *(row["security_id"] for row in self.rows)]) + 1
        found = []
        traded = {str(symbol): group for symbol, group in bars[bars["symbol"].isin(symbols)].groupby("symbol")}
        for symbol, group in traded.items():
            matches = [prints[key] for key in zip(group["date"], group["close"], group["volume"]) if key in prints]
            if len(matches) >= MIN_MATCHING_BARS and len(set(matches)) == 1 and gone[matches[0]]["valid_to"] is None:
                holder = gone[matches[0]]
                days = {day for day, close, volume in prints if prints[(day, close, volume)] == matches[0]}
                later = [day for day in group["date"] if day not in days]
                change = Rename(min(later, default=today), holder["symbol"], symbol)
                self._move(holder, symbol, change.day)
                self.rows[-1]["listed"] = True
                found.append(change)
                continue
            listing = listings[symbol]
            self.rows.append(_period(next_id, symbol, min(group["date"]), None, listing["name"], listing["exchange"], True, "new", None))
            next_id += 1
        return found
