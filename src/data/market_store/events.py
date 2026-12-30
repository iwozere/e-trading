"""
Corporate events: Alpaca's records in one table, each counted once.

Only ``confirmed`` splits, dividends and spin-offs change prices. ``pending`` events wait for their ex-date or the
first trade after it, ``suspect`` ones for a decision.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any, Optional

import pandas as pd

from src.data.market_store import config, schemas
from src.data.market_store.store import records, utc_now

CONFIRMED, PENDING, SUSPECT, REJECTED, DUPLICATE = "confirmed", "pending", "suspect", "rejected", "duplicate"
SPLIT, DIVIDEND, SPINOFF, SYMBOL_CHANGE = "split", "dividend", "spinoff", "symbol_change"
#: Two sources mean the same split if ratio and day are this close.
SAME_RATIO = 0.02
SAME_SPLIT_DAYS = 5
_DECISION = ["status", "reason", "decided_by"]
#: What Alpaca reports about an event; the rest is ours.
_FACTS = [c for c in schemas.EVENTS.names if c not in (*_DECISION, "security_id", "ingested_at")]


def _row(raw: dict[str, Any], symbol: str, kind: str, status: str, ex_date: Optional[str] = None, **values: Any) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(schemas.EVENTS.names)
    row.update(event_id=raw["id"], symbol=symbol, type=kind, status=status, source=config.SOURCE_ALPACA, ingested_at=utc_now(),
               process_date=date.fromisoformat(raw["process_date"]),
               ex_date=date.fromisoformat(ex_date or raw.get("ex_date") or raw["process_date"]))
    row.update(values)
    return row


def _dividend(raw: dict[str, Any]) -> list[dict[str, Any]]:
    currency = raw.get("currency") or "USD"
    status, reason = (CONFIRMED, None) if currency == "USD" else (SUSPECT, f"amount in {currency}")
    subtype = raw.get("sub_type") or ("special" if raw.get("special") else None)
    return [_row(raw, raw["symbol"], DIVIDEND, status, amount=raw["rate"], currency=currency, subtype=subtype, reason=reason)]


def _capital_gain(raw: dict[str, Any]) -> list[dict[str, Any]]:
    amount = (raw.get("long_term_rate") or 0.0) + (raw.get("short_term_rate") or 0.0)
    return [_row(raw, raw["symbol"], DIVIDEND, CONFIRMED, amount=amount, currency="USD", subtype="capital_gain")] if amount > 0 else []


def _split(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [_row(raw, raw["symbol"], SPLIT, PENDING, numerator=raw["new_rate"], denominator=raw["old_rate"])]
    new_symbol = raw.get("new_symbol")
    if new_symbol and new_symbol != raw["symbol"]:
        rows.append(_row(raw, raw["symbol"], SYMBOL_CHANGE, CONFIRMED, event_id=f"{raw['id']}:symbol", child_symbol=new_symbol))
    return rows


def _stock_dividend(raw: dict[str, Any]) -> list[dict[str, Any]]:
    return [_row(raw, raw["symbol"], SPLIT, PENDING, numerator=raw["rate"], denominator=1.0, subtype="stock_dividend")]


def _spinoff(raw: dict[str, Any]) -> list[dict[str, Any]]:
    return [_row(raw, raw["source_symbol"], SPINOFF, PENDING, child_symbol=raw["new_symbol"], rate=raw["new_rate"] / raw["source_rate"])]


def _name_change(raw: dict[str, Any]) -> list[dict[str, Any]]:
    if raw["old_symbol"] == raw["new_symbol"]:
        return []
    return [_row(raw, raw["old_symbol"], SYMBOL_CHANGE, CONFIRMED, child_symbol=raw["new_symbol"])]


def _merger(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rate = raw["acquirer_rate"] / raw["acquiree_rate"] if raw.get("acquiree_rate") else None
    return [_row(raw, raw["acquiree_symbol"], "merger", CONFIRMED, raw["effective_date"], child_symbol=raw.get("acquirer_symbol"),
                 amount=raw.get("rate") or raw.get("cash_rate"), rate=rate)]


def _information(kind: str, symbol: str) -> Callable[[dict[str, Any]], list[dict[str, Any]]]:
    return lambda raw: [_row(raw, raw[symbol], kind, CONFIRMED, raw.get("effective_date"), child_symbol=raw.get("new_symbol"))]


_PARSERS: dict[str, Callable[[dict[str, Any]], list[dict[str, Any]]]] = {
    "cash_dividends": _dividend, "capital_gains_distributions": _capital_gain, "forward_splits": _split, "reverse_splits": _split,
    "stock_dividends": _stock_dividend, "spin_offs": _spinoff, "name_changes": _name_change, "cash_mergers": _merger,
    "stock_mergers": _merger, "stock_and_cash_mergers": _merger, "worthless_removals": _information("delisting", "symbol"),
    "reorganizations": _information("reorganization", "symbol"), "unit_splits": _information("unit_split", "old_symbol"),
    "rights_distributions": _information("rights", "source_symbol"),
}
#: Calls of single bonds or preferred shares by lottery: no effect on prices.
IGNORED_TYPES = {"partial_calls", "redemptions"}


def normalise(actions: dict[str, list[dict[str, Any]]]) -> tuple[pd.DataFrame, list[str]]:
    """
    Turn Alpaca's corporate actions into ``EVENTS`` rows without security ids.

    Args:
        actions: From ``AlpacaClient.corporate_actions``.

    Returns:
        ``(rows, problems)``: unknown types and unreadable records are listed, never dropped silently.
    """
    rows: list[dict[str, Any]] = []
    problems = []
    for kind, records in actions.items():
        parser = _PARSERS.get(kind)
        if parser is None:
            if kind not in IGNORED_TYPES:
                problems.append(f"unknown event type {kind} ({len(records)} records)")
            continue
        for record in records:
            try:
                rows += parser(record)
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
                problems.append(f"unreadable {kind} record {record.get('id')}: {type(exc).__name__} {exc}")
    return pd.DataFrame(rows, columns=schemas.EVENTS.names), problems


def attach_ids(events: pd.DataFrame, lookup: Callable[[str, date], Optional[int]]) -> pd.DataFrame:
    """Set ``security_id`` and drop events of securities the store does not hold."""
    ids = [lookup(symbol, day) for symbol, day in zip(events["symbol"], events["ex_date"])]
    out = events.assign(security_id=pd.array(ids, dtype="Int64"))
    return out[out["security_id"].notna()].astype({"security_id": "int64"}).reset_index(drop=True)


def merge(stored: pd.DataFrame, fresh: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """
    Update the events table with a new download.

    An unchanged event keeps its status. A changed one is judged again, unless a person decided it. An event that
    Alpaca no longer reports, although its processing date lies in the window, becomes ``rejected``.

    Args:
        stored: Events table.
        fresh: Normalised events with ids.
        start: First processing date that was requested.
        end: Last processing date that was requested.
    """
    latest = {row["event_id"]: row for row in records(fresh)}
    kept = []
    for row in records(stored):
        new = latest.get(row["event_id"])
        if new is None:
            in_window = row["source"] == config.SOURCE_ALPACA and start <= row["process_date"] <= end
            if in_window and row["decided_by"] is None and row["status"] != REJECTED:
                row.update(status=REJECTED, reason="withdrawn by the source")
        elif row["decided_by"] is not None:
            pass
        elif row["reason"] == "withdrawn by the source" or any(not _same(row[c], new[c]) for c in _FACTS):
            row = new
        kept.append(row)
    known = set(stored["event_id"])
    kept += [row for row in latest.values() if row["event_id"] not in known]
    return mark_duplicates(pd.DataFrame(kept, columns=schemas.EVENTS.names))


def _same(old: Any, new: Any) -> bool:
    if old is None or new is None:
        return old is new
    if isinstance(old, (int, float)):
        return abs(old - new) <= 1e-9 * max(1.0, abs(old))
    return bool(old == new)


def yahoo_split(key: str, security_id: int, symbol: str, day: date, numerator: float, denominator: float, reason: str,
                decided_by: Optional[str] = None) -> pd.DataFrame:
    """Return a confirmed split that Alpaca does not report, as one ``EVENTS`` row. ``key`` is the case it settles."""
    row: dict[str, Any] = dict.fromkeys(schemas.EVENTS.names)
    row.update(event_id=f"yahoo:{key}", security_id=security_id, symbol=symbol, type=SPLIT, ex_date=day, process_date=day, numerator=numerator,
               denominator=denominator, source=config.SOURCE_YAHOO, status=CONFIRMED, reason=reason, decided_by=decided_by, ingested_at=utc_now())
    return pd.DataFrame([row])


def same_split(ratio: float, day: date, other: dict[str, Any]) -> bool:
    """Tell whether an event row is this split: sources round the ratio and may date it some days apart."""
    known = float(other["numerator"]) / float(other["denominator"])
    return abs(ratio / known - 1) <= SAME_RATIO and abs((other["ex_date"] - day).days) <= SAME_SPLIT_DAYS


def mark_duplicates(events: pd.DataFrame) -> pd.DataFrame:
    """
    Let every event count once.

    Alpaca lists some dividends twice under different ids. Two different amounts on one day stay, because a regular
    and a special dividend can share an ex-date. Of several splits with the same ratio on one day, one stays.
    A split taken from Yahoo gives way once Alpaca reports it.
    """
    out = events.reset_index(drop=True)
    splits = out[(out["type"] == SPLIT) & ~out["status"].isin([REJECTED, DUPLICATE])]
    from_yahoo = splits[splits["source"] == config.SOURCE_YAHOO]
    others = records(splits[(splits["source"] != config.SOURCE_YAHOO) & splits["security_id"].isin(from_yahoo["security_id"])])
    for index, row in zip(from_yahoo.index, records(from_yahoo)):
        ratio = float(row["numerator"]) / float(row["denominator"])
        if any(o["security_id"] == row["security_id"] and same_split(ratio, row["ex_date"], o) for o in others):
            out.loc[index, ["status", "reason"]] = [DUPLICATE, "Alpaca reports this split too"]
    active = out[out["type"].isin([SPLIT, DIVIDEND]) & ~out["status"].isin([REJECTED, DUPLICATE])]
    value = active["amount"].where(active["type"] == DIVIDEND, active["numerator"] / active["denominator"]).astype(float).round(9)
    order = active.assign(value=value, decided=active["decided_by"].notna()).sort_values(["decided", "event_id"], ascending=[False, True])
    again = order[order.duplicated(["security_id", "type", "ex_date", "value"])].index
    out.loc[again, "status"] = DUPLICATE
    out.loc[again, "reason"] = "same event under another id"
    return out
