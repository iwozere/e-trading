"""Checks of a night's data: splits against prices, unexplained price jumps, coverage, spin-offs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.market_store import config
from src.data.market_store import events as ev
from src.data.market_store.store import records

#: Below this ratio (for example a 5% stock dividend) a normal day hides the split, so prices prove nothing.
MIN_CHECKABLE_RATIO = 1.2
#: How far the overnight move may be from the split ratio: half of the split itself, at most a factor of two.
MAX_SPLIT_ERROR = math.log(2.0)
#: A distribution below this share of the parent's price is applied without asking.
SMALL_SPINOFF = 0.02
#: A distribution of unknown value counts as harmless if the parent opened at most this much lower.
HARMLESS_DROP = 0.05
#: Overnight moves of this size (up or down) need an explanation.
JUMP_RATIO = 1.9


@dataclass(frozen=True)
class Finding:
    """A reason to hold a security back. ``key`` identifies the case across nights."""

    key: str
    security_id: int
    kind: str
    detail: str
    event_id: Optional[str] = None
    event_date: Optional[date] = None
    numerator: Optional[float] = None
    denominator: Optional[float] = None


def traded(bars: pd.DataFrame) -> pd.DataFrame:
    """Return the bars that contain trades, sorted by security and date."""
    return bars[(bars["volume"] > 0) & (bars["close"] > 0) & (bars["open"] > 0)].sort_values(["security_id", "date"], ignore_index=True)


def split_fits(ratio: float, before: float, after: float) -> bool:
    """
    Tell whether the price move from ``before`` to ``after`` agrees with a split.

    Args:
        ratio: New shares per old share (10 for 10:1, 0.1 for 1:10).
        before: Last close before the ex-date.
        after: First open from the ex-date.
    """
    expected, seen = math.log(ratio), math.log(before / after)
    if abs(expected) < math.log(MIN_CHECKABLE_RATIO):
        return True
    return abs(seen - expected) <= min(abs(expected) / 2, MAX_SPLIT_ERROR)


def check_splits(events: pd.DataFrame, bars: pd.DataFrame) -> tuple[pd.DataFrame, list[Finding]]:
    """
    Confirm splits with the raw prices around their ex-date.

    A split stays ``pending`` until the security has traded on or after its ex-date: until then it changes nothing.

    Args:
        events: Events table.
        bars: Raw bars, starting some sessions before the oldest open event.

    Returns:
        ``(events with new status, findings for the splits that do not fit)``.
    """
    out = events.copy()
    findings = []
    groups = _by_security(bars, out.loc[out["type"] == ev.SPLIT, "security_id"])
    open_splits = out[(out["type"] == ev.SPLIT) & out["status"].isin([ev.PENDING, ev.SUSPECT]) & out["decided_by"].isna()]
    for index, row in open_splits.iterrows():
        group = groups.get(row["security_id"])
        if group is None:
            continue
        later, earlier = group[group["date"] >= row["ex_date"]], group[group["date"] < row["ex_date"]]
        if later.empty:
            continue
        if earlier.empty:
            status, reason = ev.CONFIRMED, "no earlier price to check against"
        else:
            before, after = float(earlier["close"].iloc[-1]), float(later["open"].iloc[0])
            ratio = row["numerator"] / row["denominator"]
            fits = split_fits(ratio, before, after)
            status, reason = (ev.CONFIRMED if fits else ev.SUSPECT), f"close {before:g} before, open {after:g} after"
            if not fits:
                findings.append(Finding(f"split:{row['event_id']}", int(row["security_id"]), "split_does_not_fit",
                                        f"split {row['numerator']:g}:{row['denominator']:g} on {row['ex_date']}, but {reason}",
                                        row["event_id"], row["ex_date"], row["numerator"], row["denominator"]))
        out.loc[index, ["status", "reason"]] = [status, reason]
    return out, findings


def find_jumps(events: pd.DataFrame, bars: pd.DataFrame, since: date, ids: set[int]) -> list[Finding]:
    """
    Find overnight moves of almost two times or more without a split or spin-off.

    Args:
        events: Events table.
        bars: Raw bars, starting some sessions before ``since``.
        since: First day to look at.
        ids: Securities to check. Warrants and rights trade at fractions of a cent and double every day.
    """
    frame = traded(bars[bars["security_id"].isin(ids)])
    previous = frame.groupby("security_id")[["date", "close"]].shift(1)
    ratio = previous["close"] / frame["open"]
    big = (frame["date"] >= since) & (np.abs(np.log(ratio.astype(float))) >= math.log(JUMP_RATIO))
    explained = events[events["type"].isin([ev.SPLIT, ev.SPINOFF]) & ~events["status"].isin([ev.DUPLICATE, ev.REJECTED])]
    days: dict[int, list[date]] = {}
    for event in records(explained):
        days.setdefault(int(event["security_id"]), []).append(event["ex_date"])
    findings = []
    paired = frame.assign(before=previous["date"], before_close=previous["close"])
    for row in records(paired[big]):
        security_id, day, before = int(row["security_id"]), row["date"], row["before"]
        if any(before < ex <= day for ex in days.get(security_id, [])):
            continue
        findings.append(Finding(f"jump:{security_id}:{day}", security_id, "unexplained_jump",
                                f"close {row['before_close']:g} on {before}, open {row['open']:g} on {day}, no split known",
                                event_date=day))
    return findings


def check_spinoffs(events: pd.DataFrame, bars: pd.DataFrame, child_id: dict[str, int], today: date) -> tuple[pd.DataFrame, list[Finding]]:
    """
    Judge spin-offs and other distributions of securities.

    The value received (rate times the first open of the new security) is written to ``amount``; a confirmed event then
    works like a dividend of that size. Alpaca also lists payout rights and warrants here, which rarely move the price.

    ====================================================  ==========================================
    Case                                                  Result
    ====================================================  ==========================================
    value known, below ``SMALL_SPINOFF``                  confirmed with its value
    value unknown, parent opened about unchanged          confirmed without a value: changes nothing
    anything else                                         suspect, the parent is held for a decision
    parent has not traded since                           stays pending
    ====================================================  ==========================================

    Args:
        events: Events table.
        bars: Raw bars.
        child_id: Current ticker to security id.
        today: Newest session.
    """
    out = events.copy()
    findings = []
    rows = out[(out["type"] == ev.SPINOFF) & out["status"].isin([ev.PENDING, ev.SUSPECT]) & out["decided_by"].isna() & (out["ex_date"] <= today)]
    children = [child_id[symbol] for symbol in rows["child_symbol"] if symbol in child_id]
    groups = _by_security(bars, [*rows["security_id"], *children])
    for index, row in zip(rows.index, records(rows)):
        parent = groups.get(int(row["security_id"]))
        if parent is None or not (parent["date"] >= row["ex_date"]).any() or not (parent["date"] < row["ex_date"]).any():
            continue
        before = float(parent.loc[parent["date"] < row["ex_date"], "close"].iloc[-1])
        after = float(parent.loc[parent["date"] >= row["ex_date"], "open"].iloc[0])
        child = groups.get(child_id.get(row["child_symbol"], -1)) if row["child_symbol"] != row["symbol"] else None
        first = child[child["date"] >= row["ex_date"]] if child is not None else None
        amount = float(first["open"].iloc[0]) * row["rate"] if first is not None and not first.empty else None
        prices = f"close {before:g} before, open {after:g} after"
        if amount is not None and amount < SMALL_SPINOFF * before:
            status, reason = ev.CONFIRMED, f"small distribution, {prices}"
        elif amount is None and after >= before * (1 - HARMLESS_DROP):
            status, reason = ev.CONFIRMED, f"no visible effect, {prices}"
        else:
            status, reason = ev.SUSPECT, f"spin-off needs a decision, {prices}"
            worth = f"worth {amount:.4g} per share at the first open" if amount is not None else "value unknown, the new security has not traded here"
            findings.append(Finding(f"spinoff:{row['event_id']}", int(row["security_id"]), "spinoff",
                                    f"spin-off of {row['child_symbol']} on {row['ex_date']}, {row['rate']:g} per share, {worth}; {prices}",
                                    row["event_id"], row["ex_date"]))
        out.loc[index, ["status", "reason"]] = [status, reason]
        if amount is not None:
            out.loc[index, "amount"] = amount
    return out, findings


def coverage(bars: pd.DataFrame, day: date) -> dict[str, Any]:
    """
    Compare a session with the three before it.

    Returns:
        ``traded``: securities with trades; ``expected``: those that traded in each of the three sessions before;
        ``coverage``: share of them that traded again (1.0 without earlier sessions); ``complete``.
    """
    active = bars[bars["volume"] > 0]
    today = set(active.loc[active["date"] == day, "security_id"])
    earlier = sorted(d for d in set(bars["date"]) if d < day)[-3:]
    steady = [set(active.loc[active["date"] == d, "security_id"]) for d in earlier]
    expected = set.intersection(*steady) if len(steady) == 3 else set()
    share = len(expected & today) / len(expected) if expected else 1.0
    return {"traded": len(today), "expected": len(expected), "coverage": round(share, 5), "complete": bool(today) and share >= config.MIN_COVERAGE}


def _by_security(bars: pd.DataFrame, ids: Any) -> dict[int, pd.DataFrame]:
    frame = traded(bars[bars["security_id"].isin(ids)])
    return {int(str(key)): group for key, group in frame.groupby("security_id")}
