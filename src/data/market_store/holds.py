"""
Doubtful securities: opened by a finding, closed by the job when the doubt is gone, or decided by a person.

``open`` and ``excluded`` securities must be left out of pipeline results.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from src.data.market_store import config, schemas
from src.data.market_store import events as ev
from src.data.market_store.checks import Finding
from src.data.market_store.store import records, utc_now

OPEN, CLEARED, ACCEPTED, REJECTED, EXCLUDED = "open", "cleared", "accepted", "rejected", "excluded"
#: Doubts about a price rather than an event: they may come back after a decision.
PRICE_KINDS = ("price_mismatch", "base_mismatch")
DECISION_VALID_DAYS = 30


def held_ids(holds: pd.DataFrame) -> set[int]:
    """Return the securities to leave out."""
    return {int(i) for i in holds.loc[holds["status"].isin([OPEN, EXCLUDED]), "security_id"].tolist()}


def update(holds: pd.DataFrame, findings: Iterable[Finding], cleared: Iterable[str], session: date, ticker: dict[int, str]) -> pd.DataFrame:
    """
    Apply one night's findings.

    Args:
        holds: Holds table.
        findings: Doubts seen tonight.
        cleared: Keys that were checked tonight and are in order.
        session: Newest session.
        ticker: Security id to current ticker.

    Returns:
        The new table. A key a person has decided is not opened again; price doubts return after 30 days.
    """
    rows: list[dict[str, Any]] = records(holds)
    by_key = {row["key"]: row for row in rows}
    seen = {finding.key: finding for finding in findings}
    for key in set(cleared) - set(seen):
        row = by_key.get(key)
        if row is not None and row["status"] == OPEN:
            row.update(status=CLEARED, closed_at=utc_now(), closed_by="job")
    next_id = max([0, *(int(row["hold_id"]) for row in rows)]) + 1
    for finding in seen.values():
        row = by_key.get(finding.key)
        if row is not None and row["status"] == OPEN:
            row["nights"] += int(session > row["last_session"])
            row.update(last_session=session, detail=finding.detail, numerator=finding.numerator, denominator=finding.denominator)
            continue
        if row is not None and _decided(row, finding):
            continue
        rows.append({"hold_id": next_id, "key": finding.key, "security_id": finding.security_id, "symbol": ticker.get(finding.security_id, "?"),
                     "kind": finding.kind, "detail": finding.detail, "event_id": finding.event_id, "event_date": finding.event_date,
                     "numerator": finding.numerator, "denominator": finding.denominator, "opened_session": session, "last_session": session,
                     "nights": 1, "status": OPEN, "alerted_at": None, "closed_at": None, "closed_by": None})
        next_id += 1
    return pd.DataFrame(rows, columns=schemas.HOLDS.names)


def _decided(row: dict[str, Any], finding: Finding) -> bool:
    if row["status"] == EXCLUDED:
        return True
    if row["status"] not in (ACCEPTED, REJECTED):
        return False
    return finding.kind not in PRICE_KINDS or utc_now() - row["closed_at"] < timedelta(days=DECISION_VALID_DAYS)


def due_for_alert(holds: pd.DataFrame, positions: set[str], now: datetime) -> pd.DataFrame:
    """
    Return the open holds to report tonight.

    Args:
        holds: Holds table.
        positions: Tickers with an open position: reported on the first night.
        now: Current time.
    """
    rows = holds[holds["status"] == OPEN]
    never = rows["alerted_at"].isna()
    urgent = rows["symbol"].isin(positions)
    repeat = pd.to_datetime(rows["alerted_at"], utc=True) <= now - timedelta(days=config.ALERT_REPEAT_DAYS)
    return rows[(never & (urgent | (rows["nights"] >= config.ALERT_AFTER_NIGHTS))) | repeat]


def decide(holds: pd.DataFrame, events: pd.DataFrame, hold_id: int, accept: bool, who: str) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Settle a hold by hand.

    ======================  ==========================================  =====================================
    Case                    accept                                      reject
    ======================  ==========================================  =====================================
    split, spin-off         the event is real and changes prices        the event is wrong and is ignored
    price jump              a split happened (needs a proposed ratio)   the price really moved, no split
    price doubt             prices are fine, use the security again     keep the security out permanently
    ======================  ==========================================  =====================================

    Returns:
        ``(holds, events, what was done)``.

    Raises:
        ValueError: Unknown or closed hold, or nothing to accept.
    """
    match = holds.index[(holds["hold_id"] == hold_id) & holds["status"].isin([OPEN, EXCLUDED])]
    if len(match) == 0:
        raise ValueError(f"there is no open hold {hold_id}")
    index = match[0]
    row = records(holds.loc[[index]])[0]
    holds, events = holds.astype({"status": object, "closed_by": object}), events.copy()
    status, done = (ACCEPTED, "accepted") if accept else (REJECTED, "rejected")
    if row["kind"] in PRICE_KINDS:
        status, done = (ACCEPTED, "prices accepted") if accept else (EXCLUDED, "kept out permanently")
    elif row["event_id"] is not None:
        at = events.index[events["event_id"] == row["event_id"]]
        if len(at) == 0:
            raise ValueError(f"event {row['event_id']} is not in the store")
        if accept and row["kind"] == "spinoff" and events.loc[at, "amount"].isna().any():
            raise ValueError("the value of the spin-off is not known yet; wait until the new company has traded, or reject")
        events.loc[at, ["status", "reason", "decided_by"]] = [ev.CONFIRMED if accept else ev.REJECTED, f"decided by hand: {row['detail']}", who]
    elif accept:
        if row["numerator"] is None:
            raise ValueError("no source proposes a split ratio, so there is nothing to accept")
        split = ev.yahoo_split(row["key"], row["security_id"], row["symbol"], row["event_date"], row["numerator"], row["denominator"],
                               f"decided by hand: {row['detail']}", who)
        events = pd.concat([events, split], ignore_index=True)
        done = f"split {row['numerator']:g}:{row['denominator']:g} added"
    holds.loc[index, "status"] = status
    holds.loc[index, "closed_at"] = pd.Timestamp(utc_now())
    holds.loc[index, "closed_by"] = who
    return holds, events, f"{row['symbol']}: {done}"
