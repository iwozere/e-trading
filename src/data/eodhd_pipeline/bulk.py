"""
Whole-exchange trading days: bring a downloaded store up to date without downloading every security again.

``fetch_bulk`` saves one file per exchange and weekday, ``raw/bulk/<exchange>/<YYYY-MM-DD>.json.gz``, holding that
day's bars, splits and dividends of every code on the exchange (3 × ``BULK_CALLS`` calls). Days already saved are
skipped, so the command can run again later to add the newest days. ``security_frames`` merges them into a
security's history at build time:

- bars dated after the last bar of the security's own history are appended; their volume is as traded on the day
  and their ``closeadj_vendor`` is left empty (EODHD's adjusted close of a bulk day is not on the same basis as the
  history's, which was adjusted on its download day);
- splits and dividends on or after the history's download day are added unless the history already has that date.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.eodhd_pipeline import config
from src.data.eodhd_pipeline.client import EodhdClient, PlanRestricted, QuotaExhausted
from src.data.eodhd_pipeline.convert import BAR_COLUMNS, bars_frame, dividends_frame, splits_frame
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

#: Payload key -> ``type`` parameter of the bulk request.
BULK_KINDS = {"eod": None, "splits": "splits", "dividends": "dividends"}
CALLS_PER_DAY = len(BULK_KINDS) * config.BULK_CALLS

BulkRows = dict[str, list[dict[str, Any]]]


@dataclass
class BulkSummary:
    """What one bulk run did."""

    fetched: list[date] = field(default_factory=list)
    skipped: int = 0
    calls: int = 0
    stop_reason: Optional[str] = None


def bulk_path(data_root: Path, exchange: str, day: date) -> Path:
    """Return the file of one exchange day."""
    return data_root / config.BULK_DIR / exchange / f"{day.isoformat()}.json.gz"


def weekdays(start: date, end: date) -> list[date]:
    """Monday-to-Friday days from ``start`` to ``end`` inclusive (holidays are fetched and come back nearly empty)."""
    days, day = [], start
    while day <= end:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def fetch_bulk(client: EodhdClient, data_root: Path, exchange: str, start: date, end: date, force: bool = False,
               max_calls: Optional[int] = None, reserve: int = config.DAILY_RESERVE) -> BulkSummary:
    """
    Save the bars, splits and dividends of every weekday from ``start`` to ``end`` of one exchange.

    Args:
        client: EODHD client.
        data_root: Data root.
        exchange: EODHD exchange code.
        start: First day.
        end: Last day (a day still trading is incomplete: use yesterday at the latest).
        force: Fetch days already saved again.
        max_calls: Spend at most this many calls.
        reserve: Calls of the daily quota left unused (at most a tenth of the calls left).

    Returns:
        The run summary; ``stop_reason`` is ``budget``, ``quota`` or ``plan_limited`` when it ended early.
    """
    summary = BulkSummary()
    days = weekdays(start, end)
    todo = [day for day in days if force or not bulk_path(data_root, exchange, day).exists()]
    summary.skipped = len(days) - len(todo)
    budget = max_calls
    left = client.calls_left()
    if left is not None:
        usable = max(left - min(reserve, left // 10), 0)
        budget = min(budget, usable) if budget is not None else usable
    start_calls = client.calls
    for day in todo:
        if budget is not None and budget - (client.calls - start_calls) < CALLS_PER_DAY:
            summary.stop_reason = "budget"
            break
        try:
            payload: dict[str, Any] = {kind: client.bulk_day(exchange, day, param) for kind, param in BULK_KINDS.items()}
        except QuotaExhausted:
            summary.stop_reason = "quota"
            break
        except PlanRestricted:
            summary.stop_reason = "plan_limited"
            break
        payload.update(date=day.isoformat(), exchange=exchange, fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        _write(bulk_path(data_root, exchange, day), payload)
        summary.fetched.append(day)
    summary.calls = client.calls - start_calls
    _logger.info("Bulk %s: %d days fetched, %d already saved, %d calls; stop: %s", exchange, len(summary.fetched), summary.skipped,
                 summary.calls, summary.stop_reason or "complete")
    return summary


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    tmp.replace(path)


def saved_days(data_root: Path, exchange: str) -> list[date]:
    """Days saved for an exchange, ascending."""
    folder = data_root / config.BULK_DIR / exchange
    return sorted(date.fromisoformat(path.name.split(".")[0]) for path in folder.glob("*.json.gz")) if folder.exists() else []


def load_bulk(data_root: Path, exchange: str) -> dict[str, BulkRows]:
    """
    Read every saved day of an exchange, grouped by code.

    Returns:
        ``{code: {"eod": [...], "splits": [...], "dividends": [...]}}``.
    """
    out: dict[str, BulkRows] = {}
    for day in saved_days(data_root, exchange):
        with gzip.open(bulk_path(data_root, exchange, day), "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        for kind in BULK_KINDS:
            for row in payload.get(kind) or []:
                code = row.get("code")
                if code:
                    out.setdefault(str(code), {key: [] for key in BULK_KINDS})[kind].append(row)
    return out


def _day(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def security_frames(payload: dict[str, Any], bulk: Optional[BulkRows], currency: str = "USD",
                    volume_split_adjusted: bool = config.VOLUME_SPLIT_ADJUSTED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Bars, splits and dividends of one security: its downloaded history plus the bulk days after it.

    Args:
        payload: Raw history file (``read_history``).
        bulk: The security's bulk rows (``load_bulk`` entry), or None.
        currency: Price currency; dividends in another currency are dropped.
        volume_split_adjusted: The history's volume is split-adjusted as of its download day.

    Returns:
        ``(bars, splits, dividends)`` as ``bars_frame``, ``splits_frame`` and ``dividends_frame`` return them.
    """
    fetched = _day(payload.get("fetched_at"))
    history_splits = splits_frame(payload.get("splits") or [])
    bulk = bulk or {}

    def after_fetch(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [row for row in rows if fetched is not None and (_day(row.get("date")) or date.min) >= fetched]

    new_splits = splits_frame(after_fetch(bulk.get("splits", [])))
    new_splits = new_splits[~new_splits["date"].isin(set(history_splits["date"]))]
    splits = pd.concat([history_splits, new_splits], ignore_index=True) if not new_splits.empty else history_splits
    splits = splits.sort_values("date").reset_index(drop=True)

    # the history's volume knows only the splits up to its download day
    known = splits[splits["date"] <= fetched] if fetched is not None else splits
    bars = bars_frame(payload.get("eod") or [], known, volume_split_adjusted)
    last = bars["date"].iloc[-1] if len(bars) else None
    new_bars = [row for row in bulk.get("eod", []) if last is not None and (_day(row.get("date")) or date.min) > last]
    if new_bars:
        extra = bars_frame(new_bars, splits_frame([]), volume_split_adjusted=False)
        extra["closeadj_vendor"] = np.nan
        bars = pd.concat([bars, extra], ignore_index=True)[BAR_COLUMNS].sort_values("date").reset_index(drop=True)

    dividends = dividends_frame(payload.get("dividends") or [], known, currency)
    bulk_dividends = [{**row, "value": row.get("dividend")} for row in after_fetch(bulk.get("dividends", []))]
    new_dividends = dividends_frame(bulk_dividends, splits_frame([]), currency)  # amounts of the day are as paid
    new_dividends = new_dividends[~new_dividends["date"].isin(set(dividends["date"]))]
    if not new_dividends.empty:
        dividends = pd.concat([dividends, new_dividends], ignore_index=True).sort_values("date").reset_index(drop=True)
    return bars, splits, dividends
