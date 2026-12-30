"""
Second source: Yahoo's daily bars, converted back to raw prices, stored and compared.

The stored copy also keeps daily history going if Alpaca's data ever has to be deleted.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.fmp_pipeline.adjust.yfinance_to_raw import extract_yfinance_splits, yfinance_to_raw
from src.data.market_store import config, schemas
from src.data.market_store.checks import MIN_CHECKABLE_RATIO, Finding, split_fits, traded
from src.data.market_store.events import DUPLICATE, REJECTED, SPLIT, same_split
from src.data.market_store.identity import yahoo_symbol
from src.data.market_store.store import empty, records, utc_now
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

#: ``(symbols, interval, start, end) -> {symbol: yfinance frame}``.
Fetch = Callable[[list[str], str, datetime, datetime], dict[str, pd.DataFrame]]
#: A split at Yahoo this many days from the case belongs to it.
NEAR_DAYS = 5
_RATE_LIMIT_WAITS_S = (60.0, 180.0)


@dataclass
class YahooData:
    """What Yahoo returned."""

    bars: pd.DataFrame = field(default_factory=lambda: empty(schemas.BARS))
    #: Columns ``security_id``, ``date``, ``numerator``, ``denominator``.
    splits: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["security_id", "date", "numerator", "denominator"]))
    asked: int = 0
    stopped: Optional[str] = None


def default_fetch() -> Fetch:
    """Return the production fetch."""
    from src.data.downloader.yahoo_data_downloader import YahooDataDownloader

    return YahooDataDownloader().get_unadjusted_history


def download(symbols: dict[int, str], start: date, end: date, fetch: Fetch, budget_s: float = config.YAHOO_TIME_BUDGET_S,
             sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> YahooData:
    """
    Download raw bars and splits.

    Args:
        symbols: Security id to Alpaca ticker.
        start: First day.
        end: Last day (inclusive).
        fetch: Yahoo access.
        budget_s: Stop after this time and work with what arrived.
        sleep: Sleep function.
        clock: Monotonic clock.
    """
    from yfinance.exceptions import YFRateLimitError

    data = YahooData()
    names = {yahoo_symbol(ticker): security_id for security_id, ticker in symbols.items()}
    wanted = list(names)
    began, waits = clock(), list(_RATE_LIMIT_WAITS_S)
    # Yahoo restates prices for splits up to today, so the request always runs to today.
    last = max(end, utc_now().date()) + timedelta(days=1)
    bars, splits, at = [], [], 0
    while at < len(wanted):
        if clock() - began > budget_s:
            data.stopped = f"time budget used after {at} of {len(wanted)} tickers"
            break
        try:
            frames = fetch(wanted[at:at + config.YAHOO_BATCH], "1d", datetime.combine(start, datetime.min.time()), datetime.combine(last, datetime.min.time()))
        except YFRateLimitError:
            if not waits:
                data.stopped = f"rate limited after {at} of {len(wanted)} tickers"
                break
            sleep(waits.pop(0))
            continue
        at += config.YAHOO_BATCH
        for name, frame in frames.items():
            events = extract_yfinance_splits(frame)
            bars.append(_raw_bars(names[name], frame, events))
            if not events.empty:
                splits.append(events.assign(security_id=names[name], date=events["date"].dt.date))
    data.asked = min(at, len(wanted))
    if data.stopped is None and len(bars) < config.MIN_YAHOO_ANSWERS * len(wanted):
        data.stopped = f"only {len(bars)} of {len(wanted)} tickers answered"
    if data.stopped:
        _logger.warning("Yahoo cross-check incomplete: %s", data.stopped)
    if bars:
        frame = pd.concat(bars, ignore_index=True)
        data.bars = frame[frame["date"] <= end].reset_index(drop=True)
    if splits:
        data.splits = pd.concat(splits, ignore_index=True)
    return data


def _raw_bars(security_id: int, frame: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    raw = yfinance_to_raw(frame, splits)
    index = pd.DatetimeIndex(raw.index)
    raw["date"] = (index.tz_localize(None) if index.tz is not None else index).date
    raw = raw[raw["close"].notna()].drop_duplicates("date", keep="last")
    flags = np.where(raw["volume"].fillna(0) > 0, 0, config.FLAG_NO_TRADES)
    return raw.assign(security_id=security_id, vwap=np.nan, trade_count=np.nan, source=config.SOURCE_YAHOO, flags=flags,
                      ingested_at=utc_now())[schemas.BARS.names]


def align(yahoo: pd.DataFrame, bars: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """
    Correct Yahoo's bars where its split list and its prices disagree.

    Yahoo sometimes lists a split before it restates the older prices, or restates them on the evening before the
    ex-date. Undoing the listed splits then leaves the older prices wrong by exactly the split ratio.

    Args:
        yahoo: Yahoo's bars after ``_raw_bars``.
        bars: Raw Alpaca bars.
        splits: Known splits: ``security_id``, ``ex_date``, ``numerator``, ``denominator``.

    Returns:
        The bars; only securities that are off by the ratio of one of their splits are changed.
    """
    splits = splits[splits["security_id"].isin(yahoo["security_id"])].sort_values("ex_date", ascending=False)
    if splits.empty:
        return yahoo
    out = yahoo.reset_index(drop=True)
    groups: dict[Any, pd.DataFrame] = dict(iter(bars[bars["security_id"].isin(splits["security_id"])].groupby("security_id")))
    for split in records(splits):
        ours = groups.get(split["security_id"])
        older = out[(out["security_id"] == split["security_id"]) & (out["date"] < split["ex_date"])]
        if ours is None or older.empty:
            continue
        paired = _paired(ours, older).sort_values("date").tail(config.COMPARE_SESSIONS)
        if paired.empty:
            continue
        factor = float((paired["close_yahoo"] / paired["close"]).median())
        ratio = float(split["numerator"]) / float(split["denominator"])
        exact = next((r for r in (ratio, 1 / ratio) if abs(r - 1) > 2 * config.PRICE_TOLERANCE and abs(factor / r - 1) <= config.PRICE_TOLERANCE), None)
        if exact is not None:
            out.loc[older.index, ["open", "high", "low", "close"]] /= exact
            out.loc[older.index, "volume"] *= exact
    return out


def _same(paired: pd.DataFrame, tolerance: float = config.PRICE_TOLERANCE) -> pd.Series:
    difference = (paired["close_yahoo"] - paired["close"]).abs()
    return (difference <= tolerance * paired["close"]) | (difference <= config.CENT_ROUNDING)


def days_in_doubt(bars: pd.DataFrame, yahoo: pd.DataFrame) -> dict[date, dict[str, int]]:
    """
    Count the different closes of each day; many on one day mean that a source has a faulty day.

    Args:
        bars: Raw Alpaca bars.
        yahoo: Yahoo's aligned bars.

    Returns:
        ``{day: {"compared", "different"}}`` for the days with unusually many.
    """
    both = _paired(bars, yahoo)
    both["different"] = ~_same(both, config.DAY_TOLERANCE)
    out = {}
    for day, group in both.groupby("date"):
        different = int(group["different"].sum())
        if different >= max(config.MIN_DIFFERENT, config.MAX_DIFFERENT_SHARE * len(group)):
            out[date.fromisoformat(str(day))] = {"compared": len(group), "different": different}
    return out


def replace_closes(known: pd.DataFrame, bars: pd.DataFrame, yahoo: pd.DataFrame, days: set[date]) -> pd.DataFrame:
    """
    Choose Yahoo's close for the securities that differ on Alpaca's faulty days.

    Differences above ``SINGLE_DAY_TOLERANCE`` are not a missing closing trade; they stay a case for ``compare``.

    Args:
        known: Closes chosen in earlier runs. Rows of securities compared again are decided anew, so a later
            correction by Alpaca takes effect; the others stay.
        bars: Raw Alpaca bars.
        yahoo: Yahoo's aligned bars.
        days: The faulty days.

    Returns:
        The new table.
    """
    both = _paired(bars[bars["date"].isin(days)], yahoo)
    chosen = both[~_same(both, config.DAY_TOLERANCE) & _same(both, config.SINGLE_DAY_TOLERANCE)]
    chosen = chosen.rename(columns={"close": "close_alpaca"}).assign(decided_at=utc_now())[schemas.CLOSES.names]
    again = known[["security_id", "date"]].merge(both[["security_id", "date"]].assign(compared=True), on=["security_id", "date"], how="left")
    kept = known[again["compared"].isna().to_numpy()]
    parts = [part for part in (kept, chosen) if not part.empty]
    return pd.concat(parts, ignore_index=True) if parts else empty(schemas.CLOSES)


def compare(bars: pd.DataFrame, yahoo: YahooData, session: date) -> tuple[list[Finding], set[str]]:
    """
    Compare the closes of the newest sessions.

    A security is doubtful if the newest close differs widely, or if most of the last sessions differ a little.

    Args:
        bars: Raw Alpaca bars.
        yahoo: Yahoo's data.
        session: Session to compare.

    Returns:
        ``(findings, keys that are in order)``. A security Yahoo has no bar for is in neither.
    """
    recent = sorted(day for day in bars["date"].unique() if day <= session)[-config.COMPARE_SESSIONS:]
    both = _paired(bars[bars["date"].isin(recent)], yahoo.bars)
    usually = _same(both).groupby(both["security_id"]).mean() >= 0.5
    newest = both[both["date"] == session]
    newest = newest.assign(same=_same(newest, config.SINGLE_DAY_TOLERANCE) & newest["security_id"].map(usually).astype(bool))
    findings, fine = [], set()
    for row in records(newest):
        key = f"price:{row['security_id']}"
        if row["same"]:
            fine.add(key)
        else:
            findings.append(Finding(key, int(row["security_id"]), "price_mismatch",
                                    f"close {row['close']:g} at Alpaca, {row['close_yahoo']:g} at Yahoo on {session}", event_date=session))
    return findings, fine


def _paired(bars: pd.DataFrame, yahoo: pd.DataFrame) -> pd.DataFrame:
    left = bars.loc[bars["volume"] > 0, ["security_id", "date", "close"]]
    right = yahoo.loc[yahoo["volume"] > 0, ["security_id", "date", "close"]]
    return left.merge(right, on=["security_id", "date"], suffixes=("", "_yahoo"))


@dataclass
class Settlement:
    """What the second source decided."""

    still_open: list[Finding] = field(default_factory=list)
    settled: set[str] = field(default_factory=set)
    #: Splits only Yahoo knows that fit the raw prices.
    new_splits: list[Finding] = field(default_factory=list)
    #: Event ids of announced splits that neither the prices nor Yahoo show.
    not_happened: dict[str, str] = field(default_factory=dict)


def settle(findings: list[Finding], bars: pd.DataFrame, yahoo: YahooData, events: pd.DataFrame) -> Settlement:
    """
    Ask the second source about unexplained jumps and splits that do not fit.

    ====================================  ==============================================================
    Yahoo                                 Result
    ====================================  ==============================================================
    a split we know already               does not explain a jump on another day; ignored for jumps
    a split on the day of the jump, fits  added as a confirmed split
    a split that does not fit             stays open, the split becomes the proposal
    no split, same closes on both sides   jump: a real move. Announced split: it did not take place then
    no data, or other closes              stays open
    ====================================  ==============================================================

    Args:
        findings: Findings of the kinds ``unexplained_jump`` and ``split_does_not_fit``.
        bars: Raw Alpaca bars.
        yahoo: Yahoo's data.
        events: Events table.
    """
    out = Settlement()
    active = events[(events["type"] == SPLIT) & ~events["status"].isin([REJECTED, DUPLICATE])]
    known: dict[int, list[dict[str, Any]]] = {}
    for event in records(active[active["security_id"].notna()]):
        known.setdefault(int(event["security_id"]), []).append(event)
    paired = _paired(bars, yahoo.bars)
    paired["same"] = _same(paired)
    ids = {finding.security_id for finding in findings}
    groups: dict[Any, pd.DataFrame] = dict(iter(paired[paired["security_id"].isin(ids)].groupby("security_id")))
    prices: dict[Any, pd.DataFrame] = dict(iter(traded(bars[bars["security_id"].isin(ids)]).groupby("security_id")))
    splits: dict[int, list[dict[str, Any]]] = {}
    for split in records(yahoo.splits):
        splits.setdefault(int(split["security_id"]), []).append(split)
    for finding in findings:
        day = finding.event_date
        assert day is not None
        near = sorted((s for s in splits.get(finding.security_id, []) if abs((s["date"] - day).days) <= NEAR_DAYS), key=lambda s: abs((s["date"] - day).days))
        if finding.kind == "unexplained_jump":
            near = [s for s in near if not any(same_split(float(s["numerator"]) / float(s["denominator"]), s["date"], event)
                                               for event in known.get(finding.security_id, []))]
        if near:
            _judge_yahoo_split(finding, near[0], prices[finding.security_id], out)
            continue
        group = groups.get(finding.security_id)
        before = group[group["date"] < day].tail(1) if group is not None else empty(schemas.BARS)
        after = group[group["date"] >= day].head(1) if group is not None else before
        if len(before) and len(after) and before["same"].all() and after["same"].all():
            out.settled.add(finding.key)
            if finding.event_id is not None:
                out.not_happened[finding.event_id] = f"not visible in the prices and unknown to Yahoo; {finding.detail}"
            continue
        out.still_open.append(finding)
    return out


def _judge_yahoo_split(finding: Finding, split: dict[str, Any], bars: pd.DataFrame, out: Settlement) -> None:
    ratio = float(split["numerator"]) / float(split["denominator"])
    proposal = replace(finding, detail=f"{finding.detail}; Yahoo reports a split {ratio:g}:1 on {split['date']}", event_date=split["date"],
                       numerator=float(split["numerator"]), denominator=float(split["denominator"]))
    before, after = bars[bars["date"] < split["date"]], bars[bars["date"] >= split["date"]]
    checkable = max(ratio, 1 / ratio) >= MIN_CHECKABLE_RATIO and len(before) and len(after) and after["date"].iloc[0] == finding.event_date
    if finding.kind == "unexplained_jump" and checkable and split_fits(ratio, float(before["close"].iloc[-1]), float(after["open"].iloc[0])):
        out.new_splits.append(proposal)
        out.settled.add(finding.key)
    else:
        out.still_open.append(proposal)
