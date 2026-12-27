"""
Event bench — earnings-call text-change features ("Lazy Prices" style, no LLM).

Cohen, Malloy & Nguyen (2020) found that firms whose 10-K/10-Q text changes a lot from the previous filing
underperform. The same question for earnings calls: is a call that reads unlike the previous one news the price
has not absorbed yet?

Per call (vintage ``events/earnings_call_transcripts``):

- ``sim_prev``: cosine similarity of the hashed bag of words with the company's previous call (40–200 days earlier);
- ``sim_yoy``: the same against the call about a year earlier (300–430 days), which removes seasonal wording;
- ``dsim``: ``sim_prev`` minus the mean of the company's previous four ``sim_prev`` (change against its own habit);
- ``n_words``.

Speaker labels are stripped, English stop words dropped, tokens are alphabetic words of at least three letters.
Features are computed once per vintage and cached; the join to bench events and the point-in-time quintiles are
cheap and done per report.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer

from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

TRANSCRIPTS_TABLE = Path("events") / "earnings_call_transcripts.parquet"
FEATURE_COLUMNS = ["security_id", "date", "n_words", "sim_prev", "prev_gap_days", "sim_yoy", "dsim"]
_SPEAKER = re.compile(r"^[^:\n]{1,80}:\s*", flags=re.MULTILINE)


@dataclass(frozen=True)
class TranscriptParams:
    """Text-change feature settings."""

    n_features: int = 2 ** 18
    min_words: int = 500                 # shorter "transcripts" are stubs; no features
    prev_min_days: int = 40
    prev_max_days: int = 200
    yoy_min_days: int = 300
    yoy_max_days: int = 430
    habit_calls: int = 4                 # dsim baseline: mean sim_prev of this many previous calls
    start_year: int = 2010               # calls before this year are not read
    match_before_days: int = 1           # a call matches a report dated up to this many days later
    match_after_days: int = 3            # ... or this many days earlier (and must be on or before the signal date)
    quantile_lookback_quarters: int = 4  # quintile cutoffs come from calls of this many preceding quarters


def _vectorizer(params: TranscriptParams) -> HashingVectorizer:
    return HashingVectorizer(n_features=params.n_features, stop_words="english", alternate_sign=False, norm="l2",
                             lowercase=True, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")


def clean_text(text: str) -> str:
    """Drop speaker labels (``Operator:``, ``Jane Doe:``) at line starts."""
    return _SPEAKER.sub("", text or "")


def security_features(group: pd.DataFrame, params: TranscriptParams) -> List[Dict[str, Any]]:
    """
    Text-change features of one company's calls.

    Args:
        group: Rows of one security with ``date`` and ``content``.
        params: Settings.

    Returns:
        One dict per call (``FEATURE_COLUMNS``), calls shorter than ``min_words`` left out.
    """
    frame = group.assign(date=pd.to_datetime(group["date"]))
    frame = frame.assign(n_words=frame["content"].fillna("").str.count(r"\S+"))
    frame = frame[frame["n_words"] >= params.min_words]
    frame = frame.sort_values(["date", "n_words"]).drop_duplicates("date", keep="last").reset_index(drop=True)
    if frame.empty:
        return []
    matrix = _vectorizer(params).transform([clean_text(t) for t in frame["content"]])
    dates = frame["date"].to_numpy(dtype="datetime64[D]")
    sid = int(frame["security_id"].iloc[0])
    rows: List[Dict[str, Any]] = []
    history: List[float] = []
    for i in range(len(frame)):
        gaps = (dates[i] - dates[:i]).astype(int)
        prev = _latest(gaps, params.prev_min_days, params.prev_max_days)
        yoy = _latest(gaps, params.yoy_min_days, params.yoy_max_days)
        sim_prev = _cosine(matrix, i, prev)
        recent = history[-params.habit_calls:]
        rows.append({
            "security_id": sid,
            "date": frame["date"].iloc[i],
            "n_words": int(frame["n_words"].iloc[i]),
            "sim_prev": sim_prev,
            "prev_gap_days": float(gaps[prev]) if prev is not None else np.nan,
            "sim_yoy": _cosine(matrix, i, yoy),
            "dsim": sim_prev - float(np.mean(recent)) if np.isfinite(sim_prev) and len(recent) == params.habit_calls else np.nan,
        })
        if np.isfinite(sim_prev):
            history.append(sim_prev)
    return rows


def _latest(gaps: np.ndarray, low: int, high: int) -> Optional[int]:
    """Index of the most recent earlier call whose distance in days is within ``[low, high]``."""
    hits = np.flatnonzero((gaps >= low) & (gaps <= high))
    return int(hits[-1]) if len(hits) else None


def _cosine(matrix: Any, i: int, j: Optional[int]) -> float:
    if j is None:
        return np.nan
    return float(matrix[i].multiply(matrix[j]).sum())


def _feature_chunk(groups: List[pd.DataFrame], params: TranscriptParams) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for group in groups:
        out.extend(security_features(group, params))
    return out


def _security_groups(path: Path, params: TranscriptParams, batch_rows: int) -> Iterator[List[pd.DataFrame]]:
    """Complete per-security groups from a file sorted by ``security_id``, about ``batch_rows`` rows at a time."""
    reader = pq.ParquetFile(path)
    pending = pd.DataFrame()
    for batch in reader.iter_batches(batch_size=batch_rows, columns=["security_id", "date", "content"]):
        frame = batch.to_pandas()
        frame = frame[pd.to_datetime(frame["date"]).dt.year >= params.start_year]
        pending = pd.concat([pending, frame], ignore_index=True) if not pending.empty else frame
        if pending.empty:
            continue
        last = pending["security_id"].iloc[-1]
        complete = pending[pending["security_id"] != last]
        pending = pending[pending["security_id"] == last]
        if not complete.empty:
            yield [g for _, g in complete.groupby("security_id", sort=False)]
    if not pending.empty:
        yield [g for _, g in pending.groupby("security_id", sort=False)]


def compute_features(vintage_dir: Path, params: TranscriptParams = TranscriptParams(), workers: Optional[int] = None,
                     batch_rows: int = 2000) -> pd.DataFrame:
    """
    Text-change features of every call in the vintage.

    The file is streamed in batches; complete security groups go to a process pool (at most ``2 × workers`` chunks
    in flight, so memory stays bounded).

    Args:
        vintage_dir: Vintage directory (``FmpStore.dir``).
        params: Settings.
        workers: Processes (default ``cpu_count − 1``).
        batch_rows: Rows read per batch.

    Returns:
        Frame with ``FEATURE_COLUMNS``.
    """
    path = vintage_dir / TRANSCRIPTS_TABLE
    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        in_flight: List[Future] = []
        for i, groups in enumerate(_security_groups(path, params, batch_rows), 1):
            in_flight.append(pool.submit(_feature_chunk, groups, params))
            while len(in_flight) >= 2 * n_workers:
                rows.extend(in_flight.pop(0).result())
            if i % 20 == 0:
                _logger.info("Transcript features: %d batches submitted, %d calls done", i, len(rows))
        for future in in_flight:
            rows.extend(future.result())
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def match_calls(events: pd.DataFrame, features: pd.DataFrame, params: TranscriptParams = TranscriptParams()) -> pd.DataFrame:
    """
    Attach to each event the call held around its report.

    A call matches when it is dated from ``match_before_days`` before to ``match_after_days`` after the report date
    and no later than the signal date (the decision close); the closest one wins.

    Args:
        events: Bench rows with ``security_id``, ``report_date``, ``signal_date``.
        features: ``compute_features`` output.
        params: Settings.

    Returns:
        Copy of ``events`` with the feature columns (NaN when no call matched) and ``call_date``.
    """
    out = events.copy()
    out["_row"] = np.arange(len(out))
    calls = features.rename(columns={"date": "call_date"})
    pairs = out[["_row", "security_id", "report_date", "signal_date"]].merge(calls, on="security_id")
    report = pd.to_datetime(pairs["report_date"])
    call = pd.to_datetime(pairs["call_date"])
    lag = (call - report).dt.days
    ok = (lag >= -params.match_before_days) & (lag <= params.match_after_days) & (call <= pd.to_datetime(pairs["signal_date"]))
    pairs = pairs[ok].assign(_dist=lag[ok].abs()).sort_values(["_row", "_dist"]).drop_duplicates("_row")
    keep = ["call_date"] + [c for c in FEATURE_COLUMNS if c not in ("security_id", "date")]
    out = out.merge(pairs[["_row"] + keep], on="_row", how="left").drop(columns=["_row"])
    return out


def trailing_quintiles(history: pd.DataFrame, column: str, event_dates: pd.Series, event_values: pd.Series,
                       lookback_quarters: int) -> pd.Series:
    """
    Point-in-time quintile (1 = lowest) of event values.

    Cutoffs for a calendar quarter come from every call in ``history`` dated in the ``lookback_quarters`` quarters
    before it, so an event is never ranked against calls held after it.

    Args:
        history: ``compute_features`` output (``date`` and ``column``).
        column: Feature to rank.
        event_dates: Date of each event's call.
        event_values: The event's value of ``column`` (same index as ``event_dates``).
        lookback_quarters: Quarters of history for the cutoffs.

    Returns:
        Quintile per event (float, NaN when the value or the history is missing).
    """
    hist = history[["date", column]].dropna()
    hist_q = pd.PeriodIndex(pd.to_datetime(hist["date"]), freq="Q")
    event_q = pd.PeriodIndex(pd.to_datetime(event_dates), freq="Q")
    out = pd.Series(np.nan, index=event_values.index)
    for quarter in event_q.dropna().unique():
        window = hist[(hist_q >= quarter - lookback_quarters) & (hist_q < quarter)][column].to_numpy()
        if len(window) < 100:
            continue
        cuts = np.quantile(window, [0.2, 0.4, 0.6, 0.8])
        mask = (event_q == quarter) & event_values.notna().to_numpy()
        out[mask] = np.searchsorted(cuts, event_values[mask].to_numpy(), side="right") + 1.0
    return out


def add_quintiles(events: pd.DataFrame, features: pd.DataFrame, params: TranscriptParams = TranscriptParams()) -> pd.DataFrame:
    """
    Add ``q_<feature>`` columns (point-in-time quintiles) for ``sim_prev``, ``sim_yoy`` and ``dsim``.

    Args:
        events: ``match_calls`` output.
        features: ``compute_features`` output.
        params: Settings.

    Returns:
        Copy with the quintile columns.
    """
    out = events.copy()
    for column in ("sim_prev", "sim_yoy", "dsim"):
        out[f"q_{column}"] = trailing_quintiles(features, column, out["call_date"], out[column],
                                                params.quantile_lookback_quarters)
    return out
