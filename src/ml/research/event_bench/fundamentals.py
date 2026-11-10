"""
Event bench — earnings dates and the point-in-time RESHE filter (book ch. 12).

Earnings dates come from the vintage's ``events/earnings`` table. Before ~2021 a large share of its rows carry the
fiscal period-end date instead of the announcement date; those rows (date equal to a statement period end of the same
security), weekend dates, rows without a reported EPS and repeats within ``dedupe_days`` are dropped.

RESHE uses balance sheets whose ``filing_date`` is on or before the decision date, so a quarter only counts once its
10-Q/10-K is public.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.ml.research.event_bench.config import ResheParams

EARNINGS_TABLE = Path("events") / "earnings.parquet"
BALANCE_TABLE = Path("fundamentals") / "balance_sheet.parquet"
QUARTERS = ("Q1", "Q2", "Q3", "Q4")


@dataclass(frozen=True)
class Reshe:
    """RESHE result as of one date."""

    annual: bool
    quarterly: bool
    re_yoy: float
    re_qoq: float
    fresh_quarter: bool

    @property
    def passed(self) -> bool:
        """Both the annual and the quarterly conditions hold (the book's filter)."""
        return self.annual and self.quarterly


NO_RESHE = Reshe(annual=False, quarterly=False, re_yoy=float("nan"), re_qoq=float("nan"), fresh_quarter=False)


def load_balance_sheets(vintage_dir: Path, security_ids: Optional[Iterable[int]] = None) -> Dict[int, pd.DataFrame]:
    """
    Retained earnings and shareholders' equity per security, with filing dates.

    Args:
        vintage_dir: ``<data_root>/vintages/<id>``.
        security_ids: Restrict to these securities (None: all).

    Returns:
        ``{security_id: frame}`` with ``date, period, filing_date, re, she`` sorted by ``date``; rows without a filing
        date or retained earnings are dropped.
    """
    columns = ["security_id", "date", "period", "filing_date", "retainedEarnings", "totalStockholdersEquity"]
    frame = pq.read_table(vintage_dir / BALANCE_TABLE, columns=columns).to_pandas()
    if security_ids is not None:
        frame = frame[frame["security_id"].isin(set(security_ids))]
    frame = frame.rename(columns={"retainedEarnings": "re", "totalStockholdersEquity": "she"})
    frame["date"] = pd.to_datetime(frame["date"])
    frame["filing_date"] = pd.to_datetime(frame["filing_date"])
    frame = frame.dropna(subset=["date", "filing_date", "re", "she"])
    out: Dict[int, pd.DataFrame] = {}
    for sid, part in frame.groupby("security_id", sort=False):
        out[int(sid)] = part.drop(columns=["security_id"]).sort_values(["date", "filing_date"]).reset_index(drop=True)
    return out


def load_earnings(vintage_dir: Path, balance: Dict[int, pd.DataFrame], dedupe_days: int,
                  security_ids: Optional[Iterable[int]] = None) -> Dict[int, pd.DataFrame]:
    """
    Cleaned earnings announcements per security.

    Args:
        vintage_dir: ``<data_root>/vintages/<id>``.
        balance: ``load_balance_sheets`` output (period ends to exclude).
        dedupe_days: Keep only the first of reports closer than this many calendar days.
        security_ids: Restrict to these securities (None: all).

    Returns:
        ``{security_id: frame}`` with ``date, eps, eps_est`` sorted by date.
    """
    columns = ["security_id", "date", "epsActual", "epsEstimated"]
    frame = pq.read_table(vintage_dir / EARNINGS_TABLE, columns=columns).to_pandas()
    if security_ids is not None:
        frame = frame[frame["security_id"].isin(set(security_ids))]
    frame = frame.rename(columns={"epsActual": "eps", "epsEstimated": "eps_est"})
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.dropna(subset=["date", "eps"])
    frame = frame[frame["date"].dt.day_of_week < 5]
    out: Dict[int, pd.DataFrame] = {}
    for sid, part in frame.groupby("security_id", sort=False):
        sid = int(sid)
        part = part.sort_values("date")
        sheets = balance.get(sid)
        if sheets is not None:
            part = part[~part["date"].isin(set(sheets["date"]))]
        out[sid] = dedupe_dates(part, dedupe_days).drop(columns=["security_id"]).reset_index(drop=True)
    return out


def dedupe_dates(frame: pd.DataFrame, min_days: int) -> pd.DataFrame:
    """
    Drop rows dated within ``min_days`` of the previous kept row.

    Args:
        frame: Rows sorted by ``date``.
        min_days: Minimum calendar-day spacing.

    Returns:
        The kept rows.
    """
    keep = []
    last: Optional[pd.Timestamp] = None
    for i, day in enumerate(frame["date"]):
        if last is None or (day - last).days >= min_days:
            keep.append(i)
            last = day
    return frame.iloc[keep]


def _latest_per_period(sheets: pd.DataFrame) -> pd.DataFrame:
    return sheets.drop_duplicates(subset=["date"], keep="last").sort_values("date")


def _growth_chain(rows: pd.DataFrame, min_growth: float, max_gap_days: int) -> tuple[bool, float]:
    """
    RESHE condition on the last three periods of ``rows``: two consecutive RE growth steps of at least
    ``min_growth``, each RE dollar increase matched by at least as large an equity increase.

    Returns:
        ``(passed, latest growth)``; growth is NaN when the prior RE is not positive.
    """
    if len(rows) < 2:
        return False, float("nan")
    re = rows["re"].to_numpy(dtype=float)
    she = rows["she"].to_numpy(dtype=float)
    days = rows["date"].to_numpy(dtype="datetime64[D]")
    latest = re[-1] / re[-2] - 1.0 if re[-2] > 0 else float("nan")
    if len(rows) < 3:
        return False, latest
    for i in (-1, -2):
        prev = i - 1
        if re[prev] <= 0 or (days[i] - days[prev]).astype(int) > max_gap_days:
            return False, latest
        if re[i] / re[prev] - 1.0 < min_growth:
            return False, latest
        if she[i] - she[prev] < re[i] - re[prev]:
            return False, latest
    return True, latest


def reshe_asof(sheets: Optional[pd.DataFrame], asof: date, params: ResheParams, event_date: Optional[date] = None) -> Reshe:
    """
    RESHE as of a decision date, from statements filed on or before it.

    Args:
        sheets: The security's ``load_balance_sheets`` frame, or None.
        asof: Decision date.
        params: Thresholds.
        event_date: Earnings date; ``fresh_quarter`` says whether the latest filed quarter ended within 100 days
            before it (i.e. the quarter just reported is included).

    Returns:
        ``Reshe`` (``NO_RESHE`` if nothing is filed).
    """
    if sheets is None or sheets.empty:
        return NO_RESHE
    filed = sheets[sheets["filing_date"] <= pd.Timestamp(asof)]
    if filed.empty:
        return NO_RESHE
    annual_rows = _latest_per_period(filed[filed["period"] == "FY"]).tail(3)
    quarter_rows = _latest_per_period(filed[filed["period"].isin(QUARTERS)]).tail(3)
    annual, re_yoy = _growth_chain(annual_rows, params.annual_growth, params.max_year_gap_days)
    quarterly, re_qoq = _growth_chain(quarter_rows, params.quarterly_growth, params.max_quarter_gap_days)
    fresh = False
    if event_date is not None and not quarter_rows.empty:
        lag = (pd.Timestamp(event_date) - quarter_rows["date"].iloc[-1]).days
        fresh = 0 <= lag <= 100
    return Reshe(annual=annual, quarterly=quarterly, re_yoy=re_yoy, re_qoq=re_qoq, fresh_quarter=fresh)


def surprise(eps: float, eps_est: float) -> float:
    """
    Scaled EPS surprise ``(actual − estimate) / max(|estimate|, 0.01)``; NaN without an estimate.

    Args:
        eps: Reported EPS.
        eps_est: Consensus estimate.

    Returns:
        The scaled surprise.
    """
    if eps_est is None or not np.isfinite(eps_est):
        return float("nan")
    return float((eps - eps_est) / max(abs(eps_est), 0.01))
