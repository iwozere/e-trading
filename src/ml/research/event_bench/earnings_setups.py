"""
Event bench — earnings-event rows for book ch. 12 (RESHE + three patterns around the report).

The vintage has no before-open/after-close timing, so the reaction is measured over two sessions: ``d0`` (first session
on or after the report date) and ``d0 + 1``. The decision is taken after the close of ``d0 + 1`` and the ``post`` entry
is the open of ``d0 + 2`` — late for a before-open report, but never using a price that was not yet known.

Each report yields one ``post`` row carrying every feature; the report layer defines the setups as filters on those
features. A gap-down reversal (type 3) additionally yields a ``t3`` row with its own, later entry.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.ml.pipeline.p24_falling_knife.universe import Security
from src.ml.research.event_bench.config import KIND_POST, KIND_T3, BenchConfig, EarningsParams, HOLDOUT, period_of
from src.ml.research.event_bench.fundamentals import reshe_asof, surprise
from src.ml.research.event_bench.returns import ForwardReturns

MAX_DATE_TO_SESSION_DAYS = 5


def price_features(frame: pd.DataFrame, d0: int, params: EarningsParams) -> Dict[str, Any]:
    """
    Price/volume features of one report (book ch. 12 types 1–3).

    Args:
        frame: Daily bars of the security.
        d0: Bar of the first session on or after the report date (needs ``breakout_bars`` bars before it and two
            after it).
        params: Thresholds.

    Returns:
        Feature dict; ``gap_bar`` is the reaction bar with the larger absolute opening gap.
    """
    o = frame["open"].to_numpy(dtype=float)
    h = frame["high"].to_numpy(dtype=float)
    lo = frame["low"].to_numpy(dtype=float)
    c = frame["close"].to_numpy(dtype=float)
    v = frame["volume"].to_numpy(dtype=float)
    s = d0 + 1
    base_vol = v[d0 - params.volume_base_bars:d0]
    base_vol = base_vol[base_vol > 0]
    vol_base = float(np.median(base_vol)) if base_vol.size else float("nan")
    gap0 = o[d0] / c[d0 - 1] - 1.0
    gap1 = o[s] / c[d0] - 1.0
    gap_bar, gap = (d0, gap0) if abs(gap0) >= abs(gap1) else (s, gap1)
    cons = slice(d0 - params.consolidation_bars, d0)
    ref_high = float(np.max(c[d0 - params.shakeout_ref_bars:d0]))
    shake_window = np.arange(d0 - params.shakeout_bars, d0)
    shake_bar = int(shake_window[np.argmin(c[shake_window])])
    pre_drop = c[shake_bar] / ref_high - 1.0
    reaction = c[s] / c[d0 - 1] - 1.0
    breakout = bool(c[s] > np.max(h[d0 - params.breakout_bars:d0]))
    cons_range = float(np.max(h[cons]) / np.min(lo[cons]) - 1.0)
    return {
        "reaction": float(reaction),
        "gap": float(gap),
        "gap_bar": gap_bar,
        "vol_ratio": float(max(v[d0], v[s]) / vol_base) if vol_base > 0 else float("nan"),
        "breakout": breakout,
        "cons_range": cons_range,
        "ret_pre63": float(c[d0 - 1] / c[d0 - 1 - params.consolidation_bars] - 1.0),
        "pre_drop": float(pre_drop),
        "t1": bool(reaction >= params.t1_min_reaction and breakout and cons_range <= params.t1_max_consolidation),
        "t2": bool(pre_drop <= -params.t2_min_drop and c[s] > h[shake_bar]),
    }


def t3_entry(frame: pd.DataFrame, gap_bar: int, gap: float, vol_ratio: float, params: EarningsParams) -> Optional[int]:
    """
    Entry bar of a type-3 setup: a gap down on heavy volume, then a close at or above the gap bar's high within
    ``t3_max_bars`` bars; entry at the next open.

    Args:
        frame: Daily bars.
        gap_bar: The reaction bar with the larger opening gap.
        gap: That gap.
        vol_ratio: Reaction volume / base volume.
        params: Thresholds.

    Returns:
        Entry bar, or None when there is no type-3 setup.
    """
    if gap > -params.t3_min_gap or not np.isfinite(vol_ratio) or vol_ratio < params.t3_min_volume_ratio:
        return None
    c = frame["close"].to_numpy(dtype=float)
    high = float(frame["high"].iloc[gap_bar])
    for j in range(gap_bar + 1, min(gap_bar + params.t3_max_bars, len(frame) - 2) + 1):
        if c[j] >= high:
            return j + 1
    return None


def _returns_fields(fwd: Dict[int, ForwardReturns], entry: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    suspect = False
    for h, ret in fwd.items():
        out[f"net_{h}"] = float(ret.net[entry])
        out[f"gross_{h}"] = float(ret.gross[entry])
        out[f"trunc_{h}"] = bool(ret.truncated[entry])
        suspect |= bool(ret.suspect[entry])
    out["suspect"] = suspect
    return out


def earnings_rows(security: Security, frame: pd.DataFrame, eligible: np.ndarray, fwd: Dict[int, ForwardReturns],
                  earnings: Optional[pd.DataFrame], sheets: Optional[pd.DataFrame], config: BenchConfig,
                  include_holdout: bool) -> List[Dict[str, Any]]:
    """
    Event rows of one security's earnings reports.

    Args:
        security: Vintage security.
        frame: Its daily bars.
        eligible: Point-in-time eligibility per bar.
        fwd: Forward returns per horizon.
        earnings: Cleaned reports (``fundamentals.load_earnings``), or None.
        sheets: Balance sheets (``fundamentals.load_balance_sheets``), or None.
        config: Bench configuration.
        include_holdout: Emit holdout-period rows.

    Returns:
        Row dicts (``post`` and ``t3`` kinds).
    """
    if earnings is None or earnings.empty:
        return []
    params = config.earnings
    index = frame.index
    n = len(frame)
    first_bar = max(params.breakout_bars, params.consolidation_bars + 1, params.volume_base_bars, params.shakeout_ref_bars)
    raw_close = frame["close_raw"].to_numpy(dtype=float)
    dollar = frame["dollar_volume_20"].to_numpy(dtype=float) if "dollar_volume_20" in frame.columns else np.full(n, np.nan)
    rows: List[Dict[str, Any]] = []
    positions = index.searchsorted(pd.DatetimeIndex(earnings["date"]))
    for (_, report), d0 in zip(earnings.iterrows(), positions):
        d0 = int(d0)
        if d0 < first_bar or d0 + 2 >= n:
            continue
        report_day: date = report["date"].date()
        if (index[d0].date() - report_day).days > MAX_DATE_TO_SESSION_DAYS:
            continue
        signal = d0 + 1
        signal_day = index[signal].date()
        period = period_of(signal_day, config.window)
        if period is None or (period == HOLDOUT and not include_holdout) or not eligible[signal]:
            continue
        feats = price_features(frame, d0, params)
        reshe = reshe_asof(sheets, signal_day, config.reshe, event_date=report_day)
        base = {
            "security_id": security.security_id,
            "symbol": security.symbol,
            "report_date": report_day,
            "period": period,
            "price_raw": float(raw_close[signal]),
            "dollar_volume_20": float(dollar[signal]),
            "sue": surprise(float(report["eps"]), float(report["eps_est"])),
            "reshe": reshe.passed,
            "reshe_annual": reshe.annual,
            "reshe_quarterly": reshe.quarterly,
            "re_yoy": reshe.re_yoy,
            "re_qoq": reshe.re_qoq,
            "reshe_fresh": reshe.fresh_quarter,
            **{k: v for k, v in feats.items() if k != "gap_bar"},
        }
        rows.append({**base, "kind": KIND_POST, "signal_date": signal_day, "entry_date": index[signal + 1].date(),
                     **_returns_fields(fwd, signal + 1)})
        entry = t3_entry(frame, feats["gap_bar"], feats["gap"], feats["vol_ratio"], params)
        if entry is not None:
            rows.append({**base, "kind": KIND_T3, "signal_date": index[entry - 1].date(),
                         "entry_date": index[entry].date(), **_returns_fields(fwd, entry)})
    return rows
