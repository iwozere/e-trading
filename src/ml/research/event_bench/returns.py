"""
Event bench — fixed-horizon forward returns and the equal-weight universe benchmark.

A trade entered at bar ``e`` buys at that bar's open and sells at the close of bar ``e + h - 1`` (``h`` sessions
held). If the series ends first because the security delisted, the last close is the exit (``truncated``); if it ends
because the vintage ends, the return is undefined. Costs use P24's per-side tiers on the as-traded (raw) price.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from src.ml.pipeline.p24_falling_knife.config import CostModel


@dataclass(frozen=True)
class ForwardReturns:
    """Per-entry-bar returns of one security for one horizon (arrays indexed by entry bar)."""

    gross: np.ndarray
    net: np.ndarray
    truncated: np.ndarray
    suspect: np.ndarray


def cost_fraction(raw_price: np.ndarray, costs: CostModel) -> np.ndarray:
    """
    Vectorised ``CostModel.per_side``.

    Args:
        raw_price: As-traded prices.
        costs: Cost tiers.

    Returns:
        One-way cost fraction per price.
    """
    out = np.full(raw_price.shape, costs.tiers[-1][1], dtype=float)
    for floor, cost in reversed(costs.tiers):
        out = np.where(raw_price >= floor, cost, out)
    return out * costs.multiplier


def forward_returns(frame: pd.DataFrame, horizon: int, costs: CostModel, delisted: bool) -> ForwardReturns:
    """
    Forward returns for an entry at every bar's open.

    Args:
        frame: Daily bars (``open``, ``close`` split-adjusted; ``open_raw``, ``close_raw``; ``jump_no_split``).
        horizon: Sessions held.
        costs: Cost tiers.
        delisted: The series ends because the security stopped trading.

    Returns:
        ``ForwardReturns`` with NaN where no return is defined.
    """
    n = len(frame)
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    raw_scale = frame["close_raw"].to_numpy(dtype=float) / closes
    entry = np.arange(n)
    exit_bar = entry + horizon - 1
    truncated = exit_bar > n - 1
    exit_bar = np.minimum(exit_bar, n - 1)
    valid = (opens > 0) & np.isfinite(opens) & (delisted | ~truncated)
    exit_px = closes[exit_bar]
    gross = np.where(valid, exit_px / np.where(opens > 0, opens, np.nan) - 1.0, np.nan)
    entry_cost = cost_fraction(opens * raw_scale, costs)
    exit_cost = cost_fraction(exit_px * raw_scale[exit_bar], costs)
    with np.errstate(invalid="ignore", divide="ignore"):
        net = np.where(valid, exit_px * (1.0 - exit_cost) / (opens * (1.0 + entry_cost)) - 1.0, np.nan)
    jumps = frame["jump_no_split"].to_numpy(dtype=bool) if "jump_no_split" in frame.columns else np.zeros(n, bool)
    cum = np.concatenate([[0], np.cumsum(jumps)])
    # A jump on the entry bar itself (vs the prior close) does not touch the open-to-close path, so start at e + 1.
    suspect = (cum[exit_bar + 1] - cum[np.minimum(entry + 1, n)]) > 0
    return ForwardReturns(gross=gross, net=net, truncated=truncated & valid, suspect=suspect)


def all_forward_returns(frame: pd.DataFrame, horizons: Sequence[int], costs: CostModel,
                        delisted: bool) -> Dict[int, ForwardReturns]:
    """
    ``forward_returns`` for every horizon.

    Args:
        frame: Daily bars.
        horizons: Sessions held.
        costs: Cost tiers.
        delisted: The series ends because the security stopped trading.

    Returns:
        ``{horizon: ForwardReturns}``.
    """
    return {h: forward_returns(frame, h, costs, delisted) for h in horizons}


def universe_contribution(frame: pd.DataFrame, eligible: np.ndarray, fwd: Dict[int, ForwardReturns]) -> pd.DataFrame:
    """
    One security's contribution to the equal-weight universe benchmark.

    Every eligible signal bar ``t`` enters at ``t + 1``; its gross return is added to the entry date's sum.

    Args:
        frame: Daily bars.
        eligible: Point-in-time eligibility per bar.
        fwd: Forward returns per horizon.

    Returns:
        Frame indexed by entry date with ``sum_<h>`` and ``cnt_<h>`` columns (only dates with a contribution).
    """
    n = len(frame)
    if n < 2:
        return pd.DataFrame()
    signal_ok = eligible[:-1]
    entries = np.arange(1, n)[signal_ok]
    if entries.size == 0:
        return pd.DataFrame()
    out = pd.DataFrame(index=frame.index[entries])
    for h, ret in fwd.items():
        values = ret.gross[entries]
        ok = np.isfinite(values) & ~ret.suspect[entries]
        out[f"sum_{h}"] = np.where(ok, values, 0.0)
        out[f"cnt_{h}"] = ok.astype(float)
    return out


def universe_means(parts: Sequence[pd.DataFrame], horizons: Sequence[int]) -> pd.DataFrame:
    """
    Combine security contributions into the equal-weight mean gross return per entry date.

    Args:
        parts: ``universe_contribution`` frames (or already summed frames with the same columns).
        horizons: Horizons present.

    Returns:
        Frame indexed by entry date with ``ew_<h>`` and ``n_<h>``.
    """
    frames = [p for p in parts if not p.empty]
    if not frames:
        return pd.DataFrame()
    total = pd.concat(frames).groupby(level=0).sum().sort_index()
    out = pd.DataFrame(index=total.index)
    for h in horizons:
        cnt = total[f"cnt_{h}"]
        out[f"ew_{h}"] = total[f"sum_{h}"] / cnt.where(cnt > 0)
        out[f"n_{h}"] = cnt
    return out
