"""
Event bench — calendar-time portfolio of a setup.

Per-trade excess returns say nothing about what holding the setup feels like. Here every event row becomes a *lot*:
bought at the open of its entry bar and held ``h`` sessions (or to the last close of a delisted security), exactly as
in ``returns.forward_returns``. Two portfolios are built from the lots:

- **Equal weight of open lots**, rebalanced daily (the calendar-time portfolio of the event-study literature).
  Its daily return is the mean daily return of the lots open that day.
- **Slot book** (signal-ledger convention): ``cap`` equal slots, one per symbol. A new signal takes a free slot,
  a signal for a symbol already held extends that holding, signals with no free slot are skipped, and idle slots
  earn the fill ETF (VT). This is what the paper ledger would have returned.

Prices are total-return adjusted (dividends included) for lots and benchmarks alike; costs are the P24 per-side
tiers on the as-traded price, charged on the entry and the exit day.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.fmp_pipeline.adjust.adjust import adjust
from src.data.fmp_pipeline.datamanager_adapter.fmp_store import FmpStore
from src.ml.pipeline.p24_falling_knife.config import CostModel
from src.ml.pipeline.p24_falling_knife.data import PRICE_COLUMNS, prepare_daily
from src.ml.research.event_bench.returns import cost_fraction
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

TRADING_DAYS = 252


@dataclass(frozen=True)
class PriceSeries:
    """What a lot needs from one security: total-return opens/closes and the as-traded price for the cost tier."""

    open: pd.Series
    close: pd.Series
    raw_close: pd.Series


def load_total_return(store: FmpStore, security_ids: Iterable[int], start: pd.Timestamp,
                      end: pd.Timestamp) -> Dict[int, PriceSeries]:
    """
    Read daily bars and adjust them for splits and dividends.

    Bars P24 drops (bad prints) are dropped here too, so lots see the same sessions as the bench.

    Args:
        store: Open FMP vintage.
        security_ids: Securities to read.
        start: First date.
        end: Last date.

    Returns:
        ``{security_id: PriceSeries}``; securities without usable bars are absent.
    """
    raw = store.bulk_daily(security_ids, start.date(), end.date())
    events = store.events_many(raw.keys())
    out: Dict[int, PriceSeries] = {}
    for sid, frame in raw.items():
        splits, dividends = events.get(sid, (None, None))
        kept = prepare_daily(frame, splits, dividends)
        if kept.empty:
            _logger.debug("Security %s has no usable daily bars", sid)
            continue
        bars = frame.sort_index().loc[kept.index, PRICE_COLUMNS].astype(float)
        total = adjust(bars, splits, dividends, mode="total")
        out[sid] = PriceSeries(open=total["open"], close=total["close"], raw_close=kept["close_raw"])
    return out


def lot_returns(prices: PriceSeries, entry: pd.Timestamp, horizon: int, costs: CostModel) -> Optional[pd.Series]:
    """
    Daily returns of one lot.

    Day 1 runs from the entry open to the close, later days close to close; the entry and exit costs are taken on
    the first and the last day. The lot ends after ``horizon`` sessions or at the last available bar.

    Args:
        prices: Security prices.
        entry: Entry session.
        horizon: Sessions held.
        costs: Cost tiers.

    Returns:
        Returns indexed by session, or None if the entry session has no valid bar.
    """
    index = prices.close.index
    pos = int(index.searchsorted(entry))
    if pos >= len(index) or index[pos] != entry:
        return None
    end = min(pos + horizon, len(index))
    opens = prices.open.to_numpy(dtype=float)
    closes = prices.close.to_numpy(dtype=float)
    if not (np.isfinite(opens[pos]) and opens[pos] > 0):
        return None
    raw = prices.raw_close.to_numpy(dtype=float)
    entry_cost = float(cost_fraction(np.array([raw[pos] * opens[pos] / closes[pos]]), costs)[0])
    exit_cost = float(cost_fraction(np.array([raw[end - 1]]), costs)[0])
    path = closes[pos:end]
    prev = np.concatenate([[opens[pos] * (1.0 + entry_cost)], path[:-1]])
    out = path / prev - 1.0
    out[-1] = path[-1] * (1.0 - exit_cost) / prev[-1] - 1.0
    return pd.Series(out, index=index[pos:end])


class OpenLots:
    """Running sum and count of daily lot returns on a fixed session grid."""

    def __init__(self, sessions: pd.DatetimeIndex) -> None:
        self.sessions = sessions
        self.total = np.zeros(len(sessions))
        self.count = np.zeros(len(sessions))

    def add(self, returns: pd.Series) -> None:
        """Add one lot."""
        pos = self.sessions.get_indexer(returns.index)
        keep = pos >= 0
        np.add.at(self.total, pos[keep], returns.to_numpy()[keep])
        np.add.at(self.count, pos[keep], 1.0)

    def frame(self) -> pd.DataFrame:
        """``ret`` (equal weight of open lots, NaN when none) and ``n_open``, from the first to the last open day."""
        with np.errstate(invalid="ignore"):
            ret = np.where(self.count > 0, self.total / np.where(self.count > 0, self.count, 1.0), np.nan)
        out = pd.DataFrame({"ret": ret, "n_open": self.count}, index=self.sessions)
        active = np.flatnonzero(self.count > 0)
        return out.iloc[active[0]:active[-1] + 1] if len(active) else out.iloc[0:0]


def slot_book(lots: pd.DataFrame, prices: Dict[int, PriceSeries], fill: pd.Series, horizon: int, cap: int,
              costs: CostModel) -> pd.DataFrame:
    """
    Simulate the slot book.

    Args:
        lots: Rows with ``security_id`` and ``entry_date`` (Timestamp), any order.
        prices: Prices of the lot securities.
        fill: Daily returns of the fill ETF (idle slots), indexed by session.
        horizon: Sessions held after the latest signal of a symbol.
        cap: Number of slots.
        costs: Cost tiers.

    Returns:
        Daily ``ret`` (book return), ``n_held``, plus ``taken`` / ``extended`` / ``skipped`` signal counts (on the
        entry day).
    """
    holdings = _book_holdings(lots, prices, horizon, cap)
    sessions = fill.index
    total = np.zeros(len(sessions))
    held = np.zeros(len(sessions))
    for sid, entry, exit_ in holdings.intervals:
        series = prices[sid]
        span = series.close.loc[entry:exit_]
        returns = lot_returns(series, entry, len(span), costs)
        if returns is None:
            continue
        pos = sessions.get_indexer(returns.index)
        keep = pos >= 0
        np.add.at(total, pos[keep], returns.to_numpy()[keep])
        np.add.at(held, pos[keep], 1.0)
    out = pd.DataFrame({"ret": (total + (cap - held) * fill.to_numpy()) / cap, "n_held": held}, index=sessions)
    for name, days in (("taken", holdings.taken), ("extended", holdings.extended), ("skipped", holdings.skipped)):
        counts = np.zeros(len(sessions))
        pos = sessions.get_indexer(pd.DatetimeIndex(days)) if days else np.array([], dtype=int)
        np.add.at(counts, pos[pos >= 0], 1.0)
        out[name] = counts
    first = pd.Timestamp(lots["entry_date"].min())
    return out[out.index >= first]


@dataclass
class _Holdings:
    intervals: List[Tuple[int, pd.Timestamp, pd.Timestamp]]
    taken: List[pd.Timestamp]
    extended: List[pd.Timestamp]
    skipped: List[pd.Timestamp]


def _book_holdings(lots: pd.DataFrame, prices: Dict[int, PriceSeries], horizon: int, cap: int) -> _Holdings:
    """Which signals the book acts on, and each holding's first and last session."""
    out = _Holdings([], [], [], [])
    open_: Dict[int, Tuple[pd.Timestamp, pd.Timestamp]] = {}  # sid -> (entry, planned exit)
    for row in lots.sort_values(["entry_date", "security_id"]).to_dict("records"):
        sid, entry = int(row["security_id"]), pd.Timestamp(row["entry_date"])
        series = prices.get(sid)
        if series is None:
            continue
        for done in [s for s, (_, exit_) in open_.items() if exit_ < entry]:
            first, last = open_.pop(done)
            out.intervals.append((done, first, last))
        index = series.close.index
        pos = int(index.searchsorted(entry))
        if pos >= len(index) or index[pos] != entry:
            continue
        exit_ = index[min(pos + horizon, len(index)) - 1]
        if sid in open_:
            open_[sid] = (open_[sid][0], max(open_[sid][1], exit_))
            out.extended.append(entry)
        elif len(open_) < cap:
            open_[sid] = (entry, exit_)
            out.taken.append(entry)
        else:
            out.skipped.append(entry)
    out.intervals.extend((sid, entry, exit_) for sid, (entry, exit_) in open_.items())
    return out


def daily_returns(prices: PriceSeries) -> pd.Series:
    """Close-to-close total returns of a benchmark."""
    return prices.close.pct_change().dropna()


def summarize(ret: pd.Series) -> Dict[str, float]:
    """
    Headline statistics of a daily return series.

    Args:
        ret: Daily returns (NaN days are dropped).

    Returns:
        ``days``, ``total``, ``cagr``, ``vol``, ``sharpe`` (no risk-free rate), ``max_dd``, ``worst_month``.
    """
    ret = ret.dropna()
    if ret.empty:
        return {"days": 0.0, "total": np.nan, "cagr": np.nan, "vol": np.nan, "sharpe": np.nan, "max_dd": np.nan,
                "worst_month": np.nan}
    wealth = (1.0 + ret).cumprod()
    years = len(ret) / TRADING_DAYS
    vol = float(ret.std() * np.sqrt(TRADING_DAYS))
    monthly = (1.0 + ret).groupby(pd.DatetimeIndex(ret.index).to_period("M")).prod() - 1.0
    return {
        "days": float(len(ret)),
        "total": float(wealth.iloc[-1] - 1.0),
        "cagr": float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan,
        "vol": vol,
        "sharpe": float(ret.mean() * TRADING_DAYS / vol) if vol > 0 else np.nan,
        "max_dd": float((wealth / wealth.cummax() - 1.0).min()),
        "worst_month": float(monthly.min()),
    }


def relative(ret: pd.Series, bench: pd.Series) -> Dict[str, float]:
    """
    The portfolio against a benchmark on common days.

    Active return is measured on monthly compounded returns (t-stat over months); beta and alpha from a daily OLS.

    Args:
        ret: Portfolio daily returns.
        bench: Benchmark daily returns.

    Returns:
        ``active`` (annualised mean monthly difference), ``active_t``, ``beta``, ``alpha`` (annualised),
        ``hit_months`` (share of months ahead).
    """
    both = pd.concat([ret.rename("p"), bench.rename("b")], axis=1).dropna()
    if len(both) < 40:
        return {"active": np.nan, "active_t": np.nan, "beta": np.nan, "alpha": np.nan, "hit_months": np.nan}
    monthly = (1.0 + both).groupby(pd.DatetimeIndex(both.index).to_period("M")).prod() - 1.0
    diff = monthly["p"] - monthly["b"]
    t_stat = float(diff.mean() / (diff.std() / np.sqrt(len(diff)))) if diff.std() > 0 else np.nan
    beta = float(np.cov(both["p"], both["b"])[0, 1] / both["b"].var())
    alpha = float((both["p"].mean() - beta * both["b"].mean()) * TRADING_DAYS)
    return {"active": float(diff.mean() * 12), "active_t": t_stat, "beta": beta, "alpha": alpha,
            "hit_months": float((diff > 0).mean())}


def yearly(series: Dict[str, pd.Series]) -> pd.DataFrame:
    """
    Calendar-year compounded returns of several daily series.

    Args:
        series: ``{name: daily returns}``.

    Returns:
        Years × names.
    """
    out = {}
    for name, ret in series.items():
        ret = ret.dropna()
        out[name] = (1.0 + ret).groupby(pd.DatetimeIndex(ret.index).year).prod() - 1.0
    return pd.DataFrame(out)


def sessions_between(series: Sequence[PriceSeries], start: pd.Timestamp) -> pd.DatetimeIndex:
    """Sessions of the given (benchmark) series from ``start``: the grid every portfolio is built on."""
    index = pd.DatetimeIndex(series[0].close.index)
    for other in series[1:]:
        index = index.union(pd.DatetimeIndex(other.close.index))
    return pd.DatetimeIndex(index[index >= start])
