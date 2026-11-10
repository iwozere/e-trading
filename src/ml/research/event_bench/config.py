"""
Event bench — configuration.

The bench measures fixed-horizon forward returns after an event (earnings report, setup trigger) on the FMP vintage
and compares them with the equal-weight universe entered on the same day and with the bare event. Every threshold the
detectors and the report use lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional, Tuple

from src.ml.pipeline.p24_falling_knife.config import CostModel, UniverseParams

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RESULTS_DIR = PROJECT_ROOT / "results" / "event_bench"
DEFAULT_DATA_ROOT = Path("D:/data-cache/fmp-data")

UPPER_BOUND = "upper_bound"
TRAIN = "train"
HOLDOUT = "holdout"

# Event kinds: ``post`` enters at the open two sessions after the report day (the reaction is complete whether the
# report came before the open or after the close); ``t3`` enters after a gap-down reversal (book ch. 12, type 3).
KIND_POST = "post"
KIND_T3 = "t3"


@dataclass(frozen=True)
class BenchWindow:
    """Signal-date periods; same split as P24 (headline 2022+, delisted coverage before 2022 is below 50%)."""

    data_start: date = date(2010, 1, 1)
    upper_bound_start: date = date(2012, 1, 1)
    upper_bound_end: date = date(2021, 12, 31)
    train_start: date = date(2022, 1, 1)
    train_end: date = date(2023, 12, 31)
    holdout_start: date = date(2024, 1, 1)


@dataclass(frozen=True)
class EarningsParams:
    """Earnings-event features (book ch. 12)."""

    dedupe_days: int = 20                 # two reports of one security closer than this: keep the first
    volume_base_bars: int = 50            # median volume window before the report
    breakout_bars: int = 126              # type 1: close above the highest high of this many bars before the report
    consolidation_bars: int = 63          # type 1: range of the bars before the report
    shakeout_bars: int = 5                # type 2: window before the report that holds the shakeout
    shakeout_ref_bars: int = 20           # type 2: the drop is measured from the highest close of this window
    t2_min_drop: float = 0.08             # type 2: shakeout close at least this far below that highest close
    t1_min_reaction: float = 0.05         # type 1: two-day reaction at least this much
    t1_max_consolidation: float = 0.35    # type 1: high/low range of the consolidation window at most this much
    t3_min_gap: float = 0.05              # type 3: opening gap down of at least this much on the reaction bar
    t3_min_volume_ratio: float = 2.0      # type 3: reaction-bar volume / base median volume
    t3_max_bars: int = 3                  # type 3: bars after the gap bar allowed to close above its high


@dataclass(frozen=True)
class ResheParams:
    """RESHE filter (book ch. 12): retained-earnings growth fully reflected in shareholders' equity."""

    annual_growth: float = 0.20
    quarterly_growth: float = 0.08
    max_quarter_gap_days: int = 120       # quarters further apart than this are not consecutive
    max_year_gap_days: int = 400


@dataclass(frozen=True)
class BenchConfig:
    """Everything one bench run needs."""

    horizons: Tuple[int, ...] = (5, 21, 63, 126)
    universe: UniverseParams = field(default_factory=UniverseParams)
    costs: CostModel = field(default_factory=CostModel)
    window: BenchWindow = field(default_factory=BenchWindow)
    earnings: EarningsParams = field(default_factory=EarningsParams)
    reshe: ResheParams = field(default_factory=ResheParams)


def period_of(day: date, window: BenchWindow) -> Optional[str]:
    """
    Period label of a signal date.

    Args:
        day: Signal date.
        window: Period boundaries.

    Returns:
        ``upper_bound``, ``train``, ``holdout`` or None (before every period).
    """
    if window.upper_bound_start <= day <= window.upper_bound_end:
        return UPPER_BOUND
    if window.train_start <= day <= window.train_end:
        return TRAIN
    if day >= window.holdout_start:
        return HOLDOUT
    return None
