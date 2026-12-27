"""
Event bench — runner over the FMP vintage.

Securities are processed in chunks by a process pool (each worker opens the vintage once). Per security the forward
returns are computed once for every bar; they feed both the event rows and the equal-weight universe benchmark, which
is the mean gross forward return of every eligible security entered on the same day.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.data.fmp_pipeline.datamanager_adapter.fmp_store import FmpStore
from src.ml.pipeline.p24_falling_knife.data import load_daily_batch
from src.ml.pipeline.p24_falling_knife.universe import Security, eligibility_mask, median_dollar_volume
from src.ml.research.event_bench.config import BenchConfig
from src.ml.research.event_bench.earnings_setups import earnings_rows
from src.ml.research.event_bench.returns import all_forward_returns, universe_contribution, universe_means
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


@dataclass
class ChunkResult:
    """What one worker returns."""

    rows: List[Dict[str, Any]] = field(default_factory=list)
    universe: List[pd.DataFrame] = field(default_factory=list)
    securities_with_data: int = 0
    errors: List[Tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class RunSpec:
    """Inputs every worker needs (picklable)."""

    config: BenchConfig
    include_holdout: bool
    end: date


_STORE: Optional[FmpStore] = None


def _init_worker(data_root: str, vintage: Optional[str]) -> None:
    global _STORE
    _STORE = FmpStore(Path(data_root), vintage)


def run_security(security: Security, daily: pd.DataFrame, earnings: Optional[pd.DataFrame],
                 sheets: Optional[pd.DataFrame], spec: RunSpec) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    Event rows and universe contribution of one security.

    Args:
        security: Vintage security.
        daily: Its daily bars (``p24 data.prepare_daily`` shape).
        earnings: Cleaned reports, or None.
        sheets: Balance sheets, or None.
        spec: Run inputs.

    Returns:
        ``(rows, universe contribution)``.
    """
    config = spec.config
    frame = daily.copy()
    eligible = eligibility_mask(frame, config.universe).to_numpy(dtype=bool)
    frame["dollar_volume_20"] = median_dollar_volume(frame, config.universe)
    fwd = all_forward_returns(frame, config.horizons, config.costs, delisted=security.delisted)
    rows = earnings_rows(security, frame, eligible, fwd, earnings, sheets, config, spec.include_holdout)
    return rows, universe_contribution(frame, eligible, fwd)


def _run_chunk(securities: Sequence[Security], earnings: Dict[int, pd.DataFrame], sheets: Dict[int, pd.DataFrame],
               spec: RunSpec) -> ChunkResult:
    if _STORE is None:
        raise RuntimeError("worker store not initialised")
    out = ChunkResult()
    daily = load_daily_batch(_STORE, [s.security_id for s in securities], spec.config.window.data_start, spec.end)
    parts: List[pd.DataFrame] = []
    for security in securities:
        frame = daily.get(security.security_id)
        if frame is None or len(frame) < 2:
            continue
        out.securities_with_data += 1
        try:
            rows, contribution = run_security(security, frame, earnings.get(security.security_id),
                                              sheets.get(security.security_id), spec)
        except (ValueError, IndexError, KeyError) as exc:
            _logger.exception("Event bench failed for security %s (%s)", security.security_id, security.symbol)
            out.errors.append((security.security_id, repr(exc)))
            continue
        out.rows.extend(rows)
        parts.append(contribution)
    parts = [p for p in parts if not p.empty]
    if parts:
        out.universe.append(pd.concat(parts).groupby(level=0).sum())
    return out


def run_bench(store: FmpStore, securities: Sequence[Security], earnings: Dict[int, pd.DataFrame],
              sheets: Dict[int, pd.DataFrame], spec: RunSpec, workers: Optional[int] = None,
              chunk_size: int = 150) -> Tuple[pd.DataFrame, pd.DataFrame, ChunkResult]:
    """
    Run the bench over many securities.

    Args:
        store: Open vintage.
        securities: Universe.
        earnings: Cleaned reports per security.
        sheets: Balance sheets per security.
        spec: Run inputs.
        workers: Process count (default ``cpu_count − 1``; 1 runs in-process).
        chunk_size: Securities per worker task.

    Returns:
        ``(events, universe means, combined chunk result)``; events carry ``ew_<h>`` and ``xs_<h>`` (net return minus
        the equal-weight universe mean gross return entered the same day).
    """
    chunks = [list(securities[i:i + chunk_size]) for i in range(0, len(securities), chunk_size)]
    total = ChunkResult()

    def payload(chunk: Sequence[Security]) -> Tuple[Dict[int, pd.DataFrame], Dict[int, pd.DataFrame]]:
        ids = [s.security_id for s in chunk]
        return ({i: earnings[i] for i in ids if i in earnings}, {i: sheets[i] for i in ids if i in sheets})

    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if n_workers == 1:
        _init_worker(str(store.data_root), store.vintage)
        for i, chunk in enumerate(chunks, 1):
            _merge(total, _run_chunk(chunk, *payload(chunk), spec))
            _logger.info("Event bench chunk %d/%d done (%d rows)", i, len(chunks), len(total.rows))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                                 initargs=(str(store.data_root), store.vintage)) as pool:
            futures = [pool.submit(_run_chunk, chunk, *payload(chunk), spec) for chunk in chunks]
            for done, future in enumerate(as_completed(futures), 1):
                _merge(total, future.result())
                if done % 5 == 0 or done == len(futures):
                    _logger.info("Event bench chunk %d/%d done (%d rows)", done, len(futures), len(total.rows))
    universe = universe_means(total.universe, spec.config.horizons)
    events = attach_benchmark(pd.DataFrame(total.rows), universe, spec.config.horizons)
    return events, universe, total


def attach_benchmark(events: pd.DataFrame, universe: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
    """
    Join the equal-weight universe mean of each event's entry date and compute the excess return.

    Args:
        events: Event rows with ``entry_date`` and ``net_<h>``.
        universe: ``universe_means`` output.
        horizons: Horizons.

    Returns:
        Sorted copy with ``ew_<h>`` and ``xs_<h>``.
    """
    if events.empty:
        return events
    out = events.copy()
    keys = pd.DatetimeIndex(pd.to_datetime(out["entry_date"]))
    for h in horizons:
        ew = universe[f"ew_{h}"] if not universe.empty else pd.Series(dtype=float)
        out[f"ew_{h}"] = ew.reindex(keys).to_numpy()
        out[f"xs_{h}"] = out[f"net_{h}"] - out[f"ew_{h}"]
    return out.sort_values(["entry_date", "security_id", "kind"]).reset_index(drop=True)


def _merge(total: ChunkResult, part: ChunkResult) -> None:
    total.rows.extend(part.rows)
    total.universe.extend(part.universe)
    total.securities_with_data += part.securities_with_data
    total.errors.extend(part.errors)
