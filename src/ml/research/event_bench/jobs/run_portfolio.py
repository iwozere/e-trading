"""
Event bench — CLI: calendar-time portfolio check of a setup from an existing bench run.

Example::

    .venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_portfolio.py \
        --run-dir results/event_bench/20261110-ch12-holdout --setup E0_all+RESHE

Writes ``portfolio_<setup>/report.md`` and ``daily.parquet`` into the run directory. Nothing is re-tuned: the setup
and its control are read from ``report.earnings_setups``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.fmp_pipeline.datamanager_adapter.fmp_store import FmpStore  # noqa: E402
from src.ml.research.event_bench.config import DEFAULT_DATA_ROOT, HOLDOUT, TRAIN, UPPER_BOUND, BenchConfig  # noqa: E402
from src.ml.research.event_bench.portfolio import (  # noqa: E402
    OpenLots,
    PriceSeries,
    daily_returns,
    load_total_return,
    lot_returns,
    sessions_between,
    slot_book,
)
from src.ml.research.event_bench.portfolio_report import build_portfolio_report  # noqa: E402
from src.ml.research.event_bench.report import earnings_setups, select  # noqa: E402
from src.notification.logger import setup_logger  # noqa: E402

_logger = setup_logger(__name__)

BENCHMARKS = ("VT", "IWM", "RSP", "SPY")  # first = fill ETF of the slot book
PERIODS = (UPPER_BOUND, TRAIN, HOLDOUT)
START = pd.Timestamp("2012-01-01")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Calendar-time portfolio check of an event-bench setup")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--setup", default="E0_all+RESHE")
    parser.add_argument("--horizon", type=int, default=126)
    parser.add_argument("--cap", type=int, default=40, help="Slot-book positions")
    parser.add_argument("--chunk", type=int, default=300, help="Securities read per batch")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--vintage", default=None)
    return parser.parse_args(argv)


def lots_of(events: pd.DataFrame, name: str) -> Tuple[pd.DataFrame, str]:
    """Event rows of one setup as lots (``security_id``, ``entry_date``, ``period``), and the setup's control."""
    setups = {s.name: s for s in earnings_setups(BenchConfig().earnings)}
    setup = setups[name]
    part = select(events, setup)[["security_id", "symbol", "entry_date", "period"]].copy()
    part["entry_date"] = pd.to_datetime(part["entry_date"])
    return part[part["period"].isin(PERIODS)].reset_index(drop=True), setup.control or ""


def build_open_lots(store: FmpStore, lots: Dict[str, pd.DataFrame], sessions: pd.DatetimeIndex, horizon: int,
                    chunk: int, keep: str) -> Tuple[Dict[Tuple[str, str], OpenLots], Dict[int, PriceSeries]]:
    """
    Equal-weight open-lot portfolios per (setup, period); prices of the ``keep`` setup are returned for the book.

    Args:
        store: Open vintage.
        lots: ``{setup: lots}``.
        sessions: Session grid.
        horizon: Sessions held.
        chunk: Securities per read.
        keep: Setup whose prices are kept.

    Returns:
        ``({(setup, period): OpenLots}, {security_id: PriceSeries})``.
    """
    costs = BenchConfig().costs
    books = {(name, period): OpenLots(sessions) for name in lots for period in PERIODS}
    kept: Dict[int, PriceSeries] = {}
    keep_ids = set(lots[keep]["security_id"].astype(int))
    by_sid = {name: dict(tuple(frame.groupby("security_id"))) for name, frame in lots.items()}
    ids: List[int] = sorted({int(s) for frame in lots.values() for s in frame["security_id"]})
    end = sessions[-1]
    for start in range(0, len(ids), chunk):
        batch = ids[start:start + chunk]
        prices = load_total_return(store, batch, START - pd.Timedelta(days=10), end)
        for sid, series in prices.items():
            if sid in keep_ids:
                kept[sid] = series
            for name, groups in by_sid.items():
                frame = groups.get(sid)
                if frame is None:
                    continue
                for row in frame.to_dict("records"):
                    returns = lot_returns(series, pd.Timestamp(row["entry_date"]), horizon, costs)
                    if returns is not None:
                        books[(name, str(row["period"]))].add(returns)
        _logger.info("Portfolio lots: %d/%d securities read", min(start + chunk, len(ids)), len(ids))
    return books, kept


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Build the portfolios and write the report; return the process exit code."""
    args = parse_args(argv)
    events = pd.read_parquet(args.run_dir / "events.parquet")
    setup_lots, control = lots_of(events, args.setup)
    control_lots, _ = lots_of(events, control)
    store = FmpStore(args.data_root, args.vintage)
    etf_ids = {}
    for symbol in BENCHMARKS:
        info = store.resolve(symbol)
        if info is None:
            raise ValueError(f"benchmark {symbol} not in the vintage")
        etf_ids[symbol] = info.security_id
    etf_prices = load_total_return(store, etf_ids.values(), START - pd.Timedelta(days=10), pd.Timestamp(store.as_of or "2100-01-01"))
    sessions = sessions_between([etf_prices[i] for i in etf_ids.values()], START)
    benches = {symbol: daily_returns(etf_prices[sid]).reindex(sessions) for symbol, sid in etf_ids.items()}
    _logger.info("Portfolio check %s: %d lots, control %s: %d lots", args.setup, len(setup_lots), control, len(control_lots))
    books, kept = build_open_lots(store, {args.setup: setup_lots, control: control_lots}, sessions, args.horizon,
                                  args.chunk, args.setup)
    periods = {p: (books[(args.setup, p)].frame(), books[(control, p)].frame()) for p in PERIODS
               if not books[(args.setup, p)].frame().empty}
    fill = benches[BENCHMARKS[0]].fillna(0.0)
    book = slot_book(setup_lots, kept, fill, args.horizon, args.cap, BenchConfig().costs)
    note = (f"{args.cap} equal slots, one per symbol; a new `{args.setup}` signal takes a free slot for "
            f"{args.horizon} sessions, a signal for a held symbol extends it, no free slot = skipped; idle slots "
            f"earn {BENCHMARKS[0]}. All signal periods, one continuous book.")
    out_dir = args.run_dir / f"portfolio_{args.setup.replace('+', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = pd.concat({f"{name}|{period}": books[(name, period)].frame()["ret"] for name, period in books}, axis=1, sort=True)
    daily["book"] = book["ret"]
    daily["book_n_held"] = book["n_held"]
    daily.to_parquet(out_dir / "daily.parquet")
    title = f"Event bench — portfolio check of {args.setup} ({args.run_dir.name})"
    report = build_portfolio_report(title, args.setup, control, periods, benches, book, note)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    _logger.info("Portfolio report written: %s", out_dir / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
