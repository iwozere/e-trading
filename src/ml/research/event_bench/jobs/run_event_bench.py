"""
Event bench — CLI: build earnings-event rows on the FMP vintage and write the ch. 12 report.

Examples::

    .venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_event_bench.py --limit 300 --workers 1
    .venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_event_bench.py
    .venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_event_bench.py --report-only results/event_bench/<run_id>

Without ``--holdout`` no holdout-period (2024+) row is produced: the holdout is looked at once, for setups frozen on
the train period.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.fmp_pipeline.datamanager_adapter.fmp_store import FmpStore  # noqa: E402
from src.ml.pipeline.p24_falling_knife.universe import Security, is_common_stock, load_securities  # noqa: E402
from src.ml.research.event_bench.bench import RunSpec, run_bench  # noqa: E402
from src.ml.research.event_bench.config import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    HOLDOUT,
    RESULTS_DIR,
    TRAIN,
    UPPER_BOUND,
    BenchConfig,
)
from src.ml.research.event_bench.fundamentals import load_balance_sheets, load_earnings  # noqa: E402
from src.ml.research.event_bench.report import earnings_setups, write_report  # noqa: E402
from src.notification.logger import setup_logger  # noqa: E402

_logger = setup_logger(__name__)

EVENTS_FILE = "events.parquet"
UNIVERSE_FILE = "universe_daily.parquet"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Event bench: earnings setups (book ch. 12) on the FMP vintage")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--vintage", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N universe securities (smoke run)")
    parser.add_argument("--symbols", nargs="*", default=None, help="Only these symbols")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--holdout", action="store_true", help="Also produce holdout-period (2024+) rows")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--report-only", type=Path, default=None, help="Rebuild report.md from an existing run directory")
    return parser.parse_args(argv)


def select_securities(store: FmpStore, args: argparse.Namespace) -> List[Security]:
    """Plain US common stocks of the vintage, optionally limited."""
    chosen = [s for s in load_securities(store.dir) if is_common_stock(s)]
    if args.symbols:
        wanted = {s.upper() for s in args.symbols}
        chosen = [s for s in chosen if s.symbol in wanted]
    if args.limit is not None:
        chosen = chosen[:args.limit]
    return chosen


def git_hash() -> str:
    """Current commit, or ``unknown``."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=PROJECT_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def report(run_dir: Path, config: BenchConfig, holdout: bool) -> Path:
    """Write ``report.md`` for a run directory."""
    events = pd.read_parquet(run_dir / EVENTS_FILE)
    periods = [TRAIN, UPPER_BOUND] + ([HOLDOUT] if holdout and (events["period"] == HOLDOUT).any() else [])
    title = f"Event bench — book ch. 12 earnings setups ({run_dir.name})"
    return write_report(run_dir, events, earnings_setups(config.earnings), config.horizons, periods, title)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the bench and write the result files; return the process exit code."""
    args = parse_args(argv)
    config = BenchConfig()
    if args.report_only is not None:
        path = report(args.report_only, config, args.holdout)
        _logger.info("Event bench report rebuilt: %s", path)
        return 0
    store = FmpStore(args.data_root, args.vintage)
    securities = select_securities(store, args)
    ids = [s.security_id for s in securities]
    sheets = load_balance_sheets(store.dir, ids)
    earnings = load_earnings(store.dir, sheets, config.earnings.dedupe_days, ids)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _logger.info("Event bench %s: %d securities (%d with reports), vintage %s", run_id, len(securities), len(earnings),
                 store.vintage)
    spec = RunSpec(config=config, include_holdout=args.holdout, end=store.as_of or date.today())
    events, universe, result = run_bench(store, securities, earnings, sheets, spec, workers=args.workers)
    events.to_parquet(run_dir / EVENTS_FILE, index=False)
    universe.to_parquet(run_dir / UNIVERSE_FILE)
    pd.DataFrame(result.errors, columns=["security_id", "error"]).to_csv(run_dir / "errors.csv", index=False)
    manifest = {"run_id": run_id, "git": git_hash(), "vintage": store.vintage, "as_of": str(store.as_of),
                "securities": len(securities), "securities_with_data": result.securities_with_data,
                "events": len(events), "errors": len(result.errors), "holdout": args.holdout,
                "config": asdict(config)}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    if not events.empty:
        report(run_dir, config, args.holdout)
    _logger.info("Event bench %s done: %d rows, %d errors -> %s", run_id, len(events), len(result.errors), run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
