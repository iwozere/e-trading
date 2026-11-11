"""
Event bench — CLI: earnings-call text-change features and their report on an existing bench run.

Examples::

    # features once per vintage (cached), then the report for a train/upper-bound run
    .venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_transcripts.py --run-dir results/event_bench/20261110-ch12

The holdout period is never reported here: a transcript setup reaches the holdout only after it is frozen on train.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.fmp_pipeline.datamanager_adapter.fmp_store import FmpStore  # noqa: E402
from src.ml.research.event_bench.config import DEFAULT_DATA_ROOT, RESULTS_DIR, TRAIN, UPPER_BOUND, BenchConfig  # noqa: E402
from src.ml.research.event_bench.report import build_report, transcript_setups  # noqa: E402
from src.ml.research.event_bench.transcripts import TranscriptParams, add_quintiles, compute_features, match_calls  # noqa: E402
from src.notification.logger import setup_logger  # noqa: E402

_logger = setup_logger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Event bench: earnings-call text-change setups")
    parser.add_argument("--run-dir", type=Path, required=True, help="Bench run whose events.parquet is used")
    parser.add_argument("--features", type=Path, default=None, help="Feature cache (default results/event_bench/transcripts/)")
    parser.add_argument("--recompute", action="store_true", help="Recompute the features even if cached")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--vintage", default=None)
    return parser.parse_args(argv)


def load_features(store: FmpStore, path: Path, recompute: bool, workers: Optional[int]) -> pd.DataFrame:
    """Cached features, computed on first use."""
    if path.exists() and not recompute:
        return pd.read_parquet(path)
    _logger.info("Computing transcript features from %s", store.dir)
    features = compute_features(store.dir, TranscriptParams(), workers=workers)
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path, index=False)
    _logger.info("Transcript features: %d calls -> %s", len(features), path)
    return features


def coverage_lines(events: pd.DataFrame) -> str:
    """Markdown table: share of post-report events with a matched call, by period."""
    post = events[events["kind"] == "post"]
    lines = ["| period | reports | matched call | with previous call | with dsim |", "|---|---:|---:|---:|---:|"]
    for period, part in post.groupby("period"):
        lines.append(f"| {period} | {len(part)} | {part['call_date'].notna().mean():.0%} | "
                     f"{part['sim_prev'].notna().mean():.0%} | {part['dsim'].notna().mean():.0%} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Compute or load features, join them to the run's events and write the report; return the exit code."""
    args = parse_args(argv)
    store = FmpStore(args.data_root, args.vintage)
    path = args.features or RESULTS_DIR / "transcripts" / f"features_{store.vintage}.parquet"
    features = load_features(store, path, args.recompute, args.workers)
    events = pd.read_parquet(args.run_dir / "events.parquet")
    events = events[events["period"].isin([TRAIN, UPPER_BOUND])]
    events = add_quintiles(match_calls(events, features), features)
    events.to_parquet(args.run_dir / "events_transcripts.parquet", index=False)
    title = f"Event bench — earnings-call text change ({args.run_dir.name})"
    report = build_report(events, transcript_setups(), BenchConfig().horizons, [TRAIN, UPPER_BOUND], title)
    report = report.replace("\n## ", f"\n## Call coverage\n\n{coverage_lines(events)}\n\n## ", 1)
    out = args.run_dir / "report_transcripts.md"
    out.write_text(report, encoding="utf-8")
    _logger.info("Transcript report written: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
