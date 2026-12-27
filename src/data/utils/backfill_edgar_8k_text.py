"""
One-off backfill of the EDGAR 8-K text cache.

Walks the daily 8-K index cache from ``--end`` back to ``--start`` (newest first,
so recent days become usable first) and fetches the text of every listed 8-K via
``Edgar8kTextDownloader``. Days already complete are skipped, so the script can
be stopped and restarted at any time.

Example (from the dev PC, writing to the Pi's cache mapped as R:):
    .venv/Scripts/python.exe src/data/utils/backfill_edgar_8k_text.py \
        --start 2024-11-01 --cache-dir R:/data-cache --min-interval 0.25
"""

import argparse
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.downloader.edgar_8k_text import DEFAULT_MIN_INTERVAL, Edgar8kTextDownloader
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Backfill the EDGAR 8-K text cache from the daily 8-K index.")
    parser.add_argument("--start", required=True, help="First filing date, YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="Last filing date, YYYY-MM-DD (default: yesterday UTC)")
    parser.add_argument("--cache-dir", default=None, help="Data cache root (default: DATA_CACHE_DIR)")
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL, help="Seconds between EDGAR requests")
    return parser.parse_args(argv)


def run_backfill(downloader: Edgar8kTextDownloader, start: date, end: date) -> int:
    """
    Fetch 8-K texts for every indexed day in [start, end], newest first.

    Args:
        downloader: Configured text downloader.
        start: First filing date (inclusive).
        end: Last filing date (inclusive).

    Returns:
        Number of filings that still failed (retry by re-running).
    """
    t0 = time.monotonic()
    days = fetched = failed = 0
    current = end
    while current >= start:
        summary = downloader.download_day(current)
        if not summary["index_missing"]:
            days += 1
            fetched += summary["fetched"]
            failed += summary["failed"]
            if summary["fetched"]:
                _logger.info(
                    "Backfill progress: at %s, %d days, %d filings fetched, %d failed, %.1f h elapsed",
                    current,
                    days,
                    fetched,
                    failed,
                    (time.monotonic() - t0) / 3600,
                )
        current -= timedelta(days=1)
    _logger.info("Backfill done: %d days, %d filings fetched, %d failed", days, fetched, failed)
    return failed


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point; exit code 1 when some filings failed."""
    args = _parse_args(argv)
    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else datetime.now(timezone.utc).date() - timedelta(days=1)
    downloader = Edgar8kTextDownloader(cache_dir=args.cache_dir, min_interval=args.min_interval)
    _logger.info("8-K text backfill %s → %s into %s (%.2fs between requests)", start, end, downloader.text_dir, args.min_interval)
    return 1 if run_backfill(downloader, start, end) else 0


if __name__ == "__main__":
    sys.exit(main())
