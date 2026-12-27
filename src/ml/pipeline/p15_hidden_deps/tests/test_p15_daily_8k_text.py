"""Tests for the P15 daily bundle's 8-K text step (edgar_8k_text)."""

import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p15_hidden_deps import p15_daily


class _RecordingText:
    """Stand-in for Edgar8kTextDownloader: records days and deadlines, fakes per-day results."""

    def __init__(self, results: Dict[date, Dict[str, Any]]) -> None:
        self.results = results
        self.days: List[date] = []
        self.deadlines: List[Optional[float]] = []

    def download_day(self, day: date, force: bool = False, deadline: Optional[float] = None) -> Dict[str, Any]:
        self.days.append(day)
        self.deadlines.append(deadline)
        empty = {"filings": 0, "fetched": 0, "cached": 0, "failed": 0, "pending": 0, "index_missing": True}
        return self.results.get(day, empty)


def test_8k_text_walks_window_newest_first_and_sums() -> None:
    yesterday = date(2026, 12, 24)
    fake = _RecordingText(
        {
            date(2026, 12, 24): {"filings": 200, "fetched": 200, "cached": 0, "failed": 2, "pending": 0, "index_missing": False},
            date(2026, 12, 23): {"filings": 220, "fetched": 30, "cached": 150, "failed": 0, "pending": 40, "index_missing": False},
            date(2026, 12, 22): {"filings": 210, "fetched": 0, "cached": 210, "failed": 0, "pending": 0, "index_missing": False},
        }
    )
    with patch.object(p15_daily, "Edgar8kTextDownloader", return_value=fake):
        result = p15_daily._job_edgar_8k_text(yesterday, budget_seconds=60)

    assert fake.days[0] == yesterday
    assert fake.days == sorted(fake.days, reverse=True)
    assert len(fake.days) == 60  # the shared 60-day re-scan window
    assert len(set(fake.deadlines)) == 1 and fake.deadlines[0] is not None  # one budget for the whole run
    assert result == {"fetched": 230, "failed": 2, "pending": 40, "days_touched": 2}
