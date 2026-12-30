"""Tests for the P15 morning filings job."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pipeline.registry import get_by_name
from src.ml.pipeline.p15_hidden_deps import p15_daily, p15_filings_morning


def test_fills_form4_and_13dg_up_to_yesterday(capsys) -> None:
    """Both caches are filled for yesterday, and one failing step is reported."""
    yesterday = datetime(2026, 12, 29, tzinfo=timezone.utc)
    with (
        patch.object(p15_daily, "_setup_file_logging"),
        patch.object(p15_daily, "_yesterday_utc", return_value=yesterday),
        patch.object(p15_daily, "_job_edgar_form4", return_value={"rows": 5}) as form4,
        patch.object(p15_daily, "_job_edgar_13dg", side_effect=RuntimeError("down")) as dg,
    ):
        p15_filings_morning.main()
    form4.assert_called_once_with(yesterday.date())
    dg.assert_called_once_with(yesterday.date())
    result = json.loads(capsys.readouterr().out.split("__SCHEDULER_RESULT__:")[1])
    assert (result["success"], result["jobs_failed"]) == (False, 1)


def test_p18_is_stopped_and_the_morning_job_runs_before_p17() -> None:
    """P18 no longer runs; its filing download is replaced by a job ahead of P17's 08:00 start."""
    for name in ("P18 Institutional Flow Daily", "P18 Quarterly Consensus Backfill"):
        spec = get_by_name(name)
        assert spec is not None and not spec.enabled
    morning = get_by_name("P15 Morning Filings")
    assert morning is not None and morning.enabled and morning.cron.startswith("0 7 ")
