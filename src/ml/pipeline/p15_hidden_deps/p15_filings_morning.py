"""
P15 morning filings: cache yesterday's Form 4 and 13D/G filings before P17 runs.

P18's daily scan did this at 07:00 UTC as a side effect. P18 was stopped on 2026-12-30, and the P15 daily bundle
runs only at 13:00 UTC: too late for P17 (08:00), and a full day of Form 4 filings (~4 min) would not fit safely
into the bundle's 600 s timeout. The bundle keeps its own steps and finds the files already cached.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p15_hidden_deps import p15_daily


def main() -> None:
    """Fill the Form 4 and 13D/G caches up to yesterday and emit a structured scheduler result."""
    p15_daily._setup_file_logging()
    yesterday = p15_daily._yesterday_utc().date()
    jobs = {
        "edgar_form4": p15_daily._run_job("edgar_form4", lambda: p15_daily._job_edgar_form4(yesterday)),
        "edgar_13dg": p15_daily._run_job("edgar_13dg", lambda: p15_daily._job_edgar_13dg(yesterday)),
    }
    failed = sum(1 for r in jobs.values() if not r["success"])
    summary = {"success": failed == 0, "bundle": "p15_filings_morning", "date": str(yesterday), "jobs_failed": failed, "jobs": jobs}
    print(f"__SCHEDULER_RESULT__:{json.dumps(summary)}")


if __name__ == "__main__":
    main()
