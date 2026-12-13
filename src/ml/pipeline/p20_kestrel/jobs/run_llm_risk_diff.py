"""P20 Kestrel — scheduler entry point: LLM 10-K/Q risk factor diff."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p20_kestrel.llm.risk_diff import run
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


from src.ml.pipeline.p20_kestrel.jobs.run_common import exit_if_all_failed, setup_run_logging


def main() -> None:
    """Run the LLM risk diff job and print scheduler result."""
    setup_run_logging()
    result = run()
    _logger.info("LLM risk diff complete: %s", result)
    print(f"__SCHEDULER_RESULT__:{json.dumps(result, default=str)}")
    exit_if_all_failed(result, "diffs_ok")


if __name__ == "__main__":
    main()
