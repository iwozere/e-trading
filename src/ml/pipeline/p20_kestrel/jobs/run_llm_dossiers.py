"""P20 Kestrel — scheduler entry point: LLM candidate dossier generation."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p20_kestrel.llm.dossier import run
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


from src.ml.pipeline.p20_kestrel.jobs.run_common import exit_if_all_failed, setup_run_logging


def main() -> None:
    """Generate dossiers for high-score candidates and print scheduler result."""
    setup_run_logging()
    result = run()
    _logger.info("LLM dossiers complete: %s", result)
    print(f"__SCHEDULER_RESULT__:{json.dumps(result, default=str)}")
    exit_if_all_failed(result, "dossiers_ok")


if __name__ == "__main__":
    main()
