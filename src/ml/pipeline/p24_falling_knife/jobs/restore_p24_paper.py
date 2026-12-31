"""
P24 Falling Knife: bring back paper positions marked ``lost``.

Versions before 2026-12-31 dropped a paper position when a price correction removed its signal. This reactivates the
named ones; the next daily scan replays them from their original entry. The state file is copied to ``*.json.bak`` first.

Example::

    .venv/bin/python -m src.ml.pipeline.p24_falling_knife.jobs.restore_p24_paper --symbols DY MPT
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p24_falling_knife.config import PAPER_STATE_PATH  # noqa: E402
from src.ml.pipeline.p24_falling_knife.paper import load_state, restore_lost, save_state  # noqa: E402
from src.notification.logger import setup_logger  # noqa: E402

_logger = setup_logger(__name__)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Restore the named positions.

    Args:
        argv: Command-line arguments (default: ``sys.argv``).

    Returns:
        Exit code: 0 if every symbol was restored, else 1.
    """
    parser = argparse.ArgumentParser(description="Restore lost P24 paper positions")
    parser.add_argument("--symbols", nargs="+", required=True, help="Tickers to restore")
    parser.add_argument("--state", type=Path, default=PAPER_STATE_PATH, help="Paper state JSON")
    args = parser.parse_args(argv)
    wanted = {s.upper() for s in args.symbols}
    positions = load_state(args.state)
    restored = restore_lost(positions, wanted)
    if restored:
        shutil.copy2(args.state, args.state.with_suffix(".json.bak"))
        save_state(args.state, positions)
        _logger.info("P24 paper: restored %d position(s): %s", len(restored), ", ".join(p.key for p in restored))
    missing = wanted - {p.ticker for p in restored}
    if missing:
        _logger.warning("P24 paper: no lost position for %s in %s", ", ".join(sorted(missing)), args.state)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
