"""
Connect to the live and paper IB Gateways and show account, positions and a delayed quote.

Read-only API session: places no orders.

Usage (on the Pi):
    cd /opt/apps/e-trading && .venv/bin/python src/trading/broker/check_ibkr_conn_live_paper.py
    .venv/bin/python src/trading/broker/check_ibkr_conn_live_paper.py --host 10.0.0.4
"""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.asyncio_compat import ensure_event_loop
from src.notification.logger import setup_logger

if TYPE_CHECKING:
    # Type-check against ib_insync's types -- see ibkr_utils.py for why.
    from ib_insync import IB, Stock
else:
    ensure_event_loop()  # Py3.14: must run before import ib_async/ib_insync
    try:  # prefer maintained ib_async
        from ib_async import IB, Stock  # type: ignore[import-not-found]
    except ImportError:
        from ib_insync import IB, Stock

_logger = setup_logger(__name__)

# Dedicated clientId so the check never collides with a running bot or pipeline.
CLIENT_ID = 902
QUOTE_SYMBOL = "MSFT"


def check_instance(name: str, host: str, port: int) -> bool:
    """
    Connect to one Gateway, log its account, positions and a delayed quote.

    Returns:
        True when the connection and account lookup worked.
    """
    _logger.info("--- %s (%s:%s) ---", name, host, port)
    ib = IB()
    try:
        ib.connect(host, port, clientId=CLIENT_ID, timeout=15, readonly=True)
        ib.reqMarketDataType(3)  # delayed, free
        _logger.info("Connected, accounts %s", ib.managedAccounts())

        positions = ib.positions()
        _logger.info("Positions: %d", len(positions))
        for pos in positions:
            _logger.info("  %s: %s @ %s", pos.contract.symbol, pos.position, pos.avgCost)

        contract = Stock(QUOTE_SYMBOL, "SMART", "USD")
        ib.qualifyContracts(contract)
        ticker = ib.reqMktData(contract)
        ib.sleep(3)
        _logger.info("%s delayed last: %s (close %s)", QUOTE_SYMBOL, ticker.last, ticker.close)
        return True
    except Exception as e:
        _logger.error("%s check failed: %s: %s", name, type(e).__name__, e)
        return False
    finally:
        ib.disconnect()


def main() -> int:
    """CLI entry point; exit code 0 only when both Gateways answered."""
    parser = argparse.ArgumentParser(description="Check the live and paper IB Gateways")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--live-port", type=int, default=4001)
    parser.add_argument("--paper-port", type=int, default=4002)
    args = parser.parse_args()
    live_ok = check_instance("LIVE (read-only)", args.host, args.live_port)
    paper_ok = check_instance("PAPER", args.host, args.paper_port)
    return 0 if live_ok and paper_ok else 1


if __name__ == "__main__":
    sys.exit(main())
