"""
Check that the LIVE IB Gateway rejects orders (READ_ONLY_API=yes).

Sends a BUY 1 AAPL limit order at $1.00 — far below the market, so it cannot fill even if
read-only protection is off — and reports whether the Gateway blocked it. If the order is
accepted, it is cancelled immediately and the check FAILS.

Usage (on the Pi):
    cd /opt/apps/e-trading && .venv/bin/python src/trading/broker/check_ibkr_live_readonly.py
    .venv/bin/python src/trading/broker/check_ibkr_live_readonly.py --host 10.0.0.4 --port 4001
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
    from ib_insync import IB, LimitOrder, Stock
else:
    ensure_event_loop()  # Py3.14: must run before import ib_async/ib_insync
    try:  # prefer maintained ib_async
        from ib_async import IB, LimitOrder, Stock  # type: ignore[import-not-found]
    except ImportError:
        from ib_insync import IB, LimitOrder, Stock

_logger = setup_logger(__name__)

# A dedicated clientId so the check never collides with a running bot or pipeline.
CLIENT_ID = 901
# IBKR error 321 text when the API is in read-only mode.
READ_ONLY_MARKER = "Read-Only"
BLOCKED_STATUSES = {"Cancelled", "ApiCancelled", "Inactive"}


def check_read_only(host: str, port: int, wait_seconds: float = 5.0) -> bool:
    """
    Place an unfillable test order and report whether the Gateway blocked it.

    Args:
        host: Gateway host.
        port: Gateway API port (live = 4001).
        wait_seconds: How long to wait for the Gateway's verdict.

    Returns:
        True when the order was blocked (read-only protection active).
    """
    ib = IB()
    try:
        ib.connect(host, port, clientId=CLIENT_ID, timeout=15)
        _logger.info("Connected to %s:%s, accounts %s", host, port, ib.managedAccounts())

        trade = ib.placeOrder(Stock("AAPL", "SMART", "USD"), LimitOrder("BUY", 1, 1.00))
        waited = 0.0
        while waited < wait_seconds and trade.orderStatus.status not in BLOCKED_STATUSES:
            ib.sleep(0.5)
            waited += 0.5

        messages = " | ".join(entry.message for entry in trade.log if entry.message)
        if trade.orderStatus.status in BLOCKED_STATUSES or READ_ONLY_MARKER in messages:
            _logger.info("PASS: read-only protection is active, the order was blocked (%s)", messages or trade.orderStatus.status)
            return True

        _logger.error("FAIL: the Gateway accepted the order (status %s); cancelling it now", trade.orderStatus.status)
        ib.cancelOrder(trade.order)
        ib.sleep(2)
        _logger.error("Order status after cancel: %s. Check TWS/IBKR for open orders.", trade.orderStatus.status)
        return False
    finally:
        ib.disconnect()


def main() -> int:
    """CLI entry point; exit code 0 = protected, 1 = not protected or no connection."""
    parser = argparse.ArgumentParser(description="Verify the live IB Gateway is read-only")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4001)
    args = parser.parse_args()
    try:
        return 0 if check_read_only(args.host, args.port) else 1
    except Exception:
        _logger.exception("Read-only check could not run against %s:%s", args.host, args.port)
        return 1


if __name__ == "__main__":
    sys.exit(main())
