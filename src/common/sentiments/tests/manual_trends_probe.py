"""
Manual live probe for the Google Trends adapter (real network calls, not a pytest test).

Usage:
    .venv/Scripts/python.exe src/common/sentiments/tests/manual_trends_probe.py AAPL
"""

import asyncio
import sys
from pathlib import Path

import aiohttp

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.sentiments.adapters.async_trends import AsyncTrendsAdapter
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


async def probe(ticker: str = "AAPL") -> None:
    """Run the cookie, token and summary steps for one ticker and log each result."""
    async with aiohttp.ClientSession() as session:  # fresh session: no cookie pollution
        adapter = AsyncTrendsAdapter(session=session)
        try:
            _logger.info("Cookie warm-up: %s", "ok" if await adapter._ensure_cookies() else "FAILED")
            tokens = await adapter._fetch_tokens(ticker)
            _logger.info("Explore tokens for %s: %s", ticker, sorted(tokens) if tokens else "FAILED")
            if adapter.is_rate_limited():
                _logger.warning("Google Trends is rate-limiting this IP (429)")
            if tokens:
                _logger.info("Summary: %s", await adapter.fetch_summary(ticker))
        except Exception:
            _logger.exception("Trends probe failed for %s", ticker)
        finally:
            await adapter.close()


if __name__ == "__main__":
    asyncio.run(probe(sys.argv[1] if len(sys.argv) > 1 else "AAPL"))
