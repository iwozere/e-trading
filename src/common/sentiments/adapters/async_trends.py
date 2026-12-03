# src/common/sentiments/adapters/async_trends.py
"""
Async Google Trends adapter for sentiment indicator data collection.

Provides:
- async fetch_messages(ticker, since_ts=None, limit=200)
- async fetch_summary(ticker, since_ts=None)

Features:
- Google Trends data collection for search volume analysis
- Search volume correlation with sentiment indicators
- Geographic sentiment distribution analysis
- Related queries and trending topics analysis
"""

import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.sentiments.adapters.base_adapter import BaseSentimentAdapter
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


class AsyncTrendsAdapter(BaseSentimentAdapter):
    """
    Async Google Trends sentiment adapter.

    Supports search volume analysis, geographic distribution,
    and trending topic correlation for sentiment indicators.

    Note: This adapter uses unofficial Google Trends access methods
    and should be used carefully to respect rate limits.
    """

    # Explore-widget tokens stay valid for a while; reuse them per ticker for this long.
    TOKEN_TTL_SECONDS = 1800.0
    # After a 429, skip every Trends request for this long. Google's rate limit lasts minutes
    # to hours, so retrying inside a batch only burns the caller's per-provider timeout
    # (180 s per ticker in collect_sentiment_async) and returns nothing anyway.
    RATE_LIMIT_COOLDOWN_SECONDS = 900.0

    def __init__(
        self,
        name: str = "trends",
        session: aiohttp.ClientSession | None = None,
        concurrency: int = 1,
        rate_limit_delay: float = 2.0,
        max_retries: int = 2,
    ):
        super().__init__(name, concurrency, rate_limit_delay)
        self._session = session
        self.max_retries = max_retries
        # ticker -> (widget id -> {"token", "request"}, expiry epoch seconds). The tokens are
        # issued for one keyword, so they must never be shared between tickers.
        self._tokens: dict[str, tuple[dict[str, Any], float]] = {}
        self._rate_limited_until: float = 0.0
        self._cookies_fetched = False
        self._cookie_lock = asyncio.Lock()
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        ]
        self._analyzer: Optional[Any] = None  # Lazy load

    async def _get_session(self):
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(headers={"User-Agent": self.user_agents[0]})
        return self._session

    async def _ensure_cookies(self):
        async with self._cookie_lock:
            if self._cookies_fetched:
                return True
            session = await self._get_session()
            try:
                # Visit the main page to get NID cookies etc.
                async with session.get("https://trends.google.com/?geo=US", timeout=aiohttp.ClientTimeout(total=10)) as r:
                    if r.status == 200:
                        self._cookies_fetched = True
                        return True
            except (aiohttp.ClientError, TimeoutError) as e:
                _logger.debug("Trends cookie warm-up failed: %s", e)
            return False

    def is_rate_limited(self) -> bool:
        """True while the post-429 cooldown is running (all requests are skipped)."""
        return time.time() < self._rate_limited_until

    async def _get_data(self, url: str, params: dict, referer: str) -> dict | None:
        if self.is_rate_limited():
            return None
        session = await self._get_session()
        if not self._cookies_fetched:
            await self._ensure_cookies()

        headers = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": referer,
            "X-Requested-With": "XMLHttpRequest",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-origin",
            "DNT": "1",
        }

        for attempt in range(self.max_retries + 1):
            try:
                async with session.get(url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        text = (await resp.text()).strip()
                        if text.startswith(")]}'"):
                            text = text[5:].strip()
                        return json.loads(text)
                    if resp.status == 429:
                        self._rate_limited_until = time.time() + self.RATE_LIMIT_COOLDOWN_SECONDS
                        _logger.warning(
                            "Google Trends rate limit (429); skipping Trends for %.0f minutes",
                            self.RATE_LIMIT_COOLDOWN_SECONDS / 60,
                        )
                        return None
                    if resp.status == 400:
                        _logger.warning("Trends 400 at %s", url)
                        return None
            except Exception as e:
                _logger.debug("Trends error: %s", e)
                await asyncio.sleep(5)
        return None

    async def _fetch_tokens(self, ticker: str) -> dict[str, Any] | None:
        """Return the explore-widget tokens for ``ticker`` (cached per ticker), or None."""
        cached = self._tokens.get(ticker.upper())
        if cached and time.time() < cached[1]:
            return cached[0]

        data = await self._get_data(
            "https://trends.google.com/trends/api/explore",
            {
                "hl": "en-US",
                "tz": 0,
                "req": json.dumps(
                    {
                        "comparisonItem": [{"keyword": ticker.upper(), "geo": "US", "time": "now 7-d"}],
                        "category": 0,
                        "property": "",
                    },
                    separators=(",", ":"),
                ),
            },
            f"https://trends.google.com/trends/explore?geo=US&q={ticker.upper()}",
        )
        if data and "widgets" in data:
            tokens = {
                w["id"]: {"token": w["token"], "request": w.get("request")} for w in data["widgets"] if "token" in w
            }
            self._tokens[ticker.upper()] = (tokens, time.time() + self.TOKEN_TTL_SECONDS)
            return tokens
        return None

    async def fetch_messages(self, ticker: str, since_ts: int | None = None, limit: int = 100) -> List[Dict]:
        tokens = await self._fetch_tokens(ticker)
        if not tokens:
            return []

        widget = tokens.get("TIMESERIES")
        if not widget or "token" not in widget:
            return []

        data = await self._get_data(
            "https://trends.google.com/trends/api/widgetdata/multiline",
            {
                "hl": "en-US",
                "tz": 0,
                "req": json.dumps(widget["request"], separators=(",", ":")),
                "token": widget["token"],
            },
            f"https://trends.google.com/trends/explore?geo=US&q={ticker.upper()}",
        )

        messages = []
        if data and "default" in data:
            for pt in data["default"].get("timelineData", [])[-limit:]:
                messages.append(
                    {
                        "id": f"trends_{pt.get('time')}",
                        "body": f"Search interest for {ticker}",
                        "created_at": datetime.fromtimestamp(int(pt.get("time", 0))).isoformat()
                        if pt.get("time")
                        else "",
                        "search_volume": pt.get("value", [0])[0],
                        "provider": "trends",
                    }
                )
        return messages

    async def fetch_summary(self, ticker: str, since_ts: int | None = None) -> Dict:
        # Lazy load analyzer
        if self._analyzer is None:
            from src.common.sentiments.processing.heuristic_analyzer import HeuristicSentimentAnalyzer

            self._analyzer = HeuristicSentimentAnalyzer(signal_class=self.signal_class)

        msgs = await self.fetch_messages(ticker, limit=50)
        if not msgs and self.is_rate_limited():
            # Report it as an error so the aggregator treats Trends as unavailable for this
            # ticker rather than as a real "zero search interest" reading.
            return {"error": "rate_limited", "mentions": 0, "sentiment_score": 0.0, "provider": "trends"}
        volume = sum(m.get("search_volume", 0) for m in msgs)

        # Simple trend direction
        direction = 0
        if len(msgs) > 10:
            recent = sum(m["search_volume"] for m in msgs[-5:]) / 5
            older = sum(m["search_volume"] for m in msgs[-10:-5]) / 5
            direction = 1 if recent > older else -1 if recent < older else 0

        return {
            "mentions": len(msgs),
            "sentiment_score": direction * 0.2,  # Basics
            "total_search_volume": volume,
            "trend_direction": direction,
            "provider": "trends",
            "timestamp": datetime.now(UTC).isoformat(),
        }

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
