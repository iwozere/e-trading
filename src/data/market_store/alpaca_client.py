"""
A small Alpaca REST client for the market data store: assets, raw daily bars and corporate actions.

``AlpacaDataDownloader`` stays the general downloader. This job needs whole-universe requests with several hundred
symbols, page tokens and the raw event records, which that class does not offer.
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Iterable
from datetime import date, datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from src.data.market_store import config
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

_RETRY_STATUS = {429, 500, 502, 503, 504}
_BAR_FIELDS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vw": "vwap", "n": "trade_count"}
_INVALID_SYMBOL = re.compile(r"invalid symbol: ([^\s\"]+)")
#: A daily bar is stamped with midnight of its session here.
_NEW_YORK = ZoneInfo("America/New_York")
BAR_COLUMNS = ["symbol", "date", *_BAR_FIELDS.values()]


class AlpacaError(RuntimeError):
    """Alpaca refused a request or stayed unavailable."""


class AlpacaClient:
    """Paced, retrying access to the endpoints the store needs."""

    def __init__(self, key: str, secret: str, session: Optional[requests.Session] = None,
                 requests_per_minute: int = config.REQUESTS_PER_MINUTE, attempts: int = 5,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        """
        Args:
            key: API key id.
            secret: API secret.
            session: HTTP session (injectable for tests).
            requests_per_minute: Own limit, below the account's 200.
            attempts: Tries per request.
            sleep: Sleep function.
            clock: Monotonic clock.
        """
        self._session = session or requests.Session()
        self._session.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self._limit = requests_per_minute
        self._attempts = attempts
        self._sleep = sleep
        self._clock = clock
        self._sent: deque[float] = deque()
        self.requests = 0

    @classmethod
    def from_config(cls) -> "AlpacaClient":
        """
        Build the client from the project configuration.

        Raises:
            AlpacaError: The keys are not configured.
        """
        from config.donotshare.donotshare import ALPACA_API_KEY, ALPACA_SECRET_KEY

        if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
            raise AlpacaError("ALPACA_API_KEY and ALPACA_SECRET_KEY are not configured")
        return cls(ALPACA_API_KEY, ALPACA_SECRET_KEY)

    def assets(self) -> pd.DataFrame:
        """
        Return the US listings outside the OTC market, active and inactive.

        Returns:
            Columns ``symbol``, ``name``, ``exchange``, ``listed`` (True while the listing is active).
        """
        error: Optional[AlpacaError] = None
        for base in config.TRADING_APIS:
            try:
                rows = self._get(f"{base}/v2/assets", {"asset_class": "us_equity"})
                break
            except AlpacaError as exc:
                error = exc
        else:
            raise AlpacaError(f"asset list unavailable: {error}")
        frame = pd.DataFrame(rows, columns=["symbol", "name", "exchange", "status"])
        frame = frame[~frame["exchange"].isin(config.EXCLUDED_EXCHANGES)]
        # Some delisted securities are listed under their CUSIP, which the data API refuses.
        frame = frame[frame["symbol"].str.fullmatch(r"[A-Z]+(\.[A-Z]+)*")]
        frame["listed"] = frame["status"] == "active"
        frame = frame.sort_values("listed", ascending=False).drop_duplicates("symbol")
        return frame.drop(columns="status").sort_values("symbol", ignore_index=True)

    def daily_bars(self, symbols: Iterable[str], start: date, end: date) -> pd.DataFrame:
        """
        Return raw daily bars. Alpaca follows ticker changes: a new ticker also returns the days before the change.

        Args:
            symbols: Alpaca symbols (``BRK.B``).
            start: First day.
            end: Last day (inclusive). Its session must be over, or its bar is not final.
        """
        wanted = sorted(set(symbols))
        rows: list[dict[str, Any]] = []
        for at in range(0, len(wanted), config.SYMBOLS_PER_REQUEST):
            rows += self._batch_bars(wanted[at:at + config.SYMBOLS_PER_REQUEST], start, end)
        frame = pd.DataFrame(rows, columns=["symbol", "t", *_BAR_FIELDS]).rename(columns=_BAR_FIELDS)
        # The stamp is midnight in New York, so its local date is the session.
        frame["date"] = pd.to_datetime(frame.pop("t"), utc=True).dt.tz_convert("America/New_York").dt.date
        return frame[BAR_COLUMNS].astype({c: float for c in _BAR_FIELDS.values()})

    def _batch_bars(self, symbols: list[str], start: date, end: date) -> list[dict[str, Any]]:
        """Read one batch. Alpaca refuses the whole batch for one unknown symbol, so that symbol is dropped."""
        # A plain date means the end of that day, which the free plan refuses as "recent SIP data" for the whole evening. The bar's
        # own stamp is old enough by then and still includes the bar, with the trades of the full day.
        last = datetime(end.year, end.month, end.day, tzinfo=_NEW_YORK).isoformat()
        left = list(symbols)
        while left:
            params = {"symbols": ",".join(left), "timeframe": "1Day", "start": start.isoformat(), "end": last, "feed": "sip",
                      "adjustment": "raw", "limit": config.BARS_PER_PAGE}
            try:
                return [{"symbol": symbol, **bar} for page in self._pages(f"{config.DATA_API}/v2/stocks/bars", params)
                        for symbol, bars in (page.get("bars") or {}).items() for bar in bars]
            except AlpacaError as exc:
                refused = _INVALID_SYMBOL.search(str(exc))
                if refused is None or refused.group(1) not in left:
                    raise
                _logger.warning("Alpaca does not accept the symbol %s, left out", refused.group(1))
                left.remove(refused.group(1))
        return []

    def corporate_actions(self, start: date, end: date) -> dict[str, list[dict[str, Any]]]:
        """Return all corporate actions *processed* between ``start`` and ``end``, by Alpaca's type name."""
        out: dict[str, list[dict[str, Any]]] = {}
        params = {"start": start.isoformat(), "end": end.isoformat(), "limit": config.EVENTS_PER_PAGE}
        for page in self._pages(f"{config.DATA_API}/v1/corporate-actions", params):
            for kind, rows in (page.get("corporate_actions") or {}).items():
                out.setdefault(kind, []).extend(rows)
        return out

    def _pages(self, url: str, params: dict[str, Any]) -> Iterable[dict[str, Any]]:
        token: Optional[str] = None
        while True:
            page = self._get(url, {**params, "page_token": token} if token else params)
            yield page
            token = page.get("next_page_token")
            if not token:
                return

    def _get(self, url: str, params: dict[str, Any]) -> Any:
        problem = ""
        for attempt in range(1, self._attempts + 1):
            self._pace()
            try:
                response = self._session.get(url, params=params, timeout=60)
            except requests.RequestException as exc:
                problem = type(exc).__name__
            else:
                if response.status_code == 200:
                    return response.json()
                problem = f"HTTP {response.status_code}: {response.text[:200]}"
                if response.status_code not in _RETRY_STATUS:
                    raise AlpacaError(f"{url}: {problem}")
            if attempt < self._attempts:
                wait = min(60.0, 2.0 ** attempt)
                _logger.warning("Alpaca request failed (%s), attempt %d of %d, waiting %.0f s", problem, attempt, self._attempts, wait)
                self._sleep(wait)
        raise AlpacaError(f"{url}: {problem} after {self._attempts} attempts")

    def _pace(self) -> None:
        now = self._clock()
        while self._sent and now - self._sent[0] >= 60.0:
            self._sent.popleft()
        if len(self._sent) >= self._limit:
            self._sleep(60.0 - (now - self._sent[0]))
            self._sent.popleft()
        self._sent.append(self._clock())
        self.requests += 1
