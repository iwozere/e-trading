"""Earnings calendar — fetches upcoming earnings dates from Finnhub and caches them per window."""

import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests

from src.ml.pipeline.p05_ai_selector.config import EARNINGS_CACHE_DIR
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

# FMP's calendar (used until 2026-12) needs a higher plan for date ranges; its old path returned 404 for months.
_FINNHUB_CALENDAR_URL = "https://finnhub.io/api/v1/calendar/earnings"
_CACHE_TTL_HOURS = 24

try:
    from config.donotshare.donotshare import FINNHUB_API_KEY
except ImportError:
    FINNHUB_API_KEY = None


class EarningsCalendar:
    """Fetches and caches the market-wide earnings calendar."""

    def __init__(self, api_key: str | None = None, cache_dir: Path | None = None):
        self._api_key = api_key or FINNHUB_API_KEY
        self._cache_dir = cache_dir or EARNINGS_CACHE_DIR

    def get_earnings_within_days(
        self,
        tickers: List[str],
        as_of_date: date,
        window_days: int = 7,
    ) -> Dict[str, date]:
        """
        Return {ticker: earnings_date} for tickers with earnings within window_days.

        Args:
            tickers: List of ticker symbols to check.
            as_of_date: Reference date.
            window_days: Number of calendar days ahead to scan.

        Returns:
            Dict mapping ticker → nearest earnings date (may be empty on failure).
        """
        end_date = as_of_date + timedelta(days=window_days)
        calendar_df = self._get_calendar(as_of_date, end_date)
        if calendar_df.empty:
            return {}

        ticker_set = set(t.upper() for t in tickers)
        result: Dict[str, date] = {}
        for _, row in calendar_df.iterrows():
            symbol = str(row.get("symbol", "")).upper()
            if symbol not in ticker_set:
                continue
            try:
                earnings_date = date.fromisoformat(str(row["date"])[:10])
                if as_of_date <= earnings_date <= end_date:
                    if symbol not in result or earnings_date < result[symbol]:
                        result[symbol] = earnings_date
            except (ValueError, TypeError):
                pass

        _logger.info(
            "EarningsCalendar: %d tickers have earnings within %d days of %s",
            len(result),
            window_days,
            as_of_date,
        )
        return result

    def _get_calendar(self, start: date, end: date) -> pd.DataFrame:
        """Return cached or freshly fetched calendar for the given date range."""
        # Both dates are in the key: P05 and the position manager ask for different windows.
        cache_key = f"{start.isoformat()}_{end.isoformat()}.csv.gz"
        cache_file = self._cache_dir / cache_key

        if self._is_cache_fresh(cache_file):
            _logger.debug("EarningsCalendar: cache hit for %s", cache_key)
            try:
                return pd.read_csv(cache_file, compression="gzip")
            except Exception:
                _logger.exception("EarningsCalendar: error reading cache %s", cache_file)

        df, complete = self._fetch_calendar(start, end)
        if complete and not df.empty:
            self._write_cache(cache_file, df)
        return df

    def _fetch_calendar(self, start: date, end: date) -> Tuple[pd.DataFrame, bool]:
        """
        Fetch the market-wide earnings calendar from Finnhub, one request per day.

        Finnhub cuts long answers, so a busy week in one request would lose names.

        Args:
            start: First day (inclusive).
            end: Last day (inclusive).

        Returns:
            Rows with at least ``symbol`` and ``date``, and whether every day was fetched.
        """
        if not self._api_key:
            _logger.warning("EarningsCalendar: no Finnhub API key — returning empty")
            return pd.DataFrame(), False
        rows: List[Dict[str, Any]] = []
        failed: List[str] = []
        for offset in range((end - start).days + 1):
            day = (start + timedelta(days=offset)).isoformat()
            try:
                resp = requests.get(
                    _FINNHUB_CALENDAR_URL,
                    params={"from": day, "to": day},
                    headers={"X-Finnhub-Token": self._api_key},
                    timeout=30,
                )
                resp.raise_for_status()
                rows.extend(resp.json().get("earningsCalendar") or [])
            except (requests.exceptions.RequestException, ValueError, AttributeError) as exc:
                _logger.debug("EarningsCalendar: %s failed: %s", day, exc)
                failed.append(day)
        if failed:
            _logger.error("EarningsCalendar: Finnhub did not serve %s — earnings dates are incomplete", ", ".join(failed))
        return pd.DataFrame(rows), not failed

    def _is_cache_fresh(self, cache_file: Path) -> bool:
        """Return True if the cache file exists and was written within the TTL."""
        if not cache_file.exists():
            return False
        import time

        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
        return age_hours < _CACHE_TTL_HOURS

    def _write_cache(self, cache_file: Path, df: pd.DataFrame) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_file, index=False, compression="gzip")
        _logger.debug("EarningsCalendar: cached %d rows to %s", len(df), cache_file)
