"""
Data downloader implementation for Yahoo Finance, fetching historical market data for analysis and backtesting.

This module provides the YahooDataDownloader class for downloading historical OHLCV (Open, High, Low, Close,
Volume) data from Yahoo Finance. It supports fetching, saving, loading, and updating data for single or multiple
symbols, and is suitable for both research and production trading workflows.

Main Features:
- Download historical data for any stock or ticker from Yahoo Finance
- Save and load data as CSV files
- Update existing data files with new data
- Download data for multiple symbols in batch
- Inherits common logic from BaseDataDownloader for file management

Valid values:
- interval: '1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo'
- period: Any string like '1d', '7d', '1mo', '3mo', '6mo', '1y', '2y', etc. (used to calculate start_date/end_date)

Classes:
- YahooDataDownloader: Main class for interacting with Yahoo Finance and managing data downloads
"""

import gc
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, cast

import pandas as pd
import yfinance as yf
from curl_cffi import requests as curl_requests
from yfinance.exceptions import YFRateLimitError

from config.donotshare.donotshare import DATA_CACHE_DIR
from src.data.downloader.base_data_downloader import BaseDataDownloader
from src.model.schemas import Fundamentals, OptionalFundamentals
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

# Largest ticker list handed to one yf.download call (it starts one thread per ticker).
_MAX_BATCH_SYMBOLS = 100


class _RateLimitRecorder(logging.Handler):
    """Notices refused requests: ``yf.download`` only logs them and returns the other tickers."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.seen = False

    def emit(self, record: logging.LogRecord) -> None:
        """Remember whether a message reports a rate limit."""
        if "YFRateLimitError" in record.getMessage():
            self.seen = True

# ---------------------------------------------------------------------------
# Shared curl_cffi session
# ---------------------------------------------------------------------------
# yfinance 1.x requires a curl_cffi session (not requests.Session) because
# Yahoo Finance validates TLS fingerprints.
#
# yfinance keeps ONE process-wide YfData singleton holding the session, cookie
# and crumb, and every yf.Ticker(..., session=s) call swaps that singleton's
# session to `s`.  Handing each thread its own session therefore made worker
# threads overwrite each other's session mid-flight: a crumb minted on one
# session's cookies was sent with another session's jar, and Yahoo answered
# 401 "Invalid Crumb" (hundreds per P17 run).  All callers must share a single
# session so the cookie jar and crumb always stay matched.
_IMPERSONATE_TARGET = "chrome"

_shared_session: curl_requests.Session | None = None
_shared_session_lock = threading.Lock()


def _get_shared_session() -> curl_requests.Session:
    """
    Return the process-wide curl_cffi Session used for every yfinance call.

    Returns:
        The lazily created shared session impersonating a current Chrome build.
    """
    global _shared_session
    with _shared_session_lock:
        if _shared_session is None:
            _shared_session = curl_requests.Session(impersonate=cast(Any, _IMPERSONATE_TARGET))
            _logger.debug("Created shared curl_cffi session impersonating: %s", _IMPERSONATE_TARGET)
        return _shared_session


def get_shared_session() -> curl_requests.Session:
    """
    Public accessor for the process-wide yfinance session, for callers outside this module.

    Returns:
        The shared curl_cffi session (see ``_get_shared_session``).
    """
    return _get_shared_session()


# ---------------------------------------------------------------------------
# Partial ticker.info retry
# ---------------------------------------------------------------------------
# ticker.info merges two Yahoo calls: quoteSummary (fundamentals; every module
# carries "maxAge") and the v7 quote (price).  yfinance resets the shared crumb
# whenever ANY request gets a 4xx (e.g. a 404 for a dead symbol), so a
# concurrent quoteSummary call can fail with 401 "Invalid Crumb".  yfinance only
# logs that and returns the v7 part alone: price but no sector, float or ratios.
# Such partial info is retried once; dead symbols (no price) are not retried.
_PARTIAL_INFO_RETRY_DELAY_S = 1.0


def _is_partial_info(info: Dict[str, Any] | None) -> bool:
    """
    Tell whether ticker.info holds only the v7 quote because quoteSummary failed.

    Args:
        info: The dict returned by yf.Ticker(...).info.

    Returns:
        True when a price is present but no quoteSummary module was merged in.
    """
    return info is not None and bool(info) and "maxAge" not in info and info.get("regularMarketPrice") is not None


def _fetch_ticker_info(symbol: str) -> Dict[str, Any]:
    """
    Fetch yf.Ticker(symbol).info, retrying once when only the price part came back.

    Args:
        symbol: Ticker symbol.

    Returns:
        The info dict (possibly still partial, or empty for unknown symbols).
    """
    info = yf.Ticker(symbol, session=_get_shared_session()).info
    if not _is_partial_info(info):
        return info
    _logger.warning("%s: Yahoo returned price-only info (fundamentals call failed) — retrying once", symbol)
    time.sleep(_PARTIAL_INFO_RETRY_DELAY_S)
    # A new Ticker is needed: each one caches its first info fetch.
    retry = yf.Ticker(symbol, session=_get_shared_session()).info
    if _is_partial_info(retry):
        _logger.warning("%s: fundamentals still missing after retry — keeping price-only info", symbol)
    return retry if retry and len(retry) >= len(info) else info


class _SharedBackoff:
    """
    Process-wide rate-limit pause shared by all worker threads.

    When one thread is rate limited, every thread waits out the same pause
    instead of the others continuing to hit Yahoo and prolonging the limit.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resume_at = 0.0

    def extend(self, seconds: float) -> None:
        """Make all threads pause until at least `seconds` from now."""
        with self._lock:
            self._resume_at = max(self._resume_at, time.monotonic() + seconds)

    def wait(self) -> None:
        """Block until the current shared pause (if any) is over."""
        while True:
            with self._lock:
                remaining = self._resume_at - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(remaining)


_yahoo_rate_limit_backoff = _SharedBackoff()


# Redirect yfinance cache away from the user home directory so the app works
# regardless of which OS user (host vs Docker container) runs the process.
_yf_cache_dir = Path(DATA_CACHE_DIR) / "yfinance"
_yf_cache_dir.mkdir(parents=True, exist_ok=True)
yf.set_tz_cache_location(str(_yf_cache_dir))


class _SuppressPricesMissing(logging.Filter):
    """Downgrade yfinance 'possibly delisted' ERROR lines to DEBUG.

    yfinance raises YFPricesMissingError for date windows that contain no
    trading activity (e.g. Hurricane Sandy exchange closure, 2012-10-29/30)
    and logs them as ERROR through the standard logging system.  These are
    false positives that would otherwise fire on every pipeline run forever.
    Genuine delistings fail across *all* requested windows, not just a narrow
    holiday gap, so this filter does not mask real problems.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.ERROR and "possibly delisted" in record.getMessage():
            record.levelno = logging.DEBUG
            record.levelname = "DEBUG"
        return True


logging.getLogger("yfinance").addFilter(_SuppressPricesMissing())


class YahooDataDownloader(BaseDataDownloader):
    """
    Yahoo Finance data downloader with support for batch operations.

    Features:
    - Single ticker downloads with rate limiting
    - Batch downloads for multiple tickers (OHLCV and fundamentals)
    - Automatic rate limiting and error handling
    - Support for all Yahoo Finance intervals and periods
    """

    def __init__(self):
        """Initialize Yahoo Finance data downloader."""
        super().__init__()

    @staticmethod
    def _avg_volume_from_yf_info(info: Dict[str, Any]) -> float | None:
        """
        Extract a usable average daily volume from yfinance ``info`` payload.

        Yahoo field names vary by asset class and API version; missing volume
        here previously caused combined fundamentals to have ``market_cap`` but
        ``avg_volume=None`` whenever higher-priority providers failed.
        """
        if not info:
            return None
        for key in (
            "averageVolume",
            "averageVolume10days",
            "averageDailyVolume10Day",
        ):
            raw = info.get(key)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if val > 0:
                return val
        return None

    def _convert_debt_to_equity_ratio(self, value) -> float | None:
        """Convert Yahoo Finance debt/equity percentage to ratio format.

        Yahoo Finance returns debt/equity as percentage (e.g., 47.997)
        but we want it as ratio (e.g., 0.47997) to match FMP format.
        """
        if value is None:
            return None
        try:
            float_value = float(value)
            # Convert percentage to ratio (divide by 100)
            return float_value / 100.0
        except (ValueError, TypeError):
            return None

    def get_provider_name(self) -> str:
        """Return the canonical provider name for this downloader."""
        return "yahoo"

    def get_supported_intervals(self) -> List[str]:
        """Return list of supported intervals for Yahoo Finance."""
        return ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"]

    def get_ohlcv(
        self, symbol: str, interval: str, start_date: datetime, end_date: datetime, **_kwargs
    ) -> pd.DataFrame | None:
        """
        Download OHLCV data for a single symbol with automatic batching for large date ranges.

        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            interval: Data interval (e.g., '1d', '1h')
            start_date: Start date as datetime.datetime
            end_date: End date as datetime.datetime

        Returns:
            pd.DataFrame: OHLCV data with columns ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        """
        try:
            # Determine if we need to use batching based on interval
            max_period = self._get_max_period_for_interval(interval)
            date_range = end_date - start_date

            # Convert max_period to timedelta for comparison
            period_to_days = {"1d": 1, "7d": 7, "60d": 60, "1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730}
            max_days = period_to_days.get(max_period, 730)
            max_timedelta = timedelta(days=max_days)

            # If date range is within limits, download normally
            if date_range <= max_timedelta:
                return self._download_ohlcv_single(symbol, interval, start_date, end_date)
            else:
                # Use batching for large date ranges
                _logger.info(
                    "Date range %s exceeds yfinance limit for %s interval. Using batching.", date_range, interval
                )
                return self._download_ohlcv_batched(symbol, interval, start_date, end_date, max_period)

        except Exception:
            _logger.exception("Error downloading OHLCV data for %s:", symbol)
            raise

    def _get_max_period_for_interval(self, interval: str) -> str:
        """
        Get the maximum supported period for a given interval.

        yfinance has different limits for different intervals:
        - 1m: 7 days
        - 2m, 5m, 15m, 30m, 60m, 90m: 60 days
        - 1h: 730 days (2 years)
        - 1d, 5d, 1wk, 1mo, 3mo: unlimited (use 2y as reasonable limit)
        """
        interval_limits = {
            "1m": "7d",
            "2m": "60d",
            "5m": "60d",
            "15m": "60d",
            "30m": "60d",
            "60m": "60d",
            "90m": "60d",
            "1h": "2y",
            "1d": "2y",
            "5d": "2y",
            "1wk": "2y",
            "1mo": "2y",
            "3mo": "2y",
        }
        return interval_limits.get(interval, "2y")

    def _download_ohlcv_single(
        self, symbol: str, interval: str, start_date: datetime, end_date: datetime
    ) -> pd.DataFrame:
        """Download OHLCV data for a single request (no batching)."""
        _logger.debug("Downloading OHLCV data for %s (%s to %s)", symbol, start_date, end_date)

        ticker = yf.Ticker(symbol, session=_get_shared_session())
        try:
            df = ticker.history(start=start_date, end=end_date, interval=interval)
        except Exception as e:
            if "YFTzMissingError" in str(type(e)):
                _logger.warning("Delisted or invalid timezone for %s: returning empty DataFrame.", symbol)
                return pd.DataFrame(columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"]))
            raise e

        if df.empty:
            _logger.warning("No data returned for %s", symbol)
            return pd.DataFrame(columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"]))

        # Convert to standard format (lowercase columns, timestamp index to column)
        df = df.reset_index()
        # Lowercase
        df.columns = [str(c).lower() for c in df.columns]
        # Map yfinance names to standard
        rename_map = {
            "date": "timestamp",
            "datetime": "timestamp",  # yfinance sometimes uses 'Datetime' as index name
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "adj close": "close",
            "volume": "volume",
        }
        df = df.rename(columns=rename_map)
        # Keep only required columns if present
        cols = [c for c in ["timestamp", "open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[cols]
        # Ensure timestamp
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            if hasattr(cast(pd.Series, df["timestamp"]).dt, "tz") and cast(pd.Series, df["timestamp"]).dt.tz is not None:  # type: ignore[attr-defined]
                df["timestamp"] = cast(pd.Series, df["timestamp"]).dt.tz_convert(None)  # type: ignore[attr-defined]

        _logger.debug("Downloaded %d rows for %s", len(df), symbol)
        return cast(pd.DataFrame, df)

    def _download_ohlcv_batched(
        self, symbol: str, interval: str, start_date: datetime, end_date: datetime, max_period: str
    ) -> pd.DataFrame:
        """Download OHLCV data using batching for large date ranges."""
        batches = self._calculate_batch_dates(start_date, end_date, max_period)

        all_data: List[pd.DataFrame] = []

        for i, (batch_start, batch_end) in enumerate(batches):
            _logger.debug(
                "Downloading batch %d/%d for %s: %s to %s", i + 1, len(batches), symbol, batch_start, batch_end
            )

            try:
                batch_df = self._download_ohlcv_single(symbol, interval, batch_start, batch_end)
                if not batch_df.empty:
                    all_data.append(batch_df)
            except Exception:
                _logger.exception("Error downloading batch %d for %s:", i + 1, symbol)
                continue

        if not all_data:
            _logger.warning("No data downloaded for %s in any batch", symbol)
            return pd.DataFrame(columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"]))

        # Combine all batches
        combined_df = pd.concat(all_data, ignore_index=True)

        # Remove duplicates and sort by timestamp
        combined_df = combined_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")

        _logger.info("Downloaded %d total rows for %s across %d batches", len(combined_df), symbol, len(batches))
        return combined_df

    def get_ohlcv_batch(
        self, symbols: List[str], interval: str, start_date: datetime, end_date: datetime, **_kwargs
    ) -> Dict[str, pd.DataFrame]:
        """
        Download OHLCV data for multiple symbols in a single batch request.

        Args:
            symbols: List of stock symbols
            interval: Data interval (e.g., '1d', '1h')
            start_date: Start date as datetime.datetime
            end_date: End date as datetime.datetime

        Returns:
            Dict[str, pd.DataFrame]: Dictionary mapping symbols to OHLCV DataFrames

        Requests above ``_MAX_BATCH_SYMBOLS`` are split: ``yf.download`` starts one OS thread per ticker up
        front, so ~5,000 tickers in one call fail with "can't start new thread" (P24, every night until 2026-12).
        Each of those threads also leaves a connection and cache-database handles open until garbage collection, so
        they are collected after every batch; otherwise a shell with the usual 1,024 open-file limit runs out.
        """
        if len(symbols) > _MAX_BATCH_SYMBOLS:
            combined: Dict[str, pd.DataFrame] = {}
            for i in range(0, len(symbols), _MAX_BATCH_SYMBOLS):
                combined.update(self.get_ohlcv_batch(symbols[i : i + _MAX_BATCH_SYMBOLS], interval, start_date, end_date))
                gc.collect()
            return combined

        try:
            _logger.info("Downloading batch OHLCV data for %d symbols (%s to %s)", len(symbols), start_date, end_date)

            # Use yf.download for batch operation
            try:
                df_batch = yf.download(
                    symbols,
                    start=start_date,
                    end=end_date,
                    interval=interval,
                    group_by="ticker",
                    auto_adjust=True,  # explicit: use split/dividend-adjusted prices
                )
            except Exception as e:
                if "YFTzMissingError" in str(type(e)):
                    _logger.warning(
                        "Batch contained a delisted symbol causing YFTzMissingError. Falling back to individual downloads."
                    )
                    return self._fallback_individual_downloads(symbols, interval, start_date, end_date)
                raise e

            if df_batch is None or getattr(df_batch, "empty", True):
                _logger.debug(
                    "No data returned for batch download %s → %s (market closure or holiday)",
                    start_date.date(),
                    end_date.date(),
                )
                return {
                    symbol: pd.DataFrame(columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"]))
                    for symbol in symbols
                }

            results = {}

            # Process multi-level DataFrame
            if len(symbols) == 1:
                # Single ticker case
                df = cast(pd.DataFrame, df_batch).reset_index()

                # Handle different column structures from YFinance
                expected_columns = ["timestamp", "open", "high", "low", "close", "volume"]
                actual_columns = list(df.columns)

                _logger.debug("YFinance batch returned columns for %s: %s", symbols[0], actual_columns)

                # If we have more columns than expected, handle it gracefully
                if len(actual_columns) > len(expected_columns):
                    # YFinance sometimes returns additional columns like 'Adj Close', 'Dividends'
                    # We'll take the first 6 columns and rename them
                    df = df.iloc[:, :6]  # Take first 6 columns
                    df.columns = expected_columns
                elif len(actual_columns) == len(expected_columns):
                    # Exact match, just rename
                    df.columns = expected_columns
                else:
                    # Fewer columns than expected, this is an error
                    _logger.error(
                        "Unexpected column count for %s: expected %d, got %d",
                        symbols[0],
                        len(expected_columns),
                        len(actual_columns),
                    )
                    raise ValueError(f"Unexpected column structure for {symbols[0]}: {actual_columns}")

                df["timestamp"] = pd.to_datetime(df["timestamp"])
                results[symbols[0]] = df.dropna(subset=["close"]).reset_index(drop=True)
            else:
                # Multiple tickers case
                for symbol in symbols:
                    try:
                        # Extract data for this symbol
                        if hasattr(df_batch, "columns") and symbol in df_batch.columns.get_level_values(0):
                            df_symbol = cast(pd.DataFrame, df_batch)[symbol].reset_index()

                            # Handle different column structures from YFinance
                            expected_columns = ["timestamp", "open", "high", "low", "close", "volume"]
                            actual_columns = list(df_symbol.columns)

                            _logger.debug("YFinance batch returned columns for %s: %s", symbol, actual_columns)

                            # If we have more columns than expected, handle it gracefully
                            if len(actual_columns) > len(expected_columns):
                                # YFinance sometimes returns additional columns like 'Adj Close', 'Dividends'
                                # We'll take the first 6 columns and rename them
                                df_symbol = df_symbol.iloc[:, :6]  # Take first 6 columns
                                df_symbol.columns = expected_columns
                            elif len(actual_columns) == len(expected_columns):
                                # Exact match, just rename
                                df_symbol.columns = expected_columns
                            else:
                                # Fewer columns than expected, this is an error
                                _logger.error(
                                    "Unexpected column count for %s: expected %d, got %d",
                                    symbol,
                                    len(expected_columns),
                                    len(actual_columns),
                                )
                                raise ValueError(f"Unexpected column structure for {symbol}: {actual_columns}")

                            df_symbol["timestamp"] = pd.to_datetime(df_symbol["timestamp"])
                            # The symbols share one index: drop days this one has no price for.
                            results[symbol] = df_symbol.dropna(subset=["close"]).reset_index(drop=True)
                        else:
                            _logger.warning("No data found for %s in batch download", symbol)
                            results[symbol] = pd.DataFrame(
                                columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"])
                            )
                    except Exception:
                        _logger.exception("Error processing %s from batch download:", symbol)
                        results[symbol] = pd.DataFrame(columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"]))

            _logger.info(
                "Batch download completed. %d/%d symbols processed successfully",
                len([df for df in results.values() if not df.empty]),
                len(symbols),
            )
            return results

        except Exception:
            _logger.exception("Error in batch OHLCV download:")
            # Fallback to individual downloads
            _logger.info("Falling back to individual downloads")
            return self._fallback_individual_downloads(symbols, interval, start_date, end_date)

    def get_unadjusted_history(
        self, symbols: List[str], interval: str, start_date: datetime, end_date: datetime
    ) -> Dict[str, pd.DataFrame]:
        """
        Download prices **without** auto-adjustment, with splits and dividends (FMP increment layer, spec §10.2.2).

        A narrow method on purpose: ``get_ohlcv``/``get_ohlcv_batch`` keep ``auto_adjust=True`` for the legacy
        cache (Finding A). The frames are returned as yfinance delivers them — ``Open``, ``High``, ``Low``,
        ``Close``, ``Adj Close``, ``Volume``, ``Dividends``, ``Stock Splits`` on a tz-aware exchange-time index —
        because the caller un-adjusts the prices with exactly these actions.

        Args:
            symbols: yfinance symbols.
            interval: ``1d`` or an intraday interval (``1h``: yfinance serves about the last 730 days).
            start_date: First day (inclusive).
            end_date: Last day (exclusive, as in yfinance).

        Returns:
            ``{symbol: frame}`` for the symbols that returned at least one bar.

        Raises:
            YFRateLimitError: When Yahoo throttles; the caller decides how long to wait.
        """
        if not symbols:
            return {}
        refused = _RateLimitRecorder()
        yf_logger = logging.getLogger("yfinance")
        yf_logger.addHandler(refused)
        try:
            batch = yf.download(
                symbols,
                start=start_date,
                end=end_date,
                interval=interval,
                auto_adjust=False,
                actions=True,
                group_by="ticker",
                multi_level_index=True,
                ignore_tz=False,
                threads=False,
                progress=False,
                session=_get_shared_session(),
            )
        except YFRateLimitError:
            raise
        except Exception:
            _logger.exception("Unadjusted batch download failed for %d symbols", len(symbols))
            return {}
        finally:
            yf_logger.removeHandler(refused)
        if refused.seen:
            raise YFRateLimitError()
        if batch is None or batch.empty:
            return {}
        results: Dict[str, pd.DataFrame] = {}
        tickers = set(batch.columns.get_level_values(0))
        for symbol in symbols:
            if symbol not in tickers:
                continue
            frame = cast(pd.DataFrame, batch[symbol])
            prices = [c for c in ("Open", "High", "Low", "Close") if c in frame.columns]
            frame = frame.dropna(how="all", subset=prices)
            if not frame.empty:
                results[symbol] = frame
        return results

    def _fallback_individual_downloads(
        self, symbols: List[str], interval: str, start_date: datetime, end_date: datetime
    ) -> Dict[str, pd.DataFrame]:
        """Fallback method for individual downloads when batch fails."""
        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.get_ohlcv(symbol, interval, start_date, end_date)
            except Exception:
                _logger.exception("Fallback download failed for %s:", symbol)
                results[symbol] = pd.DataFrame(columns=cast(Any, ["timestamp", "open", "high", "low", "close", "volume"]))
        return results

    def get_fundamentals(self, symbol: str) -> OptionalFundamentals:
        """
        Get comprehensive fundamental data for a given stock using Yahoo Finance.

        Args:
            symbol: Stock symbol (e.g., 'AAPL')

        Returns:
            Fundamentals: Comprehensive fundamental data for the stock
        """
        try:
            info = _fetch_ticker_info(symbol)

            if not info:
                _logger.error("No data returned from yfinance for ticker %s", symbol)
                return Fundamentals(
                    ticker=symbol.upper(),
                    company_name="Unknown",
                    current_price=0.0,
                    market_cap=0.0,
                    pe_ratio=0.0,
                    forward_pe=0.0,
                    dividend_yield=0.0,
                    earnings_per_share=0.0,
                    data_source="Yahoo Finance",
                    last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                )

            _logger.debug("Retrieved fundamentals for %s: %s", symbol, info.get("shortName", "Unknown"))

            avg_volume = self._avg_volume_from_yf_info(info)
            fundamentals = Fundamentals(
                ticker=symbol.upper(),
                company_name=info.get("longName", "Unknown"),
                current_price=info.get("regularMarketPrice", 0.0),
                market_cap=info.get("marketCap", 0.0),
                pe_ratio=info.get("trailingPE", 0.0),
                forward_pe=info.get("forwardPE", 0.0),
                dividend_yield=info.get("dividendYield", 0.0),
                earnings_per_share=info.get("trailingEps", 0.0),
                avg_volume=avg_volume,
                price_to_book=info.get("priceToBook", None),
                return_on_equity=info.get("returnOnEquity", None),
                return_on_assets=info.get("returnOnAssets", None),
                debt_to_equity=self._convert_debt_to_equity_ratio(info.get("debtToEquity", None)),
                current_ratio=info.get("currentRatio", None),
                quick_ratio=info.get("quickRatio", None),
                revenue=info.get("totalRevenue", None),
                revenue_growth=info.get("revenueGrowth", None),
                net_income=info.get("netIncomeToCommon", None),
                net_income_growth=info.get("netIncomeGrowth", None),
                free_cash_flow=info.get("freeCashflow", None),
                operating_margin=info.get("operatingMargins", None),
                profit_margin=info.get("profitMargins", None),
                beta=info.get("beta", None),
                sector=info.get("sector", None),
                industry=info.get("industry", None),
                country=info.get("country", None),
                exchange=info.get("exchange", None),
                currency=info.get("currency", None),
                shares_outstanding=info.get("sharesOutstanding", None),
                float_shares=info.get("floatShares", None),
                short_ratio=info.get("shortRatio", None),
                payout_ratio=info.get("payoutRatio", None),
                peg_ratio=info.get("pegRatio", None),
                price_to_sales=info.get("priceToSalesTrailing12Months", None),
                enterprise_value=info.get("enterpriseValue", None),
                enterprise_value_to_ebitda=info.get("enterpriseToEbitda", None),
                data_source="Yahoo Finance",
                last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                quote_type=info.get("quoteType"),
                volume=info.get("volume") or info.get("regularMarketVolume"),
                short_pct_float=info.get("shortPercentOfFloat"),
                fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
                fifty_two_week_low=info.get("fiftyTwoWeekLow"),
                institutional_pct=info.get("heldPercentInstitutions"),
                gross_margin=info.get("grossMargins"),
                total_cash=info.get("totalCash"),
                total_debt=info.get("totalDebt"),
                operating_cashflow=info.get("operatingCashflow"),
            )

            return fundamentals

        except Exception as e:
            _logger.debug("Error getting fundamentals for %s: %s", symbol, e)
            raise

    def get_fundamentals_batch(self, symbols: List[str]) -> Dict[str, Fundamentals]:
        """
        Get fundamental data for multiple symbols using optimized batch request.
        This method minimizes individual API calls by using batch operations where possible.

        Args:
            symbols: List of stock symbols

        Returns:
            Dict[str, Fundamentals]: Dictionary mapping symbols to Fundamentals objects
        """
        try:
            _logger.info("Downloading batch fundamentals for %d symbols", len(symbols))

            # Use yf.Tickers for batch operation - this is the most efficient method
            tickers_str = " ".join(symbols)
            tickers_obj = yf.Tickers(tickers_str)

            # Get info for all tickers - access individual ticker info
            info_batch = {}
            for symbol in symbols:
                try:
                    ticker_obj = tickers_obj.tickers[symbol]
                    info_batch[symbol] = ticker_obj.info
                except Exception as e:
                    _logger.warning("Failed to get info for %s: %s", symbol, e)
                    info_batch[symbol] = None

            results = {}

            for symbol in symbols:
                try:
                    if symbol in info_batch:
                        info = info_batch[symbol]

                        if not info:
                            _logger.warning("No fundamental data for %s", symbol)
                            results[symbol] = self._create_default_fundamentals(symbol)
                            continue

                        avg_volume = self._avg_volume_from_yf_info(info)
                        results[symbol] = Fundamentals(
                            ticker=symbol.upper(),
                            company_name=info.get("longName", "Unknown"),
                            current_price=info.get("regularMarketPrice", 0.0),
                            market_cap=info.get("marketCap", 0.0),
                            pe_ratio=info.get("trailingPE", 0.0),
                            forward_pe=info.get("forwardPE", 0.0),
                            dividend_yield=info.get("dividendYield", 0.0),
                            earnings_per_share=info.get("trailingEps", 0.0),
                            avg_volume=avg_volume,
                            price_to_book=info.get("priceToBook", None),
                            return_on_equity=info.get("returnOnEquity", None),
                            return_on_assets=info.get("returnOnAssets", None),
                            debt_to_equity=self._convert_debt_to_equity_ratio(info.get("debtToEquity", None)),
                            current_ratio=info.get("currentRatio", None),
                            quick_ratio=info.get("quickRatio", None),
                            revenue=info.get("totalRevenue", None),
                            revenue_growth=info.get("revenueGrowth", None),
                            net_income=info.get("netIncomeToCommon", None),
                            net_income_growth=info.get("netIncomeGrowth", None),
                            free_cash_flow=info.get("freeCashflow", None),
                            operating_margin=info.get("operatingMargins", None),
                            profit_margin=info.get("profitMargins", None),
                            beta=info.get("beta", None),
                            sector=info.get("sector", None),
                            industry=info.get("industry", None),
                            country=info.get("country", None),
                            exchange=info.get("exchange", None),
                            currency=info.get("currency", None),
                            shares_outstanding=info.get("sharesOutstanding", None),
                            float_shares=info.get("floatShares", None),
                            short_ratio=info.get("shortRatio", None),
                            payout_ratio=info.get("payoutRatio", None),
                            peg_ratio=info.get("pegRatio", None),
                            price_to_sales=info.get("priceToSalesTrailing12Months", None),
                            enterprise_value=info.get("enterpriseValue", None),
                            enterprise_value_to_ebitda=info.get("enterpriseToEbitda", None),
                            data_source="Yahoo Finance",
                            last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            quote_type=info.get("quoteType"),
                            volume=info.get("volume") or info.get("regularMarketVolume"),
                            short_pct_float=info.get("shortPercentOfFloat"),
                            fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
                            fifty_two_week_low=info.get("fiftyTwoWeekLow"),
                            institutional_pct=info.get("heldPercentInstitutions"),
                            gross_margin=info.get("grossMargins"),
                            total_cash=info.get("totalCash"),
                            total_debt=info.get("totalDebt"),
                            operating_cashflow=info.get("operatingCashflow"),
                        )
                    else:
                        _logger.warning("Symbol %s not found in batch response", symbol)
                        results[symbol] = self._create_default_fundamentals(symbol)

                except Exception:
                    _logger.exception("Error processing fundamentals for %s:", symbol)
                    results[symbol] = self._create_default_fundamentals(symbol)

            _logger.info(
                "Batch fundamentals download completed. %d/%d symbols processed successfully",
                len([f for f in results.values() if f.company_name != "Unknown"]),
                len(symbols),
            )
            return results

        except Exception:
            _logger.exception("Error in batch fundamentals download:")
            _logger.info("Falling back to individual fundamental downloads")
            return self._fallback_individual_fundamentals(symbols)

    def get_fundamentals_batch_optimized(
        self, symbols: List[str], include_financials: bool = False
    ) -> Dict[str, Fundamentals]:
        """
        Get fundamental data for multiple symbols using the most optimized batch approach.
        This method uses only batch operations and avoids individual API calls entirely.

        Args:
            symbols: List of stock symbols
            include_financials: Whether to include detailed financial statements (may require individual calls)

        Returns:
            Dict[str, Fundamentals]: Dictionary mapping symbols to Fundamentals objects
        """
        try:
            _logger.info("Downloading optimized batch fundamentals for %d symbols", len(symbols))

            # Method 1: Use yf.download for basic info (most efficient)
            # This gets basic price and volume data in a single call
            try:
                # Get basic market data for all symbols
                basic_data = yf.download(symbols, period="1d", progress=False)
                _logger.debug("Retrieved basic market data for %d symbols", len(symbols))
            except Exception as e:
                _logger.warning("Failed to get basic market data: %s", e)
                basic_data = None

            # Method 2: Use yf.Tickers for comprehensive info
            tickers_str = " ".join(symbols)
            tickers_obj = yf.Tickers(tickers_str)

            # Get comprehensive info for all tickers - access individual ticker info
            info_batch = {}
            for symbol in symbols:
                try:
                    ticker_obj = tickers_obj.tickers[symbol]
                    info_batch[symbol] = ticker_obj.info
                except Exception as e:
                    _logger.warning("Failed to get info for %s: %s", symbol, e)
                    info_batch[symbol] = None

            results = {}

            for symbol in symbols:
                try:
                    if symbol in info_batch:
                        info = info_batch[symbol]

                        if not info:
                            _logger.warning("No fundamental data for %s", symbol)
                            results[symbol] = self._create_default_fundamentals(symbol)
                            continue

                        # Get current price from basic data if available
                        current_price = info.get("regularMarketPrice", 0.0)
                        if basic_data is not None and symbol in basic_data.columns.get_level_values(0):
                            try:
                                # Extract current price from basic data
                                symbol_data = cast(pd.DataFrame, basic_data[symbol])
                                if not symbol_data.empty:
                                    current_price = symbol_data["Close"].iloc[-1]
                            except Exception:
                                pass  # Use price from info if basic data extraction fails

                        avg_volume = self._avg_volume_from_yf_info(info)
                        results[symbol] = Fundamentals(
                            ticker=symbol.upper(),
                            company_name=info.get("longName", "Unknown"),
                            current_price=current_price,
                            market_cap=info.get("marketCap", 0.0),
                            pe_ratio=info.get("trailingPE", 0.0),
                            forward_pe=info.get("forwardPE", 0.0),
                            dividend_yield=info.get("dividendYield", 0.0),
                            earnings_per_share=info.get("trailingEps", 0.0),
                            avg_volume=avg_volume,
                            price_to_book=info.get("priceToBook", None),
                            return_on_equity=info.get("returnOnEquity", None),
                            return_on_assets=info.get("returnOnAssets", None),
                            debt_to_equity=self._convert_debt_to_equity_ratio(info.get("debtToEquity", None)),
                            current_ratio=info.get("currentRatio", None),
                            quick_ratio=info.get("quickRatio", None),
                            revenue=info.get("totalRevenue", None),
                            revenue_growth=info.get("revenueGrowth", None),
                            net_income=info.get("netIncomeToCommon", None),
                            net_income_growth=info.get("netIncomeGrowth", None),
                            free_cash_flow=info.get("freeCashflow", None),
                            operating_margin=info.get("operatingMargins", None),
                            profit_margin=info.get("profitMargins", None),
                            beta=info.get("beta", None),
                            sector=info.get("sector", None),
                            industry=info.get("industry", None),
                            country=info.get("country", None),
                            exchange=info.get("exchange", None),
                            currency=info.get("currency", None),
                            shares_outstanding=info.get("sharesOutstanding", None),
                            float_shares=info.get("floatShares", None),
                            short_ratio=info.get("shortRatio", None),
                            payout_ratio=info.get("payoutRatio", None),
                            peg_ratio=info.get("pegRatio", None),
                            price_to_sales=info.get("priceToSalesTrailing12Months", None),
                            enterprise_value=info.get("enterpriseValue", None),
                            enterprise_value_to_ebitda=info.get("enterpriseToEbitda", None),
                            data_source="Yahoo Finance",
                            last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            quote_type=info.get("quoteType"),
                            volume=info.get("volume") or info.get("regularMarketVolume"),
                            short_pct_float=info.get("shortPercentOfFloat"),
                            fifty_two_week_high=info.get("fiftyTwoWeekHigh"),
                            fifty_two_week_low=info.get("fiftyTwoWeekLow"),
                            institutional_pct=info.get("heldPercentInstitutions"),
                            gross_margin=info.get("grossMargins"),
                            total_cash=info.get("totalCash"),
                            total_debt=info.get("totalDebt"),
                            operating_cashflow=info.get("operatingCashflow"),
                        )
                    else:
                        _logger.warning("Symbol %s not found in batch response", symbol)
                        results[symbol] = self._create_default_fundamentals(symbol)

                except Exception:
                    _logger.exception("Error processing fundamentals for %s:", symbol)
                    results[symbol] = self._create_default_fundamentals(symbol)

            _logger.info(
                "Optimized batch fundamentals download completed. %d/%d symbols processed successfully",
                len([f for f in results.values() if f.company_name != "Unknown"]),
                len(symbols),
            )
            return results

        except Exception:
            _logger.exception("Error in optimized batch fundamentals download:")
            # Fallback to regular batch method
            _logger.info("Falling back to regular batch method")
            return self.get_fundamentals_batch(symbols)

    def _create_default_fundamentals(self, symbol: str) -> Fundamentals:
        """Create a default Fundamentals object for failed downloads."""
        return Fundamentals(
            ticker=symbol.upper(),
            company_name="Unknown",
            current_price=0.0,
            market_cap=0.0,
            pe_ratio=0.0,
            forward_pe=0.0,
            dividend_yield=0.0,
            earnings_per_share=0.0,
            data_source="Yahoo Finance",
            last_updated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    def _fallback_individual_fundamentals(self, symbols: List[str]) -> Dict[str, Fundamentals]:
        """Fallback method for individual fundamental downloads when batch fails."""
        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.get_fundamentals(symbol) or self._create_default_fundamentals(symbol)
            except Exception:
                _logger.exception("Fallback fundamental download failed for %s:", symbol)
                results[symbol] = self._create_default_fundamentals(symbol)
        return results

    def download_multiple_symbols(
        self,
        symbols: List[str],
        download_func: Any | None = None,
        interval: str = "1d",
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Download data for multiple symbols with rate limiting.

        Args:
            symbols: List of stock symbols
            interval: Data interval
            start_date: Start date as datetime.datetime
            end_date: End date as datetime.datetime

        Returns:
            Dict mapping symbols to DataFrames
        """

        def download_func_impl(symbol, interval, start_date, end_date):
            return self.get_ohlcv(symbol, interval, start_date, end_date)

        # Override the base method to add rate limiting between symbols
        results: dict[Any, Any] = {}
        for symbol in symbols:
            try:
                _logger.info("Processing symbol %s (%d/%d)", symbol, len(results) + 1, len(symbols))

                df = download_func_impl(symbol, interval, start_date, end_date)
                if df is not None:
                    results[symbol] = df

                # Process next symbol

            except Exception:
                _logger.exception("Error processing %s:", symbol)
                continue
        return results

    def download_multiple_symbols_batch(
        self,
        symbols: List[str],
        interval: str = "1d",
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Download data for multiple symbols using batch operations.

        Args:
            symbols: List of stock symbols
            interval: Data interval
            start_date: Start date as datetime.datetime
            end_date: End date as datetime.datetime

        Returns:
            Dict mapping symbols to DataFrames
        """
        try:
            _logger.info("Starting batch download for %d symbols", len(symbols))

            # Use batch OHLCV download
            ohlcv_data = self.get_ohlcv_batch(symbols, interval, start_date or datetime.now() - timedelta(days=365), end_date or datetime.now())

            results = {}
            for symbol, df in ohlcv_data.items():
                if df is not None:
                    results[symbol] = df

            return results
        except Exception:
            _logger.exception("Error in batch download:")
            return self.download_multiple_symbols(symbols, None, interval, start_date, end_date)

    def get_periods(self) -> list:
        return ["1d", "7d", "1mo", "3mo", "6mo", "1y", "2y"]

    def get_intervals(self) -> list:
        return ["1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h", "1d", "5d", "1wk", "1mo", "3mo"]

    def _calculate_batch_dates(self, start_date: datetime, end_date: datetime, max_period: str = "2y") -> List[tuple]:
        """
        Calculate batch dates to respect yfinance period limits.

        yfinance has different limits for different intervals:
        - 1m: 7 days
        - 2m, 5m, 15m, 30m, 60m, 90m: 60 days
        - 1h: 730 days (2 years)
        - 1d, 5d, 1wk, 1mo, 3mo: unlimited

        Args:
            start_date: Start date
            end_date: End date
            max_period: Maximum period to use for batching (default: "2y")

        Returns:
            List of (batch_start, batch_end) tuples
        """
        # Convert max_period to timedelta
        period_to_days = {"1d": 1, "7d": 7, "60d": 60, "1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730}

        max_days = period_to_days.get(max_period, 730)  # default to 2y
        max_timedelta = timedelta(days=max_days)

        batches = []
        current_start = start_date

        while current_start < end_date:
            current_end = min(current_start + max_timedelta, end_date)
            batches.append((current_start, current_end))
            current_start = current_end

        return batches

    def is_valid_period_interval(self, period, interval) -> bool:
        """
        Validate period/interval combination for yfinance.

        Since we now support batching for large periods, we accept any period
        that can be converted to a date range, and let the batching logic handle
        the actual limits during download.
        """
        # First check if interval is supported
        if interval not in self.get_intervals():
            return False

        # For periods, we now accept any period that can be parsed
        # The batching logic will handle the actual limits during download
        try:
            # Try to parse the period to see if it's valid

            if period.endswith("y"):
                years = int(period[:-1])
                if years > 0:
                    return True
            elif period.endswith("mo"):
                months = int(period[:-2])
                if months > 0:
                    return True
            elif period.endswith("w"):
                weeks = int(period[:-1])
                if weeks > 0:
                    return True
            elif period.endswith("d"):
                days = int(period[:-1])
                if days > 0:
                    return True
            else:
                # Check if it's in our supported periods list
                return period in self.get_periods()

            return True
        except (ValueError, TypeError):
            return False

    def test_connection(self) -> bool:
        """
        Test connection to Yahoo Finance by fetching data for a well-known ticker.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            _logger.info("Testing Yahoo Finance connection...")

            # Try to fetch recent data for a well-known ticker
            test_ticker = yf.Ticker("AAPL", session=_get_shared_session())
            df = test_ticker.history(period="1d", interval="1d")

            if df is not None and not df.empty:
                _logger.info("Yahoo Finance connection test successful")
                return True
            else:
                _logger.error("Yahoo Finance connection test failed: No data returned")
                return False

        except Exception as e:
            _logger.error("Yahoo Finance connection test failed: %s", e)
            return False

    def load_universe_from_screener(self, criteria: Dict[str, Any] | None = None) -> List[str]:
        """
        Load universe from screener criteria.

        Note: Yahoo Finance doesn't have a built-in screener API.
        This method returns a curated fallback list of liquid tickers suitable for trading.

        Args:
            criteria: Screening criteria (not used, provided for interface compatibility)

        Returns:
            List of ticker symbols
        """
        _logger.warning(
            "Yahoo Finance does not support screener functionality. "
            "Returning curated list of liquid tickers suitable for EMPS analysis."
        )

        # Return a curated list of liquid, volatile tickers suitable for EMPS
        fallback_tickers = [
            # Large cap tech (high liquidity)
            "AAPL",
            "MSFT",
            "GOOGL",
            "GOOG",
            "AMZN",
            "META",
            "NVDA",
            "TSLA",
            "NFLX",
            "AMD",
            # Volatile mid-caps
            "PLTR",
            "SOFI",
            "HOOD",
            "COIN",
            "RIVN",
            "LCID",
            "PLUG",
            "ROKU",
            "UBER",
            "LYFT",
            # Meme stocks (high volatility)
            "GME",
            "AMC",
            "BBBY",
            # Biotech (volatile sector)
            "MRNA",
            "BNTX",
            "NVAX",
            "PFE",
            "JNJ",
            # Energy/EV (explosive moves common)
            "FCEL",
            "BLNK",
            "CHPT",
            "QS",
            "HYLN",
            # Growth/Fintech
            "DKNG",
            "UPST",
            "AFRM",
            "SQ",
            "SHOP",
            "PYPL",
            # Additional high-volume stocks
            "SPY",
            "QQQ",
            "IWM",  # ETFs for market exposure
            "BA",
            "DIS",
            "BABA",
            "NIO",
            "INTC",
            "SNAP",
            "TWTR",
            "PINS",
        ]

        _logger.info("Returning %d curated tickers for Yahoo Finance", len(fallback_tickers))
        return fallback_tickers

    def get_company_profile(self, symbol: str) -> Dict[str, Any] | None:
        """
        Get company profile information from Yahoo Finance.

        Args:
            symbol: Stock ticker symbol

        Returns:
            Dictionary with company profile data or None if failed
        """
        try:
            info = _fetch_ticker_info(symbol)

            if not info:
                _logger.warning("No profile data for %s", symbol)
                return None

            # Map Yahoo Finance fields to common profile format
            profile = {
                "symbol": symbol.upper(),
                "companyName": info.get("longName") or info.get("shortName"),
                "exchange": info.get("exchange"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "mktCap": info.get("marketCap"),
                "marketCap": info.get("marketCap"),
                "floatShares": info.get("floatShares"),
                "volAvg": info.get("averageVolume"),
                "avgVolume": info.get("averageVolume"),
                "website": info.get("website"),
                "description": info.get("longBusinessSummary"),
                "country": info.get("country"),
                "currency": info.get("currency"),
            }

            _logger.info("Retrieved profile for %s", symbol)
            return profile

        except Exception as e:
            _logger.error("Error fetching profile for %s: %s", symbol, e)
            return None

    # ------------------------------------------------------------------
    # Options chain
    # ------------------------------------------------------------------

    def get_options_chain_full(self, symbol: str) -> pd.DataFrame:
        """
        Fetch the complete options chain across all available expirations.

        Intended to be called before market open (pipeline runs at 13:00 UTC).
        At that time, volume reflects the previous trading session and
        openInterest reflects the previous EOD settlement — i.e. yesterday's data.

        Args:
            symbol: Ticker symbol, e.g. 'SPY'.

        Returns:
            DataFrame with columns: type, expiration, strike, volume, openInterest,
            impliedVolatility, bid, ask, lastPrice, inTheMoney, contractSymbol,
            lastTradeDate.  Empty DataFrame when options are unavailable.
        """
        _KEEP_COLS = [
            "type",
            "expiration",
            "strike",
            "volume",
            "openInterest",
            "impliedVolatility",
            "bid",
            "ask",
            "lastPrice",
            "inTheMoney",
            "contractSymbol",
            "lastTradeDate",
        ]
        _RATE_LIMIT_RETRIES = 4
        _RATE_LIMIT_BASE_DELAY = 10.0  # seconds; doubles each retry (10 → 20 → 40s)

        def _fetch_with_retry(fn, label: str):
            """Call fn(), retrying on YFRateLimitError with an exponential backoff shared by all threads."""
            delay = _RATE_LIMIT_BASE_DELAY
            for attempt in range(_RATE_LIMIT_RETRIES):
                _yahoo_rate_limit_backoff.wait()
                try:
                    return fn()
                except YFRateLimitError:
                    if attempt == _RATE_LIMIT_RETRIES - 1:
                        raise
                    _logger.warning(
                        "%s: rate limited on %s — pausing all workers %.0fs (attempt %d/%d)",
                        symbol,
                        label,
                        delay,
                        attempt + 1,
                        _RATE_LIMIT_RETRIES,
                    )
                    _yahoo_rate_limit_backoff.extend(delay)
                    delay *= 2

        try:
            ticker = yf.Ticker(symbol, session=_get_shared_session())
            expirations = _fetch_with_retry(lambda: ticker.options, "options list")
            if not expirations:
                _logger.debug("%s: no options expirations available", symbol)
                return pd.DataFrame()

            frames: List[pd.DataFrame] = []
            for exp in expirations:
                try:
                    chain = _fetch_with_retry(lambda e=exp: ticker.option_chain(e), f"expiration {exp}")
                    for side, df in (("call", getattr(chain, "calls", pd.DataFrame())), ("put", getattr(chain, "puts", pd.DataFrame()))):
                        if df.empty:
                            continue
                        df = df.copy()
                        df["type"] = side
                        df["expiration"] = exp
                        frames.append(df)
                    time.sleep(0.1)
                except YFRateLimitError:
                    _logger.error("%s: rate limit exhausted for expiration %s — skipping", symbol, exp)
                except Exception:
                    _logger.warning("%s: could not fetch chain for expiration %s", symbol, exp)

            if not frames:
                return pd.DataFrame()

            combined = pd.concat(frames, ignore_index=True)
            available = [c for c in _KEEP_COLS if c in combined.columns]
            _logger.debug(
                "%s: %d contracts across %d expirations",
                symbol,
                len(combined),
                len(expirations),
            )
            return combined[available]

        except YFRateLimitError:
            _logger.error("%s: rate limit exhausted fetching options list — returning empty", symbol)
            return pd.DataFrame()
        except Exception:
            _logger.exception("%s: failed to fetch full options chain", symbol)
            return pd.DataFrame()

    def compute_options_summary(self, chain_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Aggregate a full options chain into daily put/call metrics.

        Args:
            chain_df: DataFrame returned by get_options_chain_full().

        Returns:
            Dict with put_volume, call_volume, pc_volume_ratio, put_oi, call_oi,
            pc_oi_ratio, put_iv_wavg, call_iv_wavg, n_expirations.
            Ratio fields are None when the denominator is zero.
            Empty dict when chain_df is empty.
        """
        if chain_df.empty:
            return {}

        puts = chain_df[chain_df["type"] == "put"]
        calls = chain_df[chain_df["type"] == "call"]

        put_vol = float(getattr(puts["volume"], "fillna", lambda x: puts["volume"])(0).sum())
        call_vol = float(getattr(calls["volume"], "fillna", lambda x: calls["volume"])(0).sum())
        put_oi = float(getattr(puts["openInterest"], "fillna", lambda x: puts["openInterest"])(0).sum())
        call_oi = float(getattr(calls["openInterest"], "fillna", lambda x: calls["openInterest"])(0).sum())

        def _wavg_iv(df: pd.DataFrame) -> float | None:
            oi = getattr(df["openInterest"], "fillna", lambda x: df["openInterest"])(0)
            iv = getattr(df["impliedVolatility"], "fillna", lambda x: df["impliedVolatility"])(0)
            total = float(oi.sum())
            if total > 0:
                return float((iv * oi).sum() / total)
            positive = iv[iv > 0]
            return float(positive.mean()) if not getattr(positive, "empty", True) else None

        return {
            "put_volume": put_vol,
            "call_volume": call_vol,
            "pc_volume_ratio": put_vol / call_vol if call_vol > 0 else None,
            "put_oi": put_oi,
            "call_oi": call_oi,
            "pc_oi_ratio": put_oi / call_oi if call_oi > 0 else None,
            "put_iv_wavg": _wavg_iv(puts),
            "call_iv_wavg": _wavg_iv(calls),
            "n_expirations": chain_df["expiration"].nunique(),
        }
