"""Constants and locations of the central market data store (docs/market-data-store-design.md)."""

from __future__ import annotations

from pathlib import Path

STORE_DIR_NAME = "market-store"
DATA_API = "https://data.alpaca.markets"
#: Tried in order: a free key belongs to a paper account, a funded one to the live API.
TRADING_APIS = ("https://paper-api.alpaca.markets", "https://api.alpaca.markets")

#: The free plan allows 200 requests a minute, shared by everything that uses the account.
REQUESTS_PER_MINUTE = 150
SYMBOLS_PER_REQUEST = 200
BARS_PER_PAGE = 10_000
EVENTS_PER_PAGE = 1_000

#: Listings that are not stored: their trades are not part of the consolidated feed.
EXCLUDED_EXCHANGES = ("OTC",)
#: Our ids for securities the FMP vintage does not know; far above the ids of FMP (20,000) and EODHD (1,000,000).
NEW_ID_OFFSET = 5_000_000

#: Sessions read again every night, so late corrections are picked up.
REREAD_SESSIONS = 5
#: Minutes after the close before a session counts as final (the free plan refuses data newer than 15 minutes).
CLOSE_DELAY_MINUTES = 20
#: Alpaca filters events by *processing* date. A dividend is processed on its payment date, often weeks after the
#: ex-date, so the window must reach far ahead or the ex-date passes unnoticed.
EVENT_DAYS_BACK = 10
EVENT_DAYS_AHEAD = 400

#: Share of the securities that traded in each of the previous three sessions that must trade again.
MIN_COVERAGE = 0.98

SOURCE_ALPACA = "alpaca"
SOURCE_YAHOO = "yahoo"
#: Bar flag: the vendor sent a bar for a day without a trade; its prices are not trades.
FLAG_NO_TRADES = 1
#: Bar flag, only in ``MarketStore.prices``: Alpaca lacked closing trades that day, the close is Yahoo's.
FLAG_CLOSE_FROM_YAHOO = 2

#: A hold is reported once it has been open for this many nights, then again every ``ALERT_REPEAT_DAYS``.
ALERT_AFTER_NIGHTS = 2
ALERT_REPEAT_DAYS = 7
ALERT_CHANNELS = ("telegram", "email")

YAHOO_BATCH = 100
#: Tickers per night. Yahoo refused requests after about 9,900 tickers in 26 minutes (Pi, 2026-12-30), and other pipelines
#: need Yahoo in the same hour. All 12,000 common shares take 4 nights, within the ``REREAD_SESSIONS`` window, so no day is missing.
YAHOO_TICKERS_PER_NIGHT = 3_000
#: Every ticker asked for has traded; fewer answers than this share mean that the download failed without an error.
MIN_YAHOO_ANSWERS = 0.95
YAHOO_TIME_BUDGET_S = 2_400.0
#: The first fill has no time limit from the scheduler.
YAHOO_FIRST_FILL_BUDGET_S = 5_400.0
#: Closes of the two sources may differ by this much (median of ``COMPARE_SESSIONS``) before a security counts as doubtful.
PRICE_TOLERANCE = 0.02
#: One session alone must differ by this much: the sources define the close differently, which shows on thinly traded shares.
SINGLE_DAY_TOLERANCE = 0.10
COMPARE_SESSIONS = 5
#: A close counts as different on one day from here. On a normal day 0 or 1 of 7,300 closes are; on 2026-12-17, when Alpaca
#: lacked closing trades of Nasdaq shares, it was 50.
DAY_TOLERANCE = 0.003
#: Share of different closes that makes a whole day doubtful, and the least number of them.
MAX_DIFFERENT_SHARE = 0.001
MIN_DIFFERENT = 3
#: Yahoo rounds many closes to whole cents.
CENT_ROUNDING = 0.0051


def default_store_root() -> Path:
    """Return ``DATA_CACHE_DIR/market-store``."""
    from config.donotshare.donotshare import DATA_CACHE_DIR

    return Path(DATA_CACHE_DIR) / STORE_DIR_NAME


def default_fmp_root() -> Path:
    """Return ``DATA_CACHE_DIR/fmp-data``, the base this store extends."""
    from config.donotshare.donotshare import DATA_CACHE_DIR

    return Path(DATA_CACHE_DIR) / "fmp-data"
