"""Bars without a price never reach readers of the unified cache."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.technicals import calculate_technicals_talib
from src.data.cache.unified_cache import UnifiedCache

_START, _END = datetime(2026, 1, 1), datetime(2026, 12, 31)


def _bars(index: pd.DatetimeIndex) -> pd.DataFrame:
    close = np.linspace(100.0, 120.0, len(index))
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1000.0}, index=index)


def test_put_drops_empty_bars(tmp_path):
    """Weekend rows of a shared batch index are not stored."""
    cache = UnifiedCache(cache_dir=str(tmp_path))
    bars = _bars(pd.date_range("2026-03-02", periods=7, freq="D"))
    bars.iloc[5:7] = np.nan
    assert cache.put(bars, "AAA", "1d", _START, _END)
    stored = cache.get("AAA", "1d", _START, _END)
    assert stored is not None and len(stored) == 5
    assert not cache.put(bars.iloc[5:7], "AAA", "1d", _START, _END)


def test_get_heals_files_written_before_the_fix(tmp_path):
    """An empty bar and a second row for one day in an old file do not break the 200-day average."""
    cache = UnifiedCache(cache_dir=str(tmp_path))
    index = pd.bdate_range("2026-01-02", periods=230)
    cache.put(_bars(index), "AAA", "1d", _START, _END)
    path = cache._get_data_file_path("AAA", "1d", 2026)
    dirty = pd.concat([_bars(index), _bars(index[-1:] + pd.Timedelta(hours=5))]).sort_index()
    dirty.iloc[20, :4] = np.nan
    cache._save_compressed_csv(dirty, path)

    healed = cache.get("AAA", "1d", _START, _END)
    assert healed is not None and len(healed) == 229
    assert calculate_technicals_talib(healed).sma_slow is not None


def test_intraday_rows_of_one_day_are_kept(tmp_path):
    """Only daily bars are limited to one row a day."""
    cache = UnifiedCache(cache_dir=str(tmp_path))
    cache.put(_bars(pd.date_range("2026-03-02 14:00", periods=6, freq="h")), "AAA", "1h", _START, _END)
    stored = cache.get("AAA", "1h", _START, _END)
    assert stored is not None and len(stored) == 6


def test_new_daily_bar_replaces_old_bar_with_later_clock_time(tmp_path):
    """A fresh 00:00 bar wins over a stale 05:00 bar of the same day."""
    cache = UnifiedCache(cache_dir=str(tmp_path))
    stale = _bars(pd.DatetimeIndex(["2026-12-28 05:00"])).assign(close=1.0)
    fresh = _bars(pd.DatetimeIndex(["2026-12-28 00:00"])).assign(close=2.0)
    cache.put(stale, "AAA", "1d", _START, _END)
    cache.put(fresh, "AAA", "1d", _START, _END)
    stored = cache.get("AAA", "1d", _START, _END)
    assert stored is not None and stored["close"].tolist() == [2.0]
