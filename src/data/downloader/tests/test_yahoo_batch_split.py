"""Large Yahoo batches are split: yf.download starts one thread per ticker."""

import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.downloader import yahoo_data_downloader as module


def _frame(symbols, **_kwargs) -> pd.DataFrame:
    index = pd.DatetimeIndex(["2026-12-28"], name="Date")
    return pd.concat(
        {s: pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [10]}, index=index) for s in symbols},
        axis=1,
    )


def test_batch_above_limit_is_split_and_merged():
    """Every symbol is returned and no request exceeds the limit."""
    symbols = [f"T{i}" for i in range(module._MAX_BATCH_SYMBOLS * 2 + 5)]
    with patch.object(module.yf, "download", side_effect=_frame) as download:
        result = module.YahooDataDownloader().get_ohlcv_batch(symbols, "1d", datetime(2026, 12, 18), datetime(2026, 12, 29))
    assert set(result) == set(symbols)
    assert [len(c.args[0]) for c in download.call_args_list] == [module._MAX_BATCH_SYMBOLS, module._MAX_BATCH_SYMBOLS, 5]


def test_failed_part_does_not_affect_the_others():
    """Only the failing part falls back to single downloads."""
    symbols = [f"T{i}" for i in range(module._MAX_BATCH_SYMBOLS + 3)]

    def flaky(part, **kwargs):
        if len(part) == 3:
            raise RuntimeError("boom")
        return _frame(part, **kwargs)

    downloader = module.YahooDataDownloader()
    with patch.object(module.yf, "download", side_effect=flaky), patch.object(downloader, "get_ohlcv", return_value=pd.DataFrame()) as single:
        downloader.get_ohlcv_batch(symbols, "1d", datetime(2026, 12, 18), datetime(2026, 12, 29))
    assert single.call_count == 3


def test_days_without_a_price_are_dropped():
    """A day only one symbol traded on does not leave an empty bar in the others."""
    frame = _frame(["AAA", "BBB"])
    extra = frame.copy()
    extra.index = pd.DatetimeIndex(["2026-12-27"], name="Date")
    extra[("BBB", "Close")] = float("nan")
    with patch.object(module.yf, "download", return_value=pd.concat([extra, frame])):
        result = module.YahooDataDownloader().get_ohlcv_batch(["AAA", "BBB"], "1d", datetime(2026, 12, 18), datetime(2026, 12, 29))
    assert (len(result["AAA"]), len(result["BBB"])) == (2, 1)
