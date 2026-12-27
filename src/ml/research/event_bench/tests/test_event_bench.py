"""Unit tests for the event bench (returns, RESHE, earnings features, report setups)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p24_falling_knife.config import CostModel  # noqa: E402
from src.ml.pipeline.p24_falling_knife.universe import Security  # noqa: E402
from src.ml.research.event_bench.bench import attach_benchmark  # noqa: E402
from src.ml.research.event_bench.config import (  # noqa: E402
    HOLDOUT,
    KIND_POST,
    KIND_T3,
    TRAIN,
    UPPER_BOUND,
    BenchConfig,
    BenchWindow,
    EarningsParams,
    ResheParams,
    period_of,
)
from src.ml.research.event_bench.earnings_setups import earnings_rows, price_features, t3_entry  # noqa: E402
from src.ml.research.event_bench.fundamentals import dedupe_dates, reshe_asof, surprise  # noqa: E402
from src.ml.research.event_bench.portfolio import OpenLots, PriceSeries, lot_returns, relative, slot_book, summarize  # noqa: E402
from src.ml.research.event_bench.report import (  # noqa: E402
    FROZEN_HOLDOUT,
    earnings_setups,
    holdout_setups,
    select,
    setup_table,
    transcript_setups,
)
from src.ml.research.event_bench.transcripts import (  # noqa: E402
    TranscriptParams,
    clean_text,
    match_calls,
    security_features,
    trailing_quintiles,
)
from src.ml.research.event_bench.returns import (  # noqa: E402
    all_forward_returns,
    cost_fraction,
    forward_returns,
    universe_contribution,
    universe_means,
)

NO_COSTS = CostModel(multiplier=0.0)


def _bars(closes: np.ndarray, start: str = "2022-01-03", volume: float = 1e6) -> pd.DataFrame:
    """Daily bars with open = previous close, high/low ±1% around the close."""
    index = pd.bdate_range(start, periods=len(closes))
    opens = np.concatenate([[closes[0]], closes[:-1]])
    frame = pd.DataFrame({"open": opens, "high": np.maximum(opens, closes) * 1.01, "low": np.minimum(opens, closes) * 0.99,
                          "close": closes, "volume": np.full(len(closes), volume)}, index=index)
    frame["open_raw"] = frame["open"]
    frame["close_raw"] = frame["close"]
    frame["volume_raw"] = frame["volume"]
    frame["jump_no_split"] = False
    return frame


def _security(delisted: bool = False) -> Security:
    return Security(security_id=1, symbol="TEST", name="Test", exchange="NASDAQ", instrument_type="stock",
                    first_price_date=date(2022, 1, 3), last_price_date=None, delisted_date=date(2023, 1, 1) if delisted else None,
                    is_actively_trading=not delisted, valid_to=None, identity_uncertain=False)


def test_forward_returns_open_to_close() -> None:
    frame = _bars(np.array([10.0, 11.0, 12.0, 13.0, 14.0]))
    ret = forward_returns(frame, 2, NO_COSTS, delisted=False)
    # entry bar 1 opens at 10 (prior close), exits at close of bar 2 = 12
    assert ret.gross[1] == pytest.approx(0.2)
    assert ret.net[1] == pytest.approx(0.2)
    assert np.isnan(ret.gross[4])  # vintage ends: undefined


def test_forward_returns_delisted_truncates_to_last_close() -> None:
    frame = _bars(np.array([10.0, 10.0, 8.0, 5.0]))
    ret = forward_returns(frame, 10, NO_COSTS, delisted=True)
    assert ret.gross[1] == pytest.approx(-0.5)
    assert ret.truncated[1]


def test_forward_returns_costs_and_suspect() -> None:
    frame = _bars(np.array([20.0, 20.0, 20.0, 20.0]))
    frame.loc[frame.index[2], "jump_no_split"] = True
    ret = forward_returns(frame, 2, CostModel(), delisted=False)
    assert ret.net[1] == pytest.approx(0.9985 / 1.0015 - 1.0)
    assert ret.suspect[1]          # jump inside (1, 2]
    assert not ret.suspect[2]      # jump on the entry bar itself does not touch the path


def test_cost_fraction_tiers() -> None:
    costs = CostModel()
    assert list(cost_fraction(np.array([50.0, 7.0, 2.0, 0.5]), costs)) == [0.0015, 0.0030, 0.0075, 0.0200]


def test_universe_means_equal_weight() -> None:
    a = _bars(np.array([10.0, 10.0, 11.0, 11.0]))
    b = _bars(np.array([10.0, 10.0, 9.0, 9.0]))
    parts = []
    for frame in (a, b):
        fwd = all_forward_returns(frame, (1,), NO_COSTS, delisted=False)
        parts.append(universe_contribution(frame, np.ones(len(frame), bool), fwd))
    means = universe_means(parts, (1,))
    assert float(means["ew_1"].iloc[1]) == pytest.approx(0.0)  # entry bar 2: +10% and -10%
    assert float(means["n_1"].iloc[1]) == 2.0


def test_attach_benchmark_excess() -> None:
    events = pd.DataFrame({"entry_date": [date(2022, 1, 4)], "security_id": [1], "kind": [KIND_POST], "net_1": [0.05]})
    universe = pd.DataFrame({"ew_1": [0.02]}, index=pd.DatetimeIndex([pd.Timestamp("2022-01-04")]))
    out = attach_benchmark(events, universe, (1,))
    assert out["xs_1"].iloc[0] == pytest.approx(0.03)


def test_period_of() -> None:
    window = BenchWindow()
    assert period_of(date(2015, 5, 1), window) == UPPER_BOUND
    assert period_of(date(2023, 5, 1), window) == TRAIN
    assert period_of(date(2024, 5, 1), window) == HOLDOUT
    assert period_of(date(2011, 5, 1), window) is None


def _sheets(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["date", "period", "filing_date", "re", "she"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["filing_date"] = pd.to_datetime(frame["filing_date"])
    return frame


def _reshe_sheets() -> pd.DataFrame:
    return _sheets([
        ("2020-12-31", "FY", "2021-02-15", 100.0, 1000.0),
        ("2021-12-31", "FY", "2022-02-15", 125.0, 1030.0),
        ("2022-06-30", "Q2", "2022-08-05", 140.0, 1050.0),
        ("2022-09-30", "Q3", "2022-11-05", 155.0, 1070.0),
        ("2022-12-31", "FY", "2023-02-15", 170.0, 1090.0),
        ("2022-12-31", "Q4", "2023-02-15", 170.0, 1090.0),
    ])


def test_reshe_passes_with_point_in_time_filings() -> None:
    result = reshe_asof(_reshe_sheets(), date(2023, 2, 16), ResheParams(), event_date=date(2023, 2, 14))
    assert result.annual and result.quarterly and result.passed
    assert result.re_yoy == pytest.approx(0.36)
    assert result.fresh_quarter


def test_reshe_ignores_unfiled_statements() -> None:
    result = reshe_asof(_reshe_sheets(), date(2023, 2, 14), ResheParams())
    assert not result.annual  # FY2022 not filed yet: only two FY rows


def test_reshe_fails_when_equity_lags_retained_earnings() -> None:
    sheets = _reshe_sheets()
    sheets.loc[sheets["date"] == pd.Timestamp("2022-12-31"), "she"] = 1071.0  # +1 equity vs +15 RE in the last quarter
    assert not reshe_asof(sheets, date(2023, 3, 1), ResheParams()).quarterly


def test_dedupe_dates_and_surprise() -> None:
    frame = pd.DataFrame({"date": pd.to_datetime(["2022-01-01", "2022-01-10", "2022-03-01"])})
    assert list(dedupe_dates(frame, 20)["date"].dt.day) == [1, 1]
    assert surprise(1.1, 1.0) == pytest.approx(0.1)
    assert np.isnan(surprise(1.0, float("nan")))


def _breakout_frame() -> tuple[pd.DataFrame, int]:
    """150 flat bars in a 10% range, a 3% pre-report dip, then a +12% report gap that clears the range."""
    rng = np.random.default_rng(1)
    closes = 100.0 + rng.uniform(-4, 4, 150)
    closes = np.concatenate([closes, [96.0, 112.0, 113.0, 114.0] + [114.0] * 140])
    frame = _bars(closes)
    d0 = 151
    frame.loc[frame.index[d0], "volume"] = 4e6
    return frame, d0


def test_price_features_type1() -> None:
    frame, d0 = _breakout_frame()
    feats = price_features(frame, d0, EarningsParams())
    assert feats["reaction"] == pytest.approx(113.0 / 96.0 - 1.0)
    assert feats["breakout"] and feats["t1"]
    assert feats["vol_ratio"] == pytest.approx(4.0)
    assert feats["gap_bar"] == d0


def test_t3_entry_reclaims_gap_bar_high() -> None:
    closes = np.array([100.0] * 10 + [90.0, 91.0, 92.0, 93.0, 95.0, 96.0])
    frame = _bars(closes)
    frame.loc[frame.index[10], "open"] = 89.0
    frame.loc[frame.index[10], "high"] = 92.5
    params = EarningsParams()
    assert t3_entry(frame, 10, -0.11, 3.0, params) == 14  # bar 13 closes 93 >= 92.5
    assert t3_entry(frame, 10, -0.02, 3.0, params) is None  # gap too small
    assert t3_entry(frame, 10, -0.11, 1.0, params) is None  # volume too low


def test_earnings_rows_and_report_setups() -> None:
    frame, d0 = _breakout_frame()
    config = BenchConfig(horizons=(5,))
    fwd = all_forward_returns(frame, config.horizons, NO_COSTS, delisted=False)
    earnings = pd.DataFrame({"date": [frame.index[d0]], "eps": [1.0], "eps_est": [0.9]})
    rows = earnings_rows(_security(), frame, np.ones(len(frame), bool), fwd, earnings, None, config, include_holdout=False)
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == KIND_POST and row["t1"] and not row["reshe"]
    assert row["entry_date"] == frame.index[d0 + 2].date()
    assert row["net_5"] == pytest.approx(114.0 / 113.0 - 1.0)
    events = pd.DataFrame(rows)
    events["xs_5"] = events["net_5"]
    names = {s.name: s for s in earnings_setups()}
    assert len(select(events, names["T1"])) == 1
    assert len(select(events, names["T1+RESHE"])) == 0
    assert len(select(events, names["T3"])) == 0
    table = setup_table(events, earnings_setups(), 5, TRAIN)
    assert int(table.loc[table["setup"] == "E0_all", "n"].iloc[0]) == 1


def test_earnings_rows_skip_holdout_by_default() -> None:
    frame, d0 = _breakout_frame()
    frame.index = pd.bdate_range("2024-01-02", periods=len(frame))
    config = BenchConfig(horizons=(5,))
    fwd = all_forward_returns(frame, config.horizons, NO_COSTS, delisted=False)
    earnings = pd.DataFrame({"date": [frame.index[d0]], "eps": [1.0], "eps_est": [0.9]})
    eligible = np.ones(len(frame), bool)
    assert earnings_rows(_security(), frame, eligible, fwd, earnings, None, config, include_holdout=False) == []
    assert len(earnings_rows(_security(), frame, eligible, fwd, earnings, None, config, include_holdout=True)) == 1
    _ = KIND_T3


def test_holdout_setups_keep_frozen_and_their_controls() -> None:
    names = [s.name for s in holdout_setups(earnings_setups())]
    assert set(FROZEN_HOLDOUT) <= set(names)
    assert {"E0_all", "R_up"} <= set(names)  # control chain of R_up+RESHE and R_up_brk
    assert "T3" not in names


def _prices(closes: list[float], start: str = "2024-01-02", raw: float = 50.0) -> PriceSeries:
    index = pd.bdate_range(start, periods=len(closes))
    close = pd.Series(closes, index=index, dtype=float)
    return PriceSeries(open=close.shift(1).fillna(close.iloc[0]), close=close, raw_close=pd.Series(raw, index=index))


def test_lot_returns_compound_to_net_return() -> None:
    prices = _prices([10.0, 11.0, 12.0, 13.0])
    costs = CostModel()
    lot = lot_returns(prices, prices.close.index[1], 2, costs)
    assert lot is not None and len(lot) == 2
    # entry at the open of bar 1 (= 10), exit at the close of bar 2 (= 12), 0.15% per side
    assert float((1.0 + lot).prod() - 1.0) == pytest.approx(12.0 * 0.9985 / (10.0 * 1.0015) - 1.0)
    tail = lot_returns(prices, prices.close.index[2], 10, costs)
    assert tail is not None and len(tail) == 2  # series ends: held to the last bar
    assert lot_returns(prices, pd.Timestamp("2023-06-01"), 2, costs) is None


def test_open_lots_equal_weight_and_trim() -> None:
    sessions = pd.bdate_range("2024-01-01", periods=6)
    lots = OpenLots(sessions)
    lots.add(pd.Series([0.10, 0.10], index=sessions[1:3]))
    lots.add(pd.Series([-0.10], index=sessions[2:3]))
    frame = lots.frame()
    assert list(frame.index) == list(sessions[1:3])
    assert frame["ret"].tolist() == pytest.approx([0.10, 0.0])
    assert frame["n_open"].tolist() == [1.0, 2.0]


def test_slot_book_cap_extend_and_fill() -> None:
    a = _prices([10.0] * 10)
    b = _prices([10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0])
    sessions = pd.DatetimeIndex(a.close.index)
    fill = pd.Series(0.01, index=sessions)
    lots = pd.DataFrame({"security_id": [1, 2, 1], "entry_date": [sessions[1], sessions[2], sessions[4]]})
    book = slot_book(lots, {1: a, 2: b}, fill, horizon=4, cap=1, costs=NO_COSTS)
    assert book["taken"].sum() == 1 and book["skipped"].sum() == 1 and book["extended"].sum() == 1
    assert book["n_held"].tolist()[:7] == [1.0] * 7          # held from bar 1, extended to bar 7
    assert book["ret"].iloc[0] == pytest.approx(0.0)          # flat stock, slot full
    assert book["ret"].iloc[7] == pytest.approx(0.01)         # idle slot earns the fill ETF


def test_summarize_and_relative() -> None:
    index = pd.bdate_range("2024-01-01", periods=60)
    ret = pd.Series(np.where(np.arange(60) == 10, -0.2, 0.01), index=index)
    stats = summarize(ret)
    assert stats["max_dd"] == pytest.approx(-0.2)
    same = relative(ret, ret)
    assert same["active"] == pytest.approx(0.0) and same["beta"] == pytest.approx(1.0)


def _call_text(words: str, n: int = 600) -> str:
    return "Operator: welcome.\nJane Doe: " + " ".join([words] * (n // max(1, len(words.split()))))


def test_security_features_similarity_and_habit() -> None:
    params = TranscriptParams(min_words=50, habit_calls=2)
    dates = pd.to_datetime(["2022-02-01", "2022-05-01", "2022-08-01", "2022-11-01", "2023-02-01"])
    texts = [_call_text("revenue growth margin strong demand")] * 4 + [_call_text("impairment lawsuit restructuring weak")]
    group = pd.DataFrame({"security_id": 7, "date": dates, "content": texts})
    rows = pd.DataFrame(security_features(group, params))
    assert np.isnan(rows["sim_prev"].iloc[0])
    assert rows["sim_prev"].iloc[1] == pytest.approx(1.0)
    assert rows["sim_prev"].iloc[4] == pytest.approx(0.0, abs=1e-3)   # only the operator greeting is shared
    assert rows["sim_yoy"].iloc[4] == pytest.approx(0.0, abs=1e-3)    # vs 2022-02-01
    assert rows["dsim"].iloc[4] == pytest.approx(-1.0, abs=1e-3)      # habit = mean of two 1.0 similarities
    assert np.isnan(rows["sim_yoy"].iloc[1])


def test_security_features_skip_stubs_and_strip_speakers() -> None:
    assert clean_text("Operator: hello\nJohn Smith: margins") == "hello\nmargins"
    group = pd.DataFrame({"security_id": 7, "date": pd.to_datetime(["2022-02-01"]), "content": ["too short"]})
    assert security_features(group, TranscriptParams()) == []


def test_match_calls_point_in_time() -> None:
    events = pd.DataFrame({"security_id": [7, 7], "report_date": [date(2022, 5, 2), date(2022, 8, 1)],
                           "signal_date": [date(2022, 5, 3), date(2022, 8, 2)]})
    features = pd.DataFrame({"security_id": [7, 7], "date": pd.to_datetime(["2022-05-03", "2022-08-04"]),
                             "n_words": [900, 900], "sim_prev": [0.8, 0.7], "prev_gap_days": [90.0, 93.0],
                             "sim_yoy": [np.nan, np.nan], "dsim": [np.nan, np.nan]})
    out = match_calls(events, features)
    assert out["sim_prev"].iloc[0] == pytest.approx(0.8)
    assert np.isnan(out["sim_prev"].iloc[1])  # call after the signal date: not usable


def test_trailing_quintiles_use_only_earlier_quarters() -> None:
    history = pd.DataFrame({"date": pd.to_datetime(["2022-02-15"] * 200), "sim_prev": np.linspace(0.0, 1.0, 200)})
    event_dates = pd.Series(pd.to_datetime(["2022-05-10", "2022-05-10", "2022-02-20"]))
    values = pd.Series([0.05, 0.95, 0.5])
    q = trailing_quintiles(history, "sim_prev", event_dates, values, lookback_quarters=4)
    assert q.iloc[0] == 1.0 and q.iloc[1] == 5.0
    assert np.isnan(q.iloc[2])  # same quarter as the history: no earlier calls


def test_transcript_setups_have_controls() -> None:
    names = {s.name: s for s in transcript_setups()}
    for setup in names.values():
        assert setup.control is None or setup.control in names
