"""Tests for the P24 live scan pieces: universe filter, bar prep, scan, paper book, message, session date."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import pytest

from src.ml.pipeline.p24_falling_knife.config import DAILY, DAILY_PARAMS, WEEKLY, CostModel, UniverseParams, live_params
from src.ml.pipeline.p24_falling_knife.data import market_sessions
from src.ml.pipeline.p24_falling_knife.jobs import restore_p24_paper, run_p24_scan
from src.ml.pipeline.p24_falling_knife.jobs.run_p24_scan import default_as_of, lagging_symbols, refetch_lagging, session_of
from src.ml.pipeline.p24_falling_knife.live import filter_universe, is_live_common_stock, merge_fresh, prepare_live_daily
from src.ml.pipeline.p24_falling_knife.notify import compose
from src.ml.pipeline.p24_falling_knife.paper import (
    CLOSED,
    LOST,
    OPEN,
    PENDING_ENTRY,
    PaperPosition,
    add_signals,
    events_on,
    load_state,
    save_state,
    update_position,
)
from src.ml.pipeline.p24_falling_knife.scan import build_series, scan_symbol, signal_row
from src.ml.pipeline.p24_falling_knife.tests.helpers import KNIFE_LEGS, bars_from_closes, path_from_legs

PARAMS = DAILY_PARAMS.with_overrides(use_shakeout_rule=False)
UNIVERSE = UniverseParams()


def _daily() -> pd.DataFrame:
    return prepare_live_daily(bars_from_closes(path_from_legs(KNIFE_LEGS), start="2020-08-03", volume=2_000_000.0))


def _signal_day(daily: pd.DataFrame) -> date:
    scan = build_series("KNF", daily, DAILY, PARAMS, UNIVERSE, daily.index[-1].date())
    assert scan is not None and scan.signals
    return scan.ctx.index[scan.signals[0].t].date()


def test_live_universe_filter() -> None:
    names = {"AAPL": "Apple Inc. - Common Stock", "ABCDW": "Abc Corp - Warrants", "XYZU": "Xyz Acquisition Corp - Units",
             "PFD": "Big Bank 6% Cumulative Preferred", "ZXZZT": "NASDAQ TEST STOCK", "INTT": "inTEST Corporation Common Stock"}
    assert filter_universe(list(names) + ["BRK.B", "NEW"], names) == ["AAPL", "INTT", "NEW"]
    assert is_live_common_stock("MSFT", None) and not is_live_common_stock("ABCDR", None)


def test_prepare_live_daily_adds_raw_columns_and_dedups() -> None:
    idx = pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-05", "2026-01-06"])
    frame = pd.DataFrame({"open": [1, 2, 2.5, 3], "high": [1, 2, 3, 3], "low": [1, 2, 2, 3], "close": [1, 2, 2.6, 0],
                          "volume": [10, 20, 30, 40]}, index=idx)
    bars = prepare_live_daily(frame)
    assert [d.strftime("%Y-%m-%d") for d in bars.index] == ["2026-01-02", "2026-01-05"]
    assert bars["close_raw"].iloc[-1] == 2.6 and not bars["jump_no_split"].any()


def test_scan_finds_signal_only_on_its_session() -> None:
    daily = _daily()
    day = _signal_day(daily)
    upto = daily[daily.index <= pd.Timestamp(day)]
    scan = scan_symbol("KNF", upto, DAILY, PARAMS, UNIVERSE, day, forming_max_missing=2)
    assert scan is not None and scan.signal is not None
    row = signal_row(scan, scan.signal)
    assert row["ticker"] == "KNF" and row["signal_date"] == day and row["drop_pct"] >= 0.40
    later = daily.index[daily.index > pd.Timestamp(day)][0].date()
    after = scan_symbol("KNF", daily[daily.index <= pd.Timestamp(later)], DAILY, PARAMS, UNIVERSE, later, 2)
    assert after is not None and after.signal is None
    assert scan_symbol("KNF", upto, DAILY, PARAMS, UNIVERSE, later, 2) is None  # no bar for that session


def test_paper_lifecycle_is_replayed_and_idempotent(tmp_path: Path) -> None:
    daily = _daily()
    day = _signal_day(daily)
    sessions = [d.date() for d in daily.index if d >= pd.Timestamp(day)]
    scan = scan_symbol("KNF", daily[daily.index <= pd.Timestamp(day)], DAILY, PARAMS, UNIVERSE, day, 2)
    assert scan is not None and scan.signal is not None
    positions: List[PaperPosition] = []
    rows = [signal_row(scan, scan.signal)]
    assert len(add_signals(positions, rows, 2_000.0)) == 1
    assert add_signals(positions, rows, 2_000.0) == []
    pos = positions[0]
    update_position(pos, scan, PARAMS, CostModel())
    assert pos.status == PENDING_ENTRY

    nxt = sessions[1]
    scan2 = build_series("KNF", daily[daily.index <= pd.Timestamp(nxt)], DAILY, PARAMS, UNIVERSE, nxt)
    assert scan2 is not None
    update_position(pos, scan2, PARAMS, CostModel())
    assert pos.status == OPEN and pos.entry_date == nxt.isoformat()
    assert [p.key for p in events_on(positions, DAILY, nxt)["entered"]] == [pos.key]

    full = build_series("KNF", daily, DAILY, PARAMS, UNIVERSE, sessions[-1])
    assert full is not None
    update_position(pos, full, PARAMS, CostModel())
    first = (pos.status, pos.exit_date, pos.net_return)
    update_position(pos, full, PARAMS, CostModel())
    assert (pos.status, pos.exit_date, pos.net_return) == first
    if pos.status == CLOSED:
        assert events_on(positions, DAILY, date.fromisoformat(pos.exit_date or ""))["exited"] == [pos]

    state = tmp_path / "state.json"
    save_state(state, positions)
    assert [p.key for p in load_state(state)] == [pos.key]


def test_position_survives_when_a_price_correction_removes_its_signal() -> None:
    daily = _daily()
    day = _signal_day(daily)
    full = build_series("KNF", daily, DAILY, PARAMS, UNIVERSE, daily.index[-1].date())
    assert full is not None
    kept = PaperPosition(timeframe=DAILY, ticker="KNF", signal_date=day.isoformat(), signal_close=1.0, notional=2_000.0)
    pending, opened = replace(kept), replace(kept)
    update_position(kept, full, PARAMS, CostModel())
    opened.status, opened.entry_date = OPEN, kept.entry_date
    full.signals = []
    for pos in (pending, opened):
        update_position(pos, full, PARAMS, CostModel())
        assert pos == kept and pos.net_return is not None


def test_position_is_left_alone_when_the_bars_do_not_reach_its_entry() -> None:
    daily = _daily()
    scan = build_series("KNF", daily, DAILY, PARAMS, UNIVERSE, daily.index[-1].date())
    assert scan is not None
    scan.signals = []
    pos = PaperPosition(timeframe=DAILY, ticker="KNF", signal_date="2030-01-02", signal_close=1.0, notional=2_000.0, status=OPEN,
                        entry_date="2030-01-03", net_return=-0.1)
    assert update_position(replace(pos), scan, PARAMS, CostModel()) == pos


def test_restore_reactivates_only_the_named_lost_positions(tmp_path: Path) -> None:
    def lost(ticker: str, entry: Optional[str]) -> PaperPosition:
        return PaperPosition(timeframe=DAILY, ticker=ticker, signal_date="2026-12-09", signal_close=1.0, notional=2_000.0, status=LOST,
                             entry_date=entry)

    state = tmp_path / "paper.json"
    save_state(state, [lost("AAA", "2026-12-10"), lost("BBB", None), lost("CCC", "2026-12-10")])
    assert restore_p24_paper.main(["--symbols", "aaa", "BBB", "--state", str(state)]) == 0
    assert [p.status for p in load_state(state)] == [OPEN, PENDING_ENTRY, LOST]
    assert [p.status for p in load_state(tmp_path / "paper.json.bak")] == [LOST, LOST, LOST]
    assert restore_p24_paper.main(["--symbols", "AAA", "--state", str(state)]) == 1


def test_compose_only_when_something_happened() -> None:
    assert compose(DAILY, date(2026, 11, 6), [], [], [], 3) is None
    row = {"ticker": "KNF", "timeframe": DAILY, "close": 9.6, "drop_pct": 0.55, "peak_date": date(2026, 6, 1), "cci_3": -180.0,
           "cci_2": -120.0, "score": 0.7, "suspect_gap": False}
    message = compose(DAILY, date(2026, 11, 6), [row], [], [], 3)
    assert message is not None
    assert "KNF daily" in message["text"] and "-55.0%" in message["text"] and "<html>" in message["html"]


def test_session_of_weekly_uses_last_complete_week() -> None:
    sessions = market_sessions(date(2026, 10, 20), date(2026, 11, 4))  # .. Wed 11-04
    assert session_of(sessions, DAILY, date(2026, 11, 4)) == date(2026, 11, 4)
    assert session_of(sessions, WEEKLY, date(2026, 11, 4)) == date(2026, 10, 30)


def test_session_of_follows_the_nyse_calendar() -> None:
    sessions = market_sessions(date(2026, 11, 5), date(2026, 11, 28))
    assert session_of(sessions, DAILY, date(2026, 11, 25)) == date(2026, 11, 25)
    assert session_of(sessions, DAILY, date(2026, 11, 26)) == date(2026, 11, 25)  # Thanksgiving
    assert session_of(sessions, DAILY, date(2026, 11, 22)) == date(2026, 11, 20)  # Sunday
    assert session_of(sessions, WEEKLY, date(2026, 11, 28)) == date(2026, 11, 27)  # Saturday after the short week


def _bars_until(last: str) -> pd.DataFrame:
    return pd.DataFrame({"close": 1.0}, index=pd.bdate_range("2026-11-16", last))


def test_lagging_symbols_ignores_symbols_without_data() -> None:
    data = {"A": _bars_until("2026-11-25"), "SPY": _bars_until("2026-11-23")}
    assert lagging_symbols(data, ["A", "SPY", "GONE"], date(2026, 11, 25)) == ["SPY"]


def test_refetch_lagging_keeps_the_newer_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[List[str]] = []

    def fake_fetch(tickers: List[str], _session: date, _lookback_days: int) -> Dict[str, pd.DataFrame]:
        calls.append(list(tickers))
        return {"B": _bars_until("2026-11-25"), "C": _bars_until("2026-11-20")}

    monkeypatch.setattr(run_p24_scan, "fetch_daily", fake_fetch)
    data = {"A": _bars_until("2026-11-25"), "B": _bars_until("2026-11-23"), "C": _bars_until("2026-11-23")}
    healed = refetch_lagging(data, ["A", "B", "C"], date(2026, 11, 25), date(2026, 11, 25), 400, pause_s=0.0)
    assert calls == [["B", "C"]] and healed == 1
    assert data["B"].index[-1] == pd.Timestamp("2026-11-25")
    assert data["C"].index[-1] == pd.Timestamp("2026-11-23")  # older answer does not replace the cached bars
    assert refetch_lagging(data, ["A", "B"], date(2026, 11, 25), date(2026, 11, 25), 400, pause_s=0.0) == 0
    assert len(calls) == 1


def test_live_params_apply_frozen_calibration() -> None:
    daily = live_params(DAILY)
    assert (daily.w_narrow, daily.cci_div_min, daily.zz_pct, daily.use_shakeout_rule) == (0.40, 40.0, 0.20, False)
    assert live_params(WEEKLY).use_shakeout_rule is False and live_params(WEEKLY).w_narrow == 0.60


def test_merge_fresh_overlays_recent_bars() -> None:
    cached = pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2026-10-28", "2026-10-29", "2026-10-30"]))
    fresh = pd.DataFrame({"close": [3.5, 4.0]}, index=pd.to_datetime(["2026-10-30", "2026-11-06"]))
    merged = merge_fresh({"A": cached, "B": pd.DataFrame()}, {"A": fresh, "C": fresh})
    assert sorted(merged) == ["A", "C"]
    assert merged["A"]["close"].tolist() == [1.0, 2.0, 3.5, 4.0]


def test_default_as_of_waits_for_the_close() -> None:
    assert default_as_of(datetime(2026, 11, 6, 18, 50, tzinfo=timezone.utc)) == date(2026, 11, 5)
    assert default_as_of(datetime(2026, 11, 6, 22, 45, tzinfo=timezone.utc)) == date(2026, 11, 6)
