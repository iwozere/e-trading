"""The nightly run from end to end, with stand-ins for Alpaca, Yahoo and the notifications."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data.market_store import events as ev
from src.data.market_store import config, crosscheck, holds
from src.data.market_store.job import DailyJob, RunFailed, finished_sessions
from src.data.market_store.store import MarketStore
from src.data.market_store.tests.helpers import DAYS, NOW, FakeAlpaca, assets, dividend, fake_yahoo, flat, split

BASE = date(2026, 11, 30)


class Evening:
    """A store with its surroundings; ``run(day)`` plays one evening."""

    def __init__(self, root: Path, prices: dict[str, dict[date, tuple[float, float]]]) -> None:
        self.prices = prices
        self.alpaca = FakeAlpaca(assets(*((s, True) for s in prices)), prices)
        self.yahoo: Any = fake_yahoo(prices)
        self.store = MarketStore(root)
        self.messages: list[tuple[str, str]] = []
        self.positions: set[str] = set()
        self.ids = {s: i for i, s in enumerate(prices, 1)}

    def job(self, now: datetime) -> DailyJob:
        def send(title: str, message: str) -> bool:
            self.messages.append((title, message))
            return True

        return DailyJob(self.store, self.alpaca, self.yahoo, send, lambda: self.positions, lambda: now)  # type: ignore[arg-type]

    def start(self) -> None:
        self.job(_evening(DAYS[0])).initialise(DAYS[0], BASE, self.ids.get)

    def run(self, day: date) -> Any:
        return self.job(_evening(day)).run()


def _evening(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 22, 15, tzinfo=timezone.utc)


def test_finished_sessions_wait_for_the_close_and_know_half_days():
    assert finished_sessions(DAYS[-1], datetime(2026, 12, 11, 21, 10, tzinfo=timezone.utc)) == []
    assert finished_sessions(DAYS[-1], NOW) == [DAYS[-1]]
    assert finished_sessions(date(2026, 11, 27), datetime(2026, 11, 27, 18, 30, tzinfo=timezone.utc)) == [date(2026, 11, 27)]
    assert finished_sessions(date(2026, 12, 12), datetime(2026, 12, 13, 23, tzinfo=timezone.utc)) == []


def test_a_quiet_night_is_complete_and_silent(tmp_path: Path):
    evening = Evening(tmp_path, {"A": flat(10), "B": flat(20)})
    evening.start()
    report = evening.run(DAYS[5])
    assert report.complete and list(report.sessions) == [d.isoformat() for d in DAYS[:6]]
    assert evening.store.is_complete(DAYS[5]) and evening.messages == []
    assert len(evening.store.bars("yahoo", DAYS[0], DAYS[5])) == 12


def test_missed_evenings_are_filled(tmp_path: Path):
    evening = Evening(tmp_path, {"A": flat(10)})
    evening.start()
    evening.run(DAYS[1])
    evening.run(DAYS[-1])
    assert evening.store.days("alpaca") == DAYS


def test_split_and_dividend_become_events_and_raw_prices_stay(tmp_path: Path):
    evening = Evening(tmp_path, {"A": {d: (100, 100) if d < DAYS[4] else (10, 10) for d in DAYS}})
    evening.alpaca.actions = {"forward_splits": [split("s", "A", DAYS[4].isoformat(), 10, 1)],
                              "cash_dividends": [dividend("d", "A", DAYS[6].isoformat(), 0.1)]}
    evening.yahoo = fake_yahoo(evening.prices, {"A": (DAYS[4], 10.0)})
    evening.start()
    evening.run(DAYS[3])
    assert evening.store.events().set_index("event_id").loc["s", "status"] == ev.PENDING
    before = evening.store.bars_on("alpaca", DAYS[3])
    evening.run(DAYS[5])
    assert evening.store.events().set_index("event_id")["status"].to_dict() == {"s": ev.CONFIRMED, "d": ev.CONFIRMED}
    pd.testing.assert_frame_equal(evening.store.bars_on("alpaca", DAYS[3]), before)
    assert holds.held_ids(evening.store.holds()) == set() and evening.messages == []


def test_a_split_only_yahoo_knows_is_added(tmp_path: Path):
    evening = Evening(tmp_path, {"A": {d: (100, 100) if d < DAYS[4] else (10, 10) for d in DAYS}})
    evening.yahoo = fake_yahoo(evening.prices, {"A": (DAYS[4], 10.0)})
    evening.start()
    for day in DAYS[4:7]:
        evening.run(day)
    table = evening.store.events()
    assert table[["source", "status", "ex_date"]].values.tolist() == [["yahoo", ev.CONFIRMED, DAYS[4]]]
    assert evening.messages == []


def test_a_time_limit_does_not_skip_the_same_tickers_every_night(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    evening = Evening(tmp_path, {"A": flat(10), "B": flat(20), "C": flat(30)})
    evening.start()
    asked: list[str] = []
    answer = evening.yahoo

    def first_batch_only(symbols: dict[int, str], *args: Any) -> crosscheck.YahooData:
        asked.append(next(iter(symbols.values())))
        first = dict(list(symbols.items())[:1])
        return download(first, args[0], args[1], answer)

    download = crosscheck.download
    monkeypatch.setattr(crosscheck, "download", first_batch_only)
    for day in DAYS[2:5]:
        evening.run(day)
    evening.positions = {"B"}
    evening.run(DAYS[5])
    assert sorted(asked[:3]) == ["A", "B", "C"] and asked[3] == "B"


def test_a_day_with_many_different_closes_is_reported_once(tmp_path: Path):
    evening = Evening(tmp_path, {f"T{i}": flat(10) for i in range(8)})
    evening.yahoo = fake_yahoo({f"T{i}": flat(10) | ({DAYS[2]: (10.1, 10.1)} if i < 6 else {}) for i in range(8)})
    evening.start()
    report = evening.run(DAYS[2])
    assert report.doubtful_days == {DAYS[2].isoformat(): {"compared": 8, "different": 6}} and report.complete
    evening.run(DAYS[3])
    assert [title for title, _ in evening.messages] == ["Market data: closes differ from Yahoo"]
    assert evening.store.sessions()[DAYS[2].isoformat()]["different"] == 6
    assert holds.held_ids(evening.store.holds()) == set()
    used = evening.store.prices(DAYS[2], DAYS[3]).query("security_id == 1")
    assert used[["close", "high", "flags"]].values.tolist() == [[10.1, 10.1, 2], [10, 10, 0]]
    assert evening.store.bars("alpaca", DAYS[2], DAYS[2])["close"].tolist() == [10.0] * 8
    # Alpaca corrects the day: its own close counts again.
    for i in range(6):
        evening.prices[f"T{i}"][DAYS[2]] = (10.1, 10.1)
    evening.run(DAYS[4])
    assert evening.store.closes().empty
    assert evening.store.prices(DAYS[2], DAYS[2])["flags"].tolist() == [0] * 8


def test_yahoo_is_asked_for_a_part_every_night_without_gaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "YAHOO_TICKERS_PER_NIGHT", 2)
    evening = Evening(tmp_path, {f"T{i}": flat(10) for i in range(8)})
    evening.start()
    assert evening.run(DAYS[0]).yahoo["asked"] == 8  # the first fill asks for all
    assert [evening.run(day).yahoo["asked"] for day in DAYS[1:]] == [2] * 8
    per_security = evening.store.bars("yahoo", DAYS[0], DAYS[5]).groupby("security_id").size()
    assert per_security.tolist() == [6] * 8


def test_a_doubt_is_held_at_once_and_reported_once_on_the_second_night(tmp_path: Path):
    evening = Evening(tmp_path, {"A": {d: (100, 100) if d < DAYS[4] else (10, 10) for d in DAYS}, "B": flat(5)})
    evening.yahoo = fake_yahoo({"B": flat(5)})
    evening.start()
    evening.run(DAYS[4])
    assert holds.held_ids(evening.store.holds()) == {1} and evening.messages == []
    evening.run(DAYS[5])
    evening.run(DAYS[6])
    assert [title for title, _ in evening.messages] == ["Market data: tickers need a decision"]


def test_a_doubt_with_an_open_position_is_reported_the_same_night(tmp_path: Path):
    evening = Evening(tmp_path, {"A": {d: (100, 100) if d < DAYS[4] else (10, 10) for d in DAYS}})
    evening.yahoo = fake_yahoo({})
    evening.positions = {"A"}
    evening.start()
    evening.run(DAYS[4])
    assert "OPEN POSITION" in evening.messages[0][1]


def test_a_rename_keeps_the_id_and_the_history(tmp_path: Path):
    evening = Evening(tmp_path, {"OLD": flat(10), "B": flat(5)})
    evening.start()
    evening.run(DAYS[4])
    evening.alpaca.actions = {"name_changes": [{"id": "n", "old_symbol": "OLD", "new_symbol": "NEW", "process_date": DAYS[5].isoformat()}]}
    evening.alpaca.listed = assets(("NEW", True), ("B", True))
    evening.prices["NEW"] = evening.prices.pop("OLD")
    report = evening.run(DAYS[5])
    assert report.renamed == ["OLD->NEW"] and report.new_securities == 0
    assert evening.store.bars("alpaca", DAYS[0], DAYS[5])["security_id"].value_counts().to_dict() == {1: 6, 2: 6}


def test_too_few_securities_make_the_session_incomplete_and_it_is_repeated(tmp_path: Path):
    prices = {f"S{chr(65 + i)}": flat(10) for i in range(20)}
    evening = Evening(tmp_path, prices)
    evening.start()
    evening.run(DAYS[3])
    kept = {s: {d: v for d, v in days.items() if d != DAYS[4] or s < "SK"} for s, days in prices.items()}
    evening.alpaca.prices = kept
    report = evening.run(DAYS[4])
    assert not report.complete and not evening.store.is_complete(DAYS[4])
    assert evening.messages[0][0] == "Market data: download incomplete"
    evening.alpaca.prices = prices
    assert evening.run(DAYS[4]).complete


def test_no_bars_at_all_is_a_failure(tmp_path: Path):
    evening = Evening(tmp_path, {"A": flat(10)})
    evening.start()
    evening.alpaca.prices = {}
    with pytest.raises(RunFailed):
        evening.run(DAYS[3])


def test_base_check_holds_securities_with_another_price_basis(tmp_path: Path):
    evening = Evening(tmp_path, {"A": flat(10), "B": flat(20)})
    evening.start()
    evening.run(DAYS[3])
    base = pd.DataFrame([{"security_id": i, "date": d, "close": c, "volume": 1.0} for i, c in ((1, 10.0), (2, 200.0)) for d in DAYS[:2]])
    assert evening.job(_evening(DAYS[3])).check_base(base) == 2
    assert holds.held_ids(evening.store.holds()) == {2}
