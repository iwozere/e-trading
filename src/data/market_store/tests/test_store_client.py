"""Tests for the files and the Alpaca client."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.data.market_store.alpaca_client import AlpacaClient, AlpacaError
from src.data.market_store.store import MarketStore, NotTheWriter
from src.data.market_store.tests.helpers import DAYS, bar, bars


def test_add_bars_keeps_missing_rows_and_records_corrections(tmp_path: Path):
    store = MarketStore(tmp_path)
    store.add_bars("alpaca", DAYS[0], bars(bar(1, DAYS[0], 10), bar(2, DAYS[0], 20)))
    added, corrections = store.add_bars("alpaca", DAYS[0], bars(bar(2, DAYS[0], 21), bar(3, DAYS[0], 30)))
    assert added == 1
    assert corrections[["security_id", "close", "new_close"]].values.tolist() == [[2, 20, 21]]
    assert dict(store.bars_on("alpaca", DAYS[0])[["security_id", "close"]].values.tolist()) == {1: 10, 2: 21, 3: 30}


def test_add_bars_twice_changes_nothing(tmp_path: Path):
    store = MarketStore(tmp_path)
    frame = bars(bar(1, DAYS[0], 10))
    store.add_bars("alpaca", DAYS[0], frame)
    written = store.bar_path("alpaca", DAYS[0]).stat().st_mtime_ns
    added, corrections = store.add_bars("alpaca", DAYS[0], frame)
    assert (added, len(corrections)) == (0, 0)
    assert store.bar_path("alpaca", DAYS[0]).stat().st_mtime_ns == written


def test_bars_selects_days_and_source(tmp_path: Path):
    store = MarketStore(tmp_path)
    for day in DAYS[:3]:
        store.add_bars("alpaca", day, bars(bar(1, day, 10)))
    store.add_bars("yahoo", DAYS[0], bars(bar(1, DAYS[0], 99)))
    assert store.bars("alpaca", DAYS[1], DAYS[2])["date"].tolist() == DAYS[1:3]
    assert store.days("yahoo") == [DAYS[0]]


def test_copy_on_another_machine_is_read_only(tmp_path: Path):
    MarketStore(tmp_path, hostname="pi").claim()
    with MarketStore(tmp_path, hostname="pi").writing():
        pass
    with pytest.raises(NotTheWriter), MarketStore(tmp_path, hostname="pc").writing():
        pass


class Response:
    def __init__(self, status: int, content: Any) -> None:
        self.status_code, self._content, self.text = status, content, str(content)

    def json(self) -> Any:
        return self._content


class Session:
    def __init__(self, answer: Any) -> None:
        self.headers: dict[str, str] = {}
        self.answer = answer
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float) -> Response:
        self.calls.append(params)
        return self.answer(len(self.calls), params)


def client(answer: Any, **options: Any) -> tuple[AlpacaClient, Session, list[float]]:
    session, waits = Session(answer), []  # type: ignore[var-annotated]
    return AlpacaClient("k", "s", session=session, sleep=waits.append, **options), session, waits  # type: ignore[arg-type]


BAR = {"t": "2026-12-01T05:00:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 5, "vw": 1.5, "n": 3}


def test_daily_bars_follows_pages_and_uses_the_new_york_date():
    def answer(call: int, params: dict[str, Any]) -> Response:
        return Response(200, {"bars": {f"S{call}": [BAR]}, "next_page_token": "x" if call == 1 else None})

    alpaca, session, _ = client(answer)
    frame = alpaca.daily_bars(["S1", "S2"], DAYS[0], DAYS[0])
    assert frame["symbol"].tolist() == ["S1", "S2"]
    assert frame["date"].tolist() == [date(2026, 12, 1)] * 2
    assert session.calls[1]["page_token"] == "x"
    assert session.calls[0]["adjustment"] == "raw"


@pytest.mark.parametrize("day, stamp", [(date(2026, 12, 30), "2026-12-30T00:00:00-05:00"), (date(2026, 7, 1), "2026-07-01T00:00:00-04:00")])
def test_bars_end_at_the_stamp_of_the_last_session(day: date, stamp: str):
    """A plain date reaches to the end of the day, which the free plan refuses on the evening of that day."""
    alpaca, session, _ = client(lambda call, params: Response(200, {"bars": {}}))
    alpaca.daily_bars(["A"], day, day)
    assert session.calls[0]["end"] == stamp


def test_one_invalid_symbol_does_not_lose_the_batch():
    def answer(call: int, params: dict[str, Any]) -> Response:
        if "BAD" in params["symbols"].split(","):
            return Response(400, '{"message":"invalid symbol: BAD"}')
        return Response(200, {"bars": {"GOOD": [BAR]}})

    alpaca, _, _ = client(answer)
    assert alpaca.daily_bars(["BAD", "GOOD"], DAYS[0], DAYS[0])["symbol"].tolist() == ["GOOD"]


def test_retries_when_throttled_but_not_when_refused():
    alpaca, session, waits = client(lambda call, params: Response(429 if call < 3 else 200, {"corporate_actions": {}}))
    assert alpaca.corporate_actions(DAYS[0], DAYS[1]) == {}
    assert len(session.calls) == 3 and len(waits) == 2
    alpaca, session, _ = client(lambda call, params: Response(403, "forbidden"))
    with pytest.raises(AlpacaError):
        alpaca.corporate_actions(DAYS[0], DAYS[1])
    assert len(session.calls) == 1


def test_stays_below_the_request_limit():
    alpaca, _, waits = client(lambda call, params: Response(200, {"corporate_actions": {}}), requests_per_minute=2, clock=lambda: 0.0)
    for _ in range(3):
        alpaca.corporate_actions(DAYS[0], DAYS[1])
    assert waits == [60.0]


def test_assets_leaves_out_otc_and_cusip_listings():
    rows = [{"symbol": s, "name": s, "exchange": e, "status": t} for s, e, t in
            (("A", "NYSE", "active"), ("BRK.B", "NYSE", "inactive"), ("OTCX", "OTC", "active"), ("0029900E0", "NYSE", "inactive"))]
    alpaca, _, _ = client(lambda call, params: Response(200, rows))
    assert alpaca.assets()[["symbol", "listed"]].values.tolist() == [["A", True], ["BRK.B", False]]
