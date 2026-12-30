"""Tests for the checks, the second source, holds and messages."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.data.market_store import alerts, checks, crosscheck, holds, schemas
from src.data.market_store import events as ev
from src.data.market_store.checks import Finding
from src.data.market_store.store import empty
from src.data.market_store.tests.helpers import DAYS, NOW, bar, bars, events, fake_yahoo, flat, later, split

EX = DAYS[4]


def _around(before: float, after: float, security_id: int = 1) -> pd.DataFrame:
    return bars(bar(security_id, DAYS[3], before), bar(security_id, EX, after))


@pytest.mark.parametrize("ratio, before, after, fits", [
    (10, 1200, 119, True), (0.05, 0.5, 8, True), (0.1, 0.68, 0.676, False), (0.2, 0.257, 2.65, False), (0.5, 15.47, 4.85, False), (1.05, 50, 49, True)])
def test_split_fits(ratio: float, before: float, after: float, fits: bool):
    assert checks.split_fits(ratio, before, after) is fits


def _split(new: float, old: float) -> pd.DataFrame:
    return events({"forward_splits": [split("s", "A", EX.isoformat(), new, old)]}, {"A": 1})


def test_split_is_confirmed_doubted_or_waits():
    confirmed, none = checks.check_splits(_split(10, 1), _around(100, 10))
    assert confirmed["status"].tolist() == [ev.CONFIRMED] and none == []
    doubted, findings = checks.check_splits(_split(10, 1), _around(100, 99))
    assert doubted["status"].tolist() == [ev.SUSPECT] and findings[0].key == "split:s"
    waiting, none = checks.check_splits(_split(10, 1), bars(bar(1, DAYS[3], 100), bar(1, EX, 100, volume=0)))
    assert waiting["status"].tolist() == [ev.PENDING] and none == []


def test_jumps_ignore_known_splits_and_unchecked_securities():
    prices = pd.concat([_around(100, 10), _around(100, 10, 2), _around(100, 99, 3), _around(100, 10, 4)])
    found = checks.find_jumps(_split(10, 1), prices, DAYS[0], {1, 2, 3})
    assert [f.security_id for f in found] == [2]


def _spinoff(child: str, rate: float) -> pd.DataFrame:
    raw = {"id": "x", "source_symbol": "A", "new_symbol": child, "new_rate": rate, "source_rate": 1, "ex_date": EX.isoformat(), "process_date": EX.isoformat()}
    return events({"spin_offs": [raw]}, {"A": 1})


@pytest.mark.parametrize("child, rate, after, status, amount", [
    ("KID", 0.5, 95, ev.SUSPECT, 5.0), ("KID", 0.1, 99, ev.CONFIRMED, 1.0), ("9CVR1", 1, 99, ev.CONFIRMED, None), ("9CVR1", 1, 80, ev.SUSPECT, None)])
def test_spinoffs(child: str, rate: float, after: float, status: str, amount: float | None):
    prices = pd.concat([_around(100, after), bars(bar(2, EX, 10))])
    out, findings = checks.check_spinoffs(_spinoff(child, rate), prices, {"KID": 2}, DAYS[-1])
    assert out["status"].tolist() == [status]
    assert (None if pd.isna(out["amount"].iloc[0]) else out["amount"].iloc[0]) == amount
    assert bool(findings) is (status == ev.SUSPECT)


def test_coverage_counts_only_securities_that_trade_every_day():
    rows = [bar(i, d, 10) for i in range(100) for d in DAYS[:3]] + [bar(500, DAYS[0], 10)]
    full = bars(*rows, *(bar(i, DAYS[3], 10) for i in range(99)))
    state = checks.coverage(full, DAYS[3])
    assert (state["expected"], state["coverage"], state["complete"]) == (100, 0.99, True)
    assert not checks.coverage(bars(*rows, *(bar(i, DAYS[3], 10) for i in range(90))), DAYS[3])["complete"]
    assert not checks.coverage(bars(*rows), DAYS[3])["complete"]


def _yahoo(prices: dict[str, dict[date, tuple[float, float]]], splits: dict[str, tuple[date, float]] | None = None) -> crosscheck.YahooData:
    return crosscheck.download({1: "A"}, DAYS[0], DAYS[-1], fake_yahoo(prices, splits))


def _moved(before: float, after: float) -> dict[date, tuple[float, float]]:
    return {d: (before, before) if d < EX else (after, after) for d in DAYS}


def _alpaca(before: float, after: float) -> pd.DataFrame:
    return bars(*(bar(1, d, o, c) for d, (o, c) in _moved(before, after).items()))


NO_EVENTS = empty(schemas.EVENTS)
JUMP = Finding(f"jump:1:{EX}", 1, "unexplained_jump", "jump", event_date=EX)


def test_yahoo_prices_are_stored_raw():
    data = _yahoo({"A": _moved(100, 10)}, {"A": (EX, 10.0)})
    assert data.bars["close"].tolist() == [100.0] * 4 + [10.0] * 5


def test_yahoo_explains_a_jump_with_a_split():
    result = crosscheck.settle([JUMP], _alpaca(100, 10), _yahoo({"A": _moved(100, 10)}, {"A": (EX, 10.0)}), NO_EVENTS)
    assert [f.numerator for f in result.new_splits] == [10.0] and result.still_open == [] and result.settled == {JUMP.key}


def test_a_known_split_does_not_explain_a_later_jump():
    """RETO: split 1:50 on 2026-12-21, crash on 2026-12-24. The split was counted twice."""
    known = events({"reverse_splits": [split("s", "A", DAYS[2].isoformat(), 1, 50)]}, {"A": 1})
    prices = {d: (0.1, 0.1) if d < DAYS[2] else (5, 5) if d < EX else (0.3, 0.3) for d in DAYS}
    ours = bars(*(bar(1, d, o, c) for d, (o, c) in prices.items()))
    result = crosscheck.settle([JUMP], ours, _yahoo({"A": prices}, {"A": (DAYS[2], 0.02)}), known)
    assert result.new_splits == [] and result.settled == {JUMP.key}
    unknown = crosscheck.settle([JUMP], ours, _yahoo({"A": prices}, {"A": (DAYS[2], 0.02)}), NO_EVENTS)
    assert unknown.new_splits == [] and [f.numerator for f in unknown.still_open] == [0.02]


def test_a_split_from_yahoo_gives_way_to_alpacas():
    """SMX: 0.357 at Yahoo, 1:2.8 at Alpaca."""
    both = pd.concat([_split(1, 2.8), ev.yahoo_split("k", 1, "A", DAYS[5], 0.357, 1.0, "fits")], ignore_index=True)
    out = ev.mark_duplicates(both)
    assert dict(zip(out["source"], out["status"])) == {"alpaca": ev.PENDING, "yahoo": ev.DUPLICATE}
    other = pd.concat([_split(1, 2.8), ev.yahoo_split("k", 2, "B", DAYS[5], 0.357, 1.0, "fits")], ignore_index=True)
    assert ev.DUPLICATE not in ev.mark_duplicates(other)["status"].tolist()


def test_a_yahoo_split_that_does_not_fit_stays_a_proposal():
    result = crosscheck.settle([JUMP], _alpaca(100, 10), _yahoo({"A": _moved(100, 10)}, {"A": (EX, 2.0)}), NO_EVENTS)
    assert result.new_splits == [] and result.still_open[0].numerator == 2.0


def test_equal_prices_without_a_split_mean_a_real_move():
    result = crosscheck.settle([JUMP], _alpaca(100, 40), _yahoo({"A": _moved(100, 40)}), NO_EVENTS)
    assert result.settled == {JUMP.key} and result.not_happened == {}


def test_a_split_nobody_sees_did_not_happen():
    doubt = Finding("split:s", 1, "split_does_not_fit", "split", "s", EX, 1.0, 10.0)
    result = crosscheck.settle([doubt], _alpaca(5, 5), _yahoo({"A": _moved(5, 5)}), NO_EVENTS)
    assert list(result.not_happened) == ["s"]


def test_without_yahoo_data_the_doubt_stays():
    assert crosscheck.settle([JUMP], _alpaca(100, 10), _yahoo({}), NO_EVENTS).still_open == [JUMP]


def test_compare_finds_different_closes():
    findings, fine = crosscheck.compare(_alpaca(10, 10), _yahoo({"A": flat(11)}), DAYS[-1])
    assert [f.key for f in findings] == ["price:1"] and fine == set()
    assert crosscheck.compare(_alpaca(10, 10), _yahoo({"A": flat(10.1)}), DAYS[-1]) == ([], {"price:1"})


def test_compare_ignores_cent_rounding_and_a_single_small_difference():
    assert crosscheck.compare(_alpaca(0.097, 0.097), _yahoo({"A": flat(0.1)}), DAYS[-1]) == ([], {"price:1"})
    one_day = flat(10) | {DAYS[-1]: (10.5, 10.5)}
    assert crosscheck.compare(_alpaca(10, 10), _yahoo({"A": one_day}), DAYS[-1]) == ([], {"price:1"})
    wide = flat(10) | {DAYS[-1]: (12, 12)}
    assert [f.key for f in crosscheck.compare(_alpaca(10, 10), _yahoo({"A": wide}), DAYS[-1])[0]] == ["price:1"]


def test_closes_not_compared_again_are_kept_and_wide_differences_are_not_replaced():
    ours = pd.concat([_alpaca(10, 10), bars(bar(2, DAYS[-1], 10))])
    theirs = ours.assign(close=ours["security_id"].map({1: 10.2, 2: 15.0}))
    first = crosscheck.replace_closes(empty(schemas.CLOSES), ours, theirs, {DAYS[-1]})
    assert first[["security_id", "date", "close_yahoo"]].values.tolist() == [[1, DAYS[-1], 10.2]]
    assert len(crosscheck.replace_closes(first, ours, theirs[theirs["security_id"] == 2], {DAYS[-1]})) == 1
    assert crosscheck.replace_closes(first, ours, ours, {DAYS[-1]}).empty


@pytest.mark.parametrize("stored, expected", [(200.0, 100.0), (50.0, 100.0), (100.0, 100.0), (130.0, 130.0)])
def test_align_undoes_only_a_difference_of_exactly_one_split(stored: float, expected: float):
    ours = _alpaca(100, 50)
    theirs = _alpaca(stored, 50).assign(source="yahoo")
    out = crosscheck.align(theirs, ours, _split(2, 1))
    assert out["close"].tolist() == [expected] * 4 + [50.0] * 5
    assert out["volume"].iloc[0] == pytest.approx(1000 * stored / expected)


def test_align_handles_a_split_of_the_next_day():
    ours = bars(*(bar(1, d, 0.46) for d in DAYS[:4]))
    out = crosscheck.align(ours.assign(open=4.6, high=4.6, low=4.6, close=4.6), ours, _split(1, 10))
    assert out["close"].tolist() == pytest.approx([0.46] * 4)


def test_rate_limit_stops_after_two_waits():
    from yfinance.exceptions import YFRateLimitError

    def fetch(*args: object) -> dict[str, pd.DataFrame]:
        raise YFRateLimitError()

    waits: list[float] = []
    data = crosscheck.download({1: "A"}, DAYS[0], DAYS[-1], fetch, sleep=waits.append)
    assert len(waits) == 2 and data.asked == 0 and data.stopped is not None


def test_missing_answers_without_an_error_are_reported():
    data = crosscheck.download({1: "A", 2: "B"}, DAYS[0], DAYS[-1], fake_yahoo({"A": flat(10)}))
    assert data.asked == 2 and data.stopped == "only 1 of 2 tickers answered"


PRICE = Finding("price:1", 1, "price_mismatch", "differs")


def test_hold_counts_nights_and_clears():
    table = holds.update(empty(schemas.HOLDS), [PRICE], [], DAYS[0], {1: "A"})
    table = holds.update(table, [PRICE], [], DAYS[0], {1: "A"})  # second run on the same evening
    assert table["nights"].tolist() == [1]
    table = holds.update(table, [PRICE], [], DAYS[1], {1: "A"})
    assert table["nights"].tolist() == [2] and holds.held_ids(table) == {1}
    table = holds.update(table, [], ["price:1"], DAYS[2], {1: "A"})
    assert table["status"].tolist() == [holds.CLEARED] and holds.held_ids(table) == set()


def test_alerts_wait_for_the_second_night_unless_a_position_is_open():
    table = holds.update(empty(schemas.HOLDS), [PRICE], [], DAYS[0], {1: "A"})
    assert holds.due_for_alert(table, set(), NOW).empty
    assert len(holds.due_for_alert(table, {"A"}, NOW)) == 1
    table = holds.update(table, [PRICE], [], DAYS[1], {1: "A"})
    assert len(holds.due_for_alert(table, set(), NOW)) == 1
    table["alerted_at"] = pd.Timestamp(NOW)
    assert holds.due_for_alert(table, set(), later(6)).empty
    assert len(holds.due_for_alert(table, set(), later(7))) == 1


def _open(finding: Finding) -> pd.DataFrame:
    return holds.update(empty(schemas.HOLDS), [finding], [], DAYS[0], {1: "A"})


def test_decide_a_split():
    finding = Finding("split:s", 1, "split_does_not_fit", "x", "s", EX, 10.0, 1.0)
    table, out, _ = holds.decide(_open(finding), _split(10, 1), 1, True, "owner")
    assert out[["status", "decided_by"]].values.tolist() == [[ev.CONFIRMED, "owner"]]
    assert holds.held_ids(holds.update(table, [finding], [], DAYS[1], {1: "A"})) == set()  # a decided case stays closed


def test_decide_a_jump_needs_a_proposal():
    with pytest.raises(ValueError, match="nothing to accept"):
        holds.decide(_open(JUMP), empty(schemas.EVENTS), 1, True, "owner")
    proposal = Finding(JUMP.key, 1, JUMP.kind, "x", None, EX, 1.0, 10.0)
    _, out, _ = holds.decide(_open(proposal), empty(schemas.EVENTS), 1, True, "owner")
    assert out[["type", "ex_date", "denominator", "status"]].values.tolist() == [[ev.SPLIT, EX, 10.0, ev.CONFIRMED]]


def test_rejecting_prices_keeps_the_security_out():
    table, _, _ = holds.decide(_open(PRICE), empty(schemas.EVENTS), 1, False, "owner")
    assert holds.held_ids(holds.update(table, [], ["price:1"], DAYS[1], {1: "A"})) == {1}
    with pytest.raises(ValueError, match="no open hold"):
        holds.decide(table, empty(schemas.EVENTS), 99, True, "owner")


def test_message_names_ticker_reason_and_full_command():
    text = alerts.holds_message(_open(PRICE), {"A"}, Path("/data/market-store"))
    assert "[1] A: differs" in text and "OPEN POSITION" in text
    assert "cli.py --data-root" in text and "accept NUMBER" in text and "cd " in text
