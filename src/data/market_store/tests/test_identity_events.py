"""Tests for security ids, ticker changes and the events table."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.data.market_store import events as ev
from src.data.market_store.config import NEW_ID_OFFSET
from src.data.market_store.identity import Rename, SymbolTable, build_symbols, is_common, renames, ticker_history, yahoo_symbol
from src.data.market_store.tests.helpers import DAYS, assets, bar, bars, dividend, events, split

START, BASE = DAYS[0], date(2026, 11, 30)
WINDOW = (date(2026, 11, 1), date(2027, 11, 1))


@pytest.mark.parametrize("alpaca, yahoo", [("AAPL", "AAPL"), ("BRK.B", "BRK-B"), ("BAC.PRB", "BAC-PB"), ("OXY.WS", "OXY-WT"), ("AAC.U", "AAC-UN")])
def test_yahoo_symbol(alpaca: str, yahoo: str):
    assert yahoo_symbol(alpaca) == yahoo


def test_is_common():
    assert is_common("BRK.B", "Berkshire Hathaway") and is_common("GOOGL", "Alphabet") and is_common("SCQCR", "Screwcorp Inc.")
    assert not is_common("BAC.PRB", "Bank of America") and not is_common("DAVEW", "Dave Inc. Warrants") and not is_common("AAC.U", "Ares")


def test_ticker_history_walks_back_through_a_chain():
    chain = [Rename(DAYS[0], "A", "B"), Rename(DAYS[3], "B", "C")]
    assert ticker_history("C", chain, BASE) == [("C", DAYS[3]), ("B", DAYS[0]), ("A", None)]
    assert ticker_history("C", chain, DAYS[1]) == [("C", DAYS[3]), ("B", None)]


def test_new_store_gives_a_renamed_security_the_id_of_its_old_ticker():
    table = build_symbols(assets(("NEW", True), ("FRESH", True)), [Rename(DAYS[2], "OLD", "NEW")], BASE, START, {"OLD": 7}.get)
    rows = table[table["security_id"] == 7].sort_values("valid_from")
    assert rows[["symbol", "valid_from", "valid_to"]].values.tolist() == [["OLD", DAYS[0], DAYS[1]], ["NEW", DAYS[2], None]]
    assert table.loc[table["symbol"] == "FRESH", "security_id"].tolist() == [NEW_ID_OFFSET]


def _table(*names: str) -> SymbolTable:
    ids = {name: i for i, name in enumerate(names, 1)}
    return SymbolTable(build_symbols(assets(*((n, True) for n in names)), [], BASE, START, ids.get))


def test_apply_renames_twice_has_one_effect_and_future_changes_wait():
    table = _table("OLD")
    change = Rename(DAYS[4], "OLD", "NEW")
    assert table.apply_renames([change], DAYS[3]) == []
    assert table.apply_renames([change], DAYS[4]) == [change]
    assert table.apply_renames([change], DAYS[5]) == []
    assert table.current()["NEW"]["security_id"] == 1
    lookup = table.resolver()
    assert (lookup("OLD", DAYS[0]), lookup("NEW", DAYS[5]), lookup("NONE", DAYS[0])) == (1, 1, None)


def test_a_ticker_that_is_handed_over_closes_its_former_owner():
    table = _table("A", "B")
    table.apply_renames([Rename(DAYS[4], "A", "B")], DAYS[4])
    lookup = table.resolver()
    assert (lookup("B", DAYS[3]), lookup("B", DAYS[4])) == (2, 1)
    assert sum(row["symbol"] == "B" and row["valid_to"] is None for row in table.rows) == 1


def _newcomer(new_price: float) -> tuple[SymbolTable, list[Rename]]:
    table = _table("GONE")
    listing = assets(("GONE", False), ("NEW", True))
    newcomers = table.update_listings(listing)
    stored = bars(*(bar(1, d, 10 + i, volume=100 + i) for i, d in enumerate(DAYS[:4])))
    downloaded = pd.DataFrame([{"symbol": "NEW", "date": d, "close": new_price + i, "volume": 100.0 + i} for i, d in enumerate(DAYS[:5])])
    return table, table.add_new(newcomers, listing, downloaded, stored, DAYS[4])


def test_unannounced_rename_is_found_by_identical_bars():
    table, found = _newcomer(10.0)
    assert found == [Rename(DAYS[4], "GONE", "NEW")]
    assert table.current()["NEW"]["security_id"] == 1


def test_real_newcomer_gets_a_new_id():
    table, found = _newcomer(50.0)
    assert found == []
    assert table.current()["NEW"]["security_id"] == NEW_ID_OFFSET


def test_normalise_reads_every_type_and_reports_problems():
    frame, problems = ev.normalise({
        "cash_dividends": [dividend("d", "A", "2026-12-01", 0.5), dividend("cad", "A", "2026-12-02", 0.5, currency="CAD")],
        "forward_splits": [split("f", "A", "2026-12-01", 10, 1)],
        "reverse_splits": [split("r", "A", "2026-12-04", 1, 20, new_symbol="B")],
        "stock_dividends": [{"id": "s", "symbol": "A", "ex_date": "2026-12-01", "process_date": "2026-12-20", "rate": 1.05}],
        "spin_offs": [{"id": "x", "source_symbol": "A", "new_symbol": "C", "new_rate": 1, "source_rate": 4, "ex_date": "2026-12-01", "process_date": "2026-12-01"}],
        "name_changes": [{"id": "same", "old_symbol": "A", "new_symbol": "A", "process_date": "2026-12-01"}],
        "partial_calls": [{"id": "p"}], "surprises": [{"id": "?"}], "cash_mergers": [{"id": "broken", "process_date": "2026-12-01"}],
    })
    rows = frame.set_index("event_id")
    assert rows.loc["cad", "status"] == ev.SUSPECT and rows.loc["d", "status"] == ev.CONFIRMED
    assert (rows.loc["r", "numerator"], rows.loc["r", "denominator"]) == (1, 20)
    assert rows.loc["s", "numerator"] == 1.05 and rows.loc["x", "rate"] == 0.25
    assert renames(frame) == [Rename(date(2026, 12, 4), "A", "B")]
    assert "same" not in rows.index
    assert len(problems) == 2


def test_an_event_counts_once_but_two_amounts_on_a_day_stay():
    frame = ev.mark_duplicates(events({"cash_dividends": [
        dividend("a", "A", "2026-12-01", 0.46), dividend("b", "A", "2026-12-01", 0.46), dividend("c", "A", "2026-12-01", 0.75, special=True)]}, {"A": 1}))
    assert frame.set_index("event_id")["status"].to_dict() == {"a": ev.CONFIRMED, "b": ev.DUPLICATE, "c": ev.CONFIRMED}


def test_merge_keeps_status_rejudges_changes_and_rejects_withdrawn_events():
    ids = {"A": 1, "B": 2, "C": 3, "D": 4}
    first = {"forward_splits": [split(s.lower(), s, "2026-12-01", 2, 1) for s in ids]}
    stored = events(first, ids).assign(status=ev.CONFIRMED)
    stored.loc[stored["event_id"] == "d", ["status", "decided_by"]] = [ev.REJECTED, "owner"]
    second = events({"forward_splits": [split("a", "A", "2026-12-01", 2, 1), split("b", "B", "2026-12-01", 3, 1), split("d", "D", "2026-12-01", 9, 1)]}, ids)
    out = ev.merge(stored, second, *WINDOW).set_index("event_id")
    assert out["status"].to_dict() == {"a": ev.CONFIRMED, "b": ev.PENDING, "c": ev.REJECTED, "d": ev.REJECTED}
    assert out.loc["d", "numerator"] == 2
    again = ev.merge(out.reset_index(drop=False), events(first, ids), *WINDOW).set_index("event_id")
    assert again.loc["c", "status"] == ev.PENDING  # reported again, so it is judged again


def test_merge_leaves_events_outside_the_requested_window():
    stored = events({"cash_dividends": [dividend("old", "A", "2026-12-01", 1.0)]}, {"A": 1})
    out = ev.merge(stored, stored.iloc[:0], date(2026, 12, 2), date(2027, 1, 1))
    assert out["status"].tolist() == [ev.CONFIRMED]
