"""Tests for P17 DilutionAgent (EDGAR form types + 8-K item codes)."""

import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p17_penny_stocks.agents import dilution_agent
from src.ml.pipeline.p17_penny_stocks.agents.dilution_agent import DilutionAgent, classify_8k_items, parse_8k_items
from src.ml.pipeline.p17_penny_stocks.config import P17ScoringConfig
from src.ml.pipeline.p17_penny_stocks.models.candidate import Candidate

TARGET = "2026-12-24"


class _FakeEdgar:
    """Stands in for EdgarDownloader: returns canned submissions rows per CIK."""

    def __init__(self, filings: Dict[int, List[Dict[str, Any]]]) -> None:
        self.filings = filings

    def get_recent_filings(self, cik: int, since: Optional[datetime] = None, force_refresh: bool = False) -> List[Dict[str, Any]]:
        return self.filings.get(cik, [])


def _8k(filing_date: str, items: Any) -> Dict[str, Any]:
    """Build a submissions row as EDGAR serves it: no filing text, only form/date/items."""
    return {"form": "8-K", "filingDate": filing_date, "items": items, "primaryDocDescription": "8-K"}


def _run(monkeypatch: pytest.MonkeyPatch, filings: List[Dict[str, Any]]) -> Candidate:
    monkeypatch.setattr(dilution_agent, "EdgarDownloader", lambda: _FakeEdgar({1111: filings}))
    monkeypatch.setattr(dilution_agent, "build_cik_map", lambda _edgar, _tickers: {"AAA": 1111})
    agent = DilutionAgent(P17ScoringConfig(), results_dir=Path("."), target_date=TARGET)
    candidate = Candidate(ticker="AAA")
    agent.run([candidate])
    return candidate


def test_parse_8k_items_splits_and_strips() -> None:
    assert parse_8k_items("1.01, 3.02,9.01") == frozenset({"1.01", "3.02", "9.01"})


def test_parse_8k_items_handles_empty_and_missing() -> None:
    assert parse_8k_items("") == frozenset()
    assert parse_8k_items(None) == frozenset()


def test_classify_holder_rights_change_is_reverse_split() -> None:
    assert classify_8k_items(frozenset({"3.03", "5.03", "9.01"})) == ["reverse_split"]


def test_classify_unregistered_equity_with_debt_is_convertible() -> None:
    assert classify_8k_items(frozenset({"1.01", "2.03", "3.02"})) == ["convertible"]


def test_classify_unregistered_equity_without_debt_is_warrants() -> None:
    assert classify_8k_items(frozenset({"1.01", "3.02", "9.01"})) == ["warrants"]


def test_classify_charter_amendment_alone_is_not_penalised() -> None:
    assert classify_8k_items(frozenset({"5.03", "9.01"})) == []


def test_classify_reverse_split_and_financing_in_one_filing() -> None:
    assert classify_8k_items(frozenset({"3.03", "3.02"})) == ["reverse_split", "warrants"]


def test_reverse_split_8k_applies_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _run(monkeypatch, [_8k("2026-12-01", "3.03,5.03,9.01")])
    assert c.dilution_penalty == P17ScoringConfig().penalty_reverse_split
    assert c.dilution_signals == ["reverse_split_2026-12"]


def test_convertible_and_warrant_8ks_sum_penalties(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = P17ScoringConfig()
    c = _run(monkeypatch, [_8k("2026-11-20", "1.01,2.03,3.02,9.01"), _8k("2026-10-15", "1.01,3.02")])
    assert c.dilution_penalty == cfg.penalty_convertible_debt + cfg.penalty_warrant_issuance
    assert c.dilution_signals == ["convertible_2026-11", "warrants_2026-10"]


def test_8k_older_than_lookback_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _run(monkeypatch, [_8k("2026-08-01", "3.03")])  # 145 days before TARGET > 90-day window
    assert c.dilution_penalty == 0.0
    assert c.dilution_signals == []


def test_routine_8k_is_not_penalised(monkeypatch: pytest.MonkeyPatch) -> None:
    c = _run(monkeypatch, [_8k("2026-12-10", "2.02,9.01"), _8k("2026-12-11", "")])
    assert c.dilution_penalty == 0.0


def test_shelf_and_8k_penalties_combine(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = P17ScoringConfig()
    shelf = {"form": "S-3", "filingDate": "2026-06-01", "items": "", "primaryDocDescription": "S-3"}
    c = _run(monkeypatch, [shelf, _8k("2026-12-01", "3.02")])
    assert c.dilution_penalty == cfg.penalty_shelf_offering + cfg.penalty_warrant_issuance
    assert c.dilution_signals == ["shelf_S-3_2026-06", "warrants_2026-12"]
