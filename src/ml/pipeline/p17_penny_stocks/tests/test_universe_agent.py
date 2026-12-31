"""UniverseAgent: how the Yahoo snapshot deals with refused requests."""

import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p17_penny_stocks.agents import universe_agent
from src.ml.pipeline.p17_penny_stocks.agents.universe_agent import UniverseAgent
from src.ml.pipeline.p17_penny_stocks.config import P17FilterConfig
from src.model.schemas import Fundamentals

TICKERS = [f"T{i:03d}" for i in range(120)]


class Yahoo:
    """Answers a number of requests, then refuses until the caller has paused often enough."""

    def __init__(self, answers: float, pauses_needed: float = 1) -> None:
        self.answers = answers
        self.pauses_needed = pauses_needed
        self.left = answers
        self.pauses = 0
        self.refused = 0
        self.now = 0.0
        self._lock = threading.Lock()

    def get_fundamentals(self, symbol: str) -> Fundamentals:
        with self._lock:
            if self.left <= 0:
                self.refused += 1
                raise YFRateLimitError()
            self.left -= 1
        if symbol == "T007":
            raise ValueError("no such ticker")
        return Fundamentals(ticker=symbol, company_name=symbol, current_price=2.0, market_cap=1e8, quote_type="EQUITY", exchange="NCM")

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.pauses += 1
        if self.pauses % self.pauses_needed == 0:
            self.left = self.answers

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    def build(yahoo: Yahoo) -> UniverseAgent:
        monkeypatch.setattr(universe_agent, "time", yahoo)
        agent = UniverseAgent.__new__(UniverseAgent)
        agent.config = P17FilterConfig()
        agent.results_dir = tmp_path
        agent._downloader = yahoo  # type: ignore[assignment]
        agent._fundamentals_cache = MagicMock()
        agent._fundamentals_cache.find_latest_json.return_value = None
        return agent

    return build


def fetch(agent: UniverseAgent) -> set[str]:
    rows = agent._fetch_with_checkpoint(TICKERS, agent.results_dir / "checkpoint.csv", False)
    names = [r["ticker"] for r in rows]
    assert len(names) == len(set(names))
    return set(names)


def test_refused_tickers_are_asked_again_until_answered(make):
    yahoo = Yahoo(answers=40, pauses_needed=2)
    agent = make(yahoo)
    assert fetch(agent) == set(TICKERS) - {"T007"}
    assert yahoo.pauses >= 4
    # The first refusal stops the chunk: only the 5 workers can be refused at the same time.
    assert yahoo.refused <= 5 * yahoo.pauses
    assert len(pd.read_csv(agent.results_dir / "checkpoint.csv")) == len(TICKERS) - 1


def test_no_pause_without_refusals(make):
    yahoo = Yahoo(answers=float("inf"))
    assert len(fetch(make(yahoo))) == len(TICKERS) - 1
    assert yahoo.pauses == 0


def test_stops_at_the_time_limit_and_reports_what_is_missing(make, monkeypatch):
    yahoo = Yahoo(answers=40, pauses_needed=float("inf"))
    agent = make(yahoo)
    log = MagicMock()
    monkeypatch.setattr(universe_agent, "_logger", log)
    assert len(fetch(agent)) == 39
    assert yahoo.now == agent.config.universe_time_limit_s
    assert log.warning.call_args.args[1:3] == (80, 120)


def test_cached_tickers_need_no_request(make):
    yahoo = Yahoo(answers=0, pauses_needed=float("inf"))
    agent = make(yahoo)
    agent._fundamentals_cache.find_latest_json.return_value = MagicMock()
    agent._fundamentals_cache.read_json.return_value = {"quote_type": "EQUITY", "current_price": 2.0}
    assert fetch(agent) == set(TICKERS)
    assert yahoo.refused == yahoo.pauses == 0
