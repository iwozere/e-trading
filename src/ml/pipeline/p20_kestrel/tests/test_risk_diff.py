"""Tests for the P20 Kestrel risk-factor diff's handling of filings it can't download."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import requests

from src.ml.pipeline.p20_kestrel.jobs import run_llm_risk_diff
from src.ml.pipeline.p20_kestrel.llm import risk_diff


def _response(status: int) -> requests.Response:
    """Build a real response with the given HTTP status."""
    response = requests.Response()
    response.status_code = status
    response._content = b"Item 1A. Risk Factors We may lose money."
    return response


@pytest.fixture
def edgar(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Isolate the job from EDGAR, the DB and Claude; AAA and BBB each have two 10-Qs. Return the EDGAR mock."""
    subs = tmp_path / "subs.json"
    recent = {
        "form": ["8-K", "10-Q", "10-Q"],
        "filingDate": ["2026-11-20", "2026-11-01", "2026-08-01"],
        "accessionNumber": ["0-26-3", "0-26-2", "0-26-1"],
        "primaryDocument": ["c.htm", "b.htm", "a.htm"],
    }
    subs.write_text(json.dumps({"filings": {"recent": recent}}), encoding="utf-8")
    downloader = MagicMock()
    downloader.load_company_tickers.return_value = {"0": {"ticker": "AAA", "cik_str": 1}, "1": {"ticker": "BBB", "cik_str": 2}}
    downloader.download_submissions.return_value = subs
    llm = MagicMock()
    llm.call.return_value = {"red_flags": []}
    monkeypatch.setattr(risk_diff, "EdgarDownloader", lambda: downloader)
    monkeypatch.setattr(risk_diff, "KestrelLLMClient", lambda: llm)
    monkeypatch.setattr(risk_diff, "start_job_run", MagicMock())
    monkeypatch.setattr(risk_diff, "finish_job_run", MagicMock())
    monkeypatch.setattr(risk_diff, "get_watchlist_tickers", lambda: ["AAA", "BBB"])
    monkeypatch.setattr(requests, "get", MagicMock(return_value=_response(200)))
    return downloader


@pytest.mark.usefixtures("edgar")
@pytest.mark.parametrize("get", [MagicMock(side_effect=requests.Timeout("slow")), MagicMock(return_value=_response(403))])
def test_job_fails_when_no_filing_can_be_downloaded(monkeypatch: pytest.MonkeyPatch, get: MagicMock) -> None:
    finish = MagicMock()
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(risk_diff, "finish_job_run", finish)
    monkeypatch.setattr(run_llm_risk_diff, "setup_run_logging", MagicMock())

    with pytest.raises(SystemExit) as info:
        run_llm_risk_diff.main()

    assert info.value.code == 1
    assert finish.call_args.kwargs["status"] == "failed"


def test_run_counts_failed_submissions_download(edgar: MagicMock) -> None:
    edgar.download_submissions.side_effect = [None, edgar.download_submissions.return_value]

    result = risk_diff.run()

    assert (result["diffs_ok"], result["errors"]) == (1, 1)


def test_run_skips_unknown_ticker_without_error(monkeypatch: pytest.MonkeyPatch, edgar: MagicMock) -> None:
    """A ticker that doesn't file with the SEC is no failure."""
    monkeypatch.setattr(risk_diff, "get_watchlist_tickers", lambda: ["ZZZ"])

    assert risk_diff.run()["errors"] == 0
    edgar.download_submissions.assert_not_called()
