"""Tests for the P20 Kestrel 8-K classifier's handling of filings it can't download."""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import requests

from src.ml.pipeline.p20_kestrel.jobs import run_llm_classify_filings
from src.ml.pipeline.p20_kestrel.llm import classifier_8k

_FILINGS: list[dict[str, Any]] = [
    {"ticker": "ACN", "cik": "1467373", "accession_number": "0001467373-26-000051", "filed_date": "2026-12-07", "primary_document": "acn.htm"},
    {"ticker": "ON", "cik": "1097864", "accession_number": "0001140361-26-047209", "filed_date": "2026-12-07", "primary_document": "on.htm"},
]


def _response(status: int) -> requests.Response:
    """Build a real response with the given HTTP status."""
    response = requests.Response()
    response.status_code = status
    response._content = b"<html>8-K</html>"
    return response


@pytest.fixture
def finish(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Isolate the classifier from the DB, the filing cache and Claude; return the finish_job_run mock."""
    finish_mock = MagicMock()
    llm = MagicMock()
    llm.call.return_value = {"thesis_impact": "neutral", "materiality": "low"}
    monkeypatch.setattr(classifier_8k, "start_job_run", MagicMock())
    monkeypatch.setattr(classifier_8k, "finish_job_run", finish_mock)
    monkeypatch.setattr(classifier_8k, "log_alert", MagicMock())
    monkeypatch.setattr(classifier_8k, "DATA_CACHE_PATH", tmp_path)
    monkeypatch.setattr(classifier_8k, "KestrelLLMClient", lambda: llm)
    monkeypatch.setattr(classifier_8k, "_read_queue", lambda: _FILINGS)
    return finish_mock


@pytest.mark.parametrize("get", [MagicMock(side_effect=requests.Timeout("slow")), MagicMock(return_value=_response(403))])
def test_job_fails_when_no_filing_can_be_downloaded(monkeypatch: pytest.MonkeyPatch, finish: MagicMock, get: MagicMock) -> None:
    """On 2026-12-08 all 16 downloads failed and the job still reported success with 0 errors."""
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(run_llm_classify_filings, "setup_run_logging", MagicMock())

    with pytest.raises(SystemExit) as info:
        run_llm_classify_filings.main()

    assert info.value.code == 1
    assert finish.call_args.kwargs["status"] == "failed"


def test_run_counts_one_failed_download_and_stays_ok(monkeypatch: pytest.MonkeyPatch, finish: MagicMock) -> None:
    monkeypatch.setattr(requests, "get", MagicMock(side_effect=[requests.Timeout("slow"), _response(200)]))

    result = classifier_8k.run()

    assert result == {"queue_size": 2, "classified": 1, "invalidations": 0, "errors": 1}
    assert finish.call_args.kwargs["status"] == "ok"


@pytest.mark.usefixtures("finish")
def test_run_counts_filing_without_primary_document_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    get = MagicMock()
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(classifier_8k, "_read_queue", lambda: [{**_FILINGS[0], "primary_document": ""}])

    assert classifier_8k.run()["errors"] == 1
    get.assert_not_called()
