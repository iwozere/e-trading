"""Tests for Edgar8kTextDownloader (8-K text cache built from the daily 8-K index)."""

import sys
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.downloader.edgar_8k_text import (
    STATUS_ERROR,
    STATUS_MISSING,
    STATUS_OK,
    STATUS_TOO_LARGE,
    Edgar8kTextDownloader,
    html_to_text,
    split_submission,
)

DAY = date(2026, 12, 3)

_SUBMISSION = """<SEC-DOCUMENT>0001234567-26-000058.txt
<DOCUMENT>
<TYPE>8-K
<SEQUENCE>1
<FILENAME>acme-20261203.htm
<TEXT>
<html><body><p>FORM 8-K</p><p>Item 8.01&nbsp;Other Events.</p><script>var x=1;</script></body></html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-99.1
<SEQUENCE>2
<FILENAME>ex99-1.htm
<TEXT>
<html><body><b>Acme Receives FDA Approval</b> &#8220;Big day&#8221;</body></html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>GRAPHIC
<SEQUENCE>3
<FILENAME>logo.jpg
<TEXT>
begin 644 logo.jpg
M_]C_X``02D9)1@`!
end
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-101.SCH
<SEQUENCE>4
<FILENAME>acme.xsd
<TEXT>
<xsd/>
</TEXT>
</DOCUMENT>
</SEC-DOCUMENT>
"""


class _Resp:
    """Minimal streaming response stand-in."""

    def __init__(self, status: int, body: bytes = b"") -> None:
        self.status_code = status
        self._body = body

    def iter_content(self, chunk_size: int = 1):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *exc) -> None:
        return None


class _Session:
    """Returns canned responses per URL suffix (the dashed accession .txt) and records calls."""

    def __init__(self, responses: Dict[str, List[_Resp]]) -> None:
        self.responses = responses
        self.calls: List[str] = []

    def get(self, url: str, timeout: int = 0, stream: bool = False) -> _Resp:
        self.calls.append(url)
        key = url.rsplit("/", 1)[-1]
        queue = self.responses.get(key)
        return queue.pop(0) if queue else _Resp(404)


def _downloader(tmp_path: Path, responses: Dict[str, List[_Resp]]) -> Edgar8kTextDownloader:
    return Edgar8kTextDownloader(cache_dir=tmp_path, min_interval=0.0, session=_Session(responses))  # type: ignore[arg-type]


def _write_index(tmp_path: Path, accessions: List[str], day: date = DAY) -> None:
    index_dir = tmp_path / "edgar" / "8k" / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"cik": "1234567", "company": "Acme", "accession_number": a, "items": "8.01,9.01", "description": "8-K", "filed_date": str(day), "primary_document": "a.htm"}
        for a in accessions
    ]
    pd.DataFrame(rows).to_csv(index_dir / f"{day}.csv.gz", index=False, compression="gzip")


def _ok(body: Optional[str] = None) -> _Resp:
    return _Resp(200, (body or _SUBMISSION).encode("utf-8"))


# ── Pure helpers ────────────────────────────────────────────────────────────


def test_html_to_text_strips_tags_scripts_and_entities():
    assert html_to_text("<p>A&nbsp;&amp;&#8220;B&#8221;</p><script>x()</script><style>p{}</style> C") == 'A &"B" C'


def test_split_submission_keeps_8k_and_ex99_only():
    docs = split_submission(_SUBMISSION)
    assert [d["type"] for d in docs] == ["8-K", "EX-99.1"]
    assert docs[0]["filename"] == "acme-20261203.htm"
    assert docs[0]["text"] == "FORM 8-K Item 8.01 Other Events."
    assert docs[1]["text"] == 'Acme Receives FDA Approval "Big day"'


# ── download_day ────────────────────────────────────────────────────────────


def test_download_day_fetches_and_caches(tmp_path):
    _write_index(tmp_path, ["0001234567-26-000058"])
    dl = _downloader(tmp_path, {"0001234567-26-000058.txt": [_ok()]})
    summary = dl.download_day(DAY)
    assert summary == {"filings": 1, "fetched": 1, "cached": 0, "failed": 0, "pending": 0, "index_missing": False}
    record = dl.load_day(DAY)["0001234567-26-000058"]
    assert record["status"] == STATUS_OK
    assert record["items"] == "8.01,9.01"
    assert [d["type"] for d in record["documents"]] == ["8-K", "EX-99.1"]
    session = dl._session
    assert session.calls == ["https://www.sec.gov/Archives/edgar/data/1234567/000123456726000058/0001234567-26-000058.txt"]  # type: ignore[attr-defined]


def test_rerun_skips_cached_and_retries_errors(tmp_path):
    _write_index(tmp_path, ["0001234567-26-000001", "0001234567-26-000002"])
    responses = {"0001234567-26-000001.txt": [_ok()], "0001234567-26-000002.txt": [_Resp(403)]}
    dl = _downloader(tmp_path, responses)
    first = dl.download_day(DAY)
    assert first["failed"] == 1
    assert dl.load_day(DAY)["0001234567-26-000002"]["status"] == STATUS_ERROR

    responses["0001234567-26-000002.txt"] = [_ok()]
    second = dl.download_day(DAY)
    assert second["fetched"] == 1 and second["cached"] == 1 and second["failed"] == 0
    assert dl.load_day(DAY)["0001234567-26-000002"]["status"] == STATUS_OK


def test_404_is_final_missing(tmp_path):
    _write_index(tmp_path, ["0001234567-26-000003"])
    dl = _downloader(tmp_path, {})
    dl.download_day(DAY)
    assert dl.load_day(DAY)["0001234567-26-000003"]["status"] == STATUS_MISSING
    assert dl.download_day(DAY)["fetched"] == 0  # not retried


def test_oversized_submission_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.downloader.edgar_8k_text.MAX_SUBMISSION_BYTES", 100)
    _write_index(tmp_path, ["0001234567-26-000004"])
    dl = _downloader(tmp_path, {"0001234567-26-000004.txt": [_ok()]})
    dl.download_day(DAY)
    assert dl.load_day(DAY)["0001234567-26-000004"]["status"] == STATUS_TOO_LARGE


def test_503_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.downloader.edgar_8k_text.time.sleep", lambda _s: None)
    _write_index(tmp_path, ["0001234567-26-000005"])
    dl = _downloader(tmp_path, {"0001234567-26-000005.txt": [_Resp(503), _ok()]})
    assert dl.download_day(DAY)["failed"] == 0
    assert dl.load_day(DAY)["0001234567-26-000005"]["status"] == STATUS_OK


def test_deadline_leaves_rest_pending(tmp_path):
    _write_index(tmp_path, ["0001234567-26-000006", "0001234567-26-000007"])
    dl = _downloader(tmp_path, {"0001234567-26-000006.txt": [_ok()], "0001234567-26-000007.txt": [_ok()]})
    summary = dl.download_day(DAY, deadline=time.monotonic() - 1)
    assert summary["fetched"] == 0 and summary["pending"] == 2
    assert dl.load_day(DAY) == {}
    assert dl.download_day(DAY)["fetched"] == 2  # picked up by the next call


def test_missing_index_day(tmp_path):
    dl = _downloader(tmp_path, {})
    assert dl.download_day(DAY)["index_missing"] is True
