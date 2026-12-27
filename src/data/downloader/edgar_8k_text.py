"""
EDGAR 8-K text downloader.

Fetches the plain text of every 8-K listed in the daily 8-K index cache
(``DATA_CACHE_DIR/edgar/8k/index/{date}.csv.gz``, written by
``EdgarDownloader.download_8k_filings``) and caches it per filing day as
``DATA_CACHE_DIR/edgar/8k/text/{date}.jsonl.gz`` — one JSON record per filing.

Each filing is fetched as its complete submission file
(``/Archives/edgar/data/{cik}/{accession}/{accession-with-dashes}.txt``): one
request returns every document of the filing, which costs a third of the
requests of listing the folder and fetching the main document and each exhibit
separately. Only the 8-K document itself and its EX-99 exhibits (press releases)
are kept, as plain text.

Re-running a day only fetches filings that are missing from the day file or
whose last fetch failed, so a daily job can re-scan a whole window cheaply.
"""

import gzip
import html
import json
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Union

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests

from src.config.http_contact import contact_user_agent
from src.data.utils.atomic_write import atomic_write_bytes
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

try:
    from config.donotshare.donotshare import DATA_CACHE_DIR
except ImportError:
    DATA_CACHE_DIR = "c:/data-cache"

_EDGAR_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"
#: Same pace as EdgarDownloader (2 req/s): SEC allows 10 req/s, but faster runs drew 503s in past backfills.
DEFAULT_MIN_INTERVAL = 0.5
#: Submissions larger than this are skipped (status "too_large"); typical 8-K submissions are 0.1–1 MB.
MAX_SUBMISSION_BYTES = 25 * 1024 * 1024
#: Per-document cap on stored plain text (press releases with long financial tables get truncated).
MAX_DOC_CHARS = 60_000

STATUS_OK = "ok"
STATUS_MISSING = "missing"  # 404: no submission file at that address
STATUS_TOO_LARGE = "too_large"
STATUS_ERROR = "error"  # network / 5xx after retries: retried on the next run
_FINAL_STATUSES = frozenset({STATUS_OK, STATUS_MISSING, STATUS_TOO_LARGE})

_DOCUMENT_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.DOTALL | re.IGNORECASE)
_TAG_LINE_RE = {
    "type": re.compile(r"<TYPE>([^\n<]*)", re.IGNORECASE),
    "filename": re.compile(r"<FILENAME>([^\n<]*)", re.IGNORECASE),
}
_TEXT_RE = re.compile(r"<TEXT>(.*?)(?:</TEXT>|\Z)", re.DOTALL | re.IGNORECASE)


def html_to_text(document: str) -> str:
    """
    Convert an HTML (or plain-text) filing document to plain text.

    Args:
        document: Raw document markup.

    Returns:
        Text with scripts, styles and tags removed, entities decoded and whitespace collapsed.
    """
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", document)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text).replace("\xa0", " ")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip()


def is_kept_document(doc_type: str) -> bool:
    """
    Return True for the documents worth keeping: the 8-K itself and EX-99 exhibits.

    Args:
        doc_type: The ``<TYPE>`` value of a submission document, e.g. ``"8-K"`` or ``"EX-99.1"``.
    """
    t = doc_type.strip().upper()
    return t in ("8-K", "8-K/A") or t.startswith("EX-99")


def split_submission(raw: str) -> List[Dict[str, str]]:
    """
    Split a complete EDGAR submission file into its kept documents.

    Args:
        raw: Content of ``{accession-with-dashes}.txt``.

    Returns:
        ``[{"type", "filename", "text"}]`` for the 8-K document and EX-99 exhibits, in filing order,
        each text converted to plain text and capped at ``MAX_DOC_CHARS``.
    """
    docs: List[Dict[str, str]] = []
    for block in _DOCUMENT_RE.findall(raw):
        type_match = _TAG_LINE_RE["type"].search(block)
        doc_type = type_match.group(1).strip() if type_match else ""
        if not is_kept_document(doc_type):
            continue
        name_match = _TAG_LINE_RE["filename"].search(block)
        text_match = _TEXT_RE.search(block)
        body = text_match.group(1) if text_match else block
        docs.append(
            {
                "type": doc_type.upper(),
                "filename": name_match.group(1).strip() if name_match else "",
                "text": html_to_text(body)[:MAX_DOC_CHARS],
            }
        )
    return docs


def _dashed_accession(accession: str) -> str:
    """``000123456726000058`` or ``0001234567-26-000058`` → ``0001234567-26-000058``."""
    digits = accession.replace("-", "")
    if len(digits) != 18:
        return accession
    return f"{digits[:10]}-{digits[10:12]}-{digits[12:]}"


class Edgar8kTextDownloader:
    """
    Download and cache the plain text of the 8-Ks listed in the daily 8-K index.

    The day files are the public interface: ``load_day`` returns them keyed by
    accession number for consumers such as the P17 CatalystAgent.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path, None] = None,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        session: requests.Session | None = None,
    ) -> None:
        """
        Initialise the downloader.

        Args:
            cache_dir: Root data cache. Defaults to DATA_CACHE_DIR; files live under ``<cache_dir>/edgar/8k/``.
            min_interval: Minimum seconds between requests (SEC Fair Access limit is 10 req/s).
            session: Optional pre-built HTTP session (tests); defaults to one with the SEC contact User-Agent.
        """
        root = Path(cache_dir) if cache_dir else Path(DATA_CACHE_DIR)
        self.index_dir = root / "edgar" / "8k" / "index"
        self.text_dir = root / "edgar" / "8k" / "text"
        self.min_interval = min_interval
        if session is None:
            session = requests.Session()
            session.headers.update({"User-Agent": contact_user_agent(), "Accept-Encoding": "gzip, deflate"})
        self._session = session
        self._last_request_time = 0.0

    # ── Public API ─────────────────────────────────────────────────────────

    def day_path(self, day: date) -> Path:
        """Return the text cache file for one filing day."""
        return self.text_dir / f"{day.isoformat()}.jsonl.gz"

    def load_day(self, day: date) -> Dict[str, Dict[str, Any]]:
        """
        Load one day's cached 8-K texts.

        Args:
            day: Filing date.

        Returns:
            Records keyed by dashed accession number; empty if the day is not cached or unreadable.
        """
        path = self.day_path(day)
        if not path.exists():
            return {}
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                records = [json.loads(line) for line in fh if line.strip()]
        except (OSError, ValueError):
            _logger.warning("Could not read 8-K text cache %s", path)
            return {}
        return {str(r.get("accession_number", "")): r for r in records}

    def download_day(self, day: date, force: bool = False, deadline: float | None = None) -> Dict[str, Any]:
        """
        Fetch the text of every 8-K in one day's index that is not cached yet.

        Args:
            day: Filing date; its index file must already exist.
            force: Re-fetch every filing, even those already cached.
            deadline: Optional ``time.monotonic()`` value after which no new fetch starts; what was
                fetched is still written, and the rest is picked up by the next call.

        Returns:
            Summary dict: filings (in the index), fetched, cached (skipped), failed, pending (left for
            the next call because the deadline passed), index_missing.
        """
        index_path = self.index_dir / f"{day.isoformat()}.csv.gz"
        if not index_path.exists():
            return {"filings": 0, "fetched": 0, "cached": 0, "failed": 0, "pending": 0, "index_missing": True}

        index_df = pd.read_csv(index_path, compression="gzip", dtype=str).fillna("")
        existing = {} if force else self.load_day(day)
        records: List[Dict[str, Any]] = []
        fetched = cached = failed = pending = 0

        for row in index_df.to_dict("records"):
            accession = _dashed_accession(str(row.get("accession_number", "")))
            if not accession:
                continue
            previous = existing.get(accession)
            if previous is not None and previous.get("status") in _FINAL_STATUSES:
                records.append(previous)
                cached += 1
                continue
            if deadline is not None and time.monotonic() >= deadline:
                pending += 1
                if previous is not None:
                    records.append(previous)  # keep the failed record so it is retried next time
                continue
            record = self._fetch_record(row, accession)
            records.append(record)
            fetched += 1
            if record["status"] == STATUS_ERROR:
                failed += 1

        if fetched:
            self._write_day(day, records)
        if fetched or pending:
            _logger.info(
                "8-K text %s: %d in index, %d fetched, %d cached, %d failed, %d pending",
                day,
                len(index_df),
                fetched,
                cached,
                failed,
                pending,
            )
        return {
            "filings": len(index_df),
            "fetched": fetched,
            "cached": cached,
            "failed": failed,
            "pending": pending,
            "index_missing": False,
        }

    # ── Internals ──────────────────────────────────────────────────────────

    def _fetch_record(self, row: Mapping[Any, Any], accession: str) -> Dict[str, Any]:
        """Fetch and split one filing's submission file into a cache record."""
        record: Dict[str, Any] = {
            "accession_number": accession,
            "cik": str(row.get("cik", "")),
            "items": str(row.get("items", "")),
            "filed_date": str(row.get("filed_date", "")),
            "primary_document": str(row.get("primary_document", "")),
            "status": STATUS_ERROR,
            "documents": [],
        }
        try:
            cik_int = int(str(row.get("cik", "")).strip())
        except ValueError:
            record["status"] = STATUS_MISSING
            return record

        url = f"{_EDGAR_ARCHIVES_BASE}/{cik_int}/{accession.replace('-', '')}/{accession}.txt"
        status, raw = self._get_text(url)
        record["status"] = status
        if status == STATUS_OK and raw is not None:
            record["documents"] = split_submission(raw)
        return record

    def _get_text(self, url: str) -> tuple[str, str | None]:
        """GET a submission file with throttling, retries on 429/5xx/network errors and a size cap."""
        for attempt in range(3):
            self._throttle()
            try:
                with self._session.get(url, timeout=60, stream=True) as resp:
                    self._last_request_time = time.monotonic()
                    if resp.status_code == 404:
                        return STATUS_MISSING, None
                    if resp.status_code in (429, 503) or resp.status_code >= 500:
                        wait = 30 * (attempt + 1)
                        _logger.warning("EDGAR %d for %s, sleeping %ds (attempt %d/3)", resp.status_code, url, wait, attempt + 1)
                        time.sleep(wait)
                        continue
                    if resp.status_code != 200:
                        _logger.warning("Unexpected status %d for %s", resp.status_code, url)
                        return STATUS_ERROR, None
                    body = bytearray()
                    for chunk in resp.iter_content(chunk_size=256 * 1024):
                        body.extend(chunk)
                        if len(body) > MAX_SUBMISSION_BYTES:
                            _logger.info("Skipping oversized 8-K submission %s (> %d bytes)", url, MAX_SUBMISSION_BYTES)
                            return STATUS_TOO_LARGE, None
                    # Submission files are served as text/plain without a charset (requests would guess
                    # ISO-8859-1 and garble UTF-8 punctuation); modern filings are UTF-8 or ASCII.
                    return STATUS_OK, bytes(body).decode("utf-8", errors="replace")
            except requests.RequestException as exc:
                wait = 15 * (attempt + 1)
                _logger.warning("Network error fetching %s (attempt %d/3), sleeping %ds: %s", url, attempt + 1, wait, exc)
                time.sleep(wait)
        return STATUS_ERROR, None

    def _throttle(self) -> None:
        """Keep requests at least ``min_interval`` seconds apart."""
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    def _write_day(self, day: date, records: List[Dict[str, Any]]) -> None:
        """Write one day's records atomically as gzipped JSON lines."""
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
        atomic_write_bytes(gzip.compress(payload), self.day_path(day))
