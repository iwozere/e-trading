"""Tests for P17 CatalystAgent (daily 8-K index + 8-K text caches, legacy EDGAR fallback)."""

import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, cast
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.downloader.edgar_8k_text import Edgar8kTextDownloader
from src.ml.pipeline.p17_penny_stocks.agents.catalyst_agent import CatalystAgent
from src.ml.pipeline.p17_penny_stocks.config import P17CatalystConfig
from src.ml.pipeline.p17_penny_stocks.models.candidate import Candidate

TARGET_DATE = "2026-06-25"
_INDEX_COLS = ["cik", "company", "accession_number", "items", "description", "filed_date", "primary_document"]
_COVER = "UNITED STATES SECURITIES AND EXCHANGE COMMISSION FORM 8-K Emerging growth company ☐ "
_CFG = P17CatalystConfig()


def _text_downloader(tmp_path: Path) -> Edgar8kTextDownloader:
    return Edgar8kTextDownloader(cache_dir=tmp_path / "cache", session=MagicMock())


def _bare_agent(tmp_path: Path) -> CatalystAgent:
    """Agent with a real (empty) EdgarDownloader — for _classify/_recency unit tests."""
    return CatalystAgent(_CFG, tmp_path, TARGET_DATE, text_downloader=_text_downloader(tmp_path))


def _cache_agent(tmp_path: Path):
    """Agent whose 8-K index dir is a real tmp dir; TEST resolves to CIK 111."""
    text = _text_downloader(tmp_path)
    agent = CatalystAgent(_CFG, tmp_path, TARGET_DATE, text_downloader=text)
    agent._edgar = MagicMock()
    index_dir = tmp_path / "8k_index"
    index_dir.mkdir()
    agent._edgar.eight_k_index_dir = index_dir
    agent._edgar.load_company_tickers.return_value = {"0": {"ticker": "TEST", "cik_str": 111}}
    return agent, index_dir, text


def _legacy_agent(tmp_path: Path):
    """Agent whose index dir does NOT exist → falls back to per-CIK EDGAR."""
    text = _text_downloader(tmp_path)
    agent = CatalystAgent(_CFG, tmp_path, TARGET_DATE, text_downloader=text)
    agent._edgar = MagicMock()
    agent._edgar.eight_k_index_dir = tmp_path / "missing_8k_index"  # never created
    agent._edgar.load_company_tickers.return_value = {"0": {"ticker": "TEST", "cik_str": 111}}
    return agent, text


def _candidate() -> Candidate:
    return Candidate(ticker="TEST", price=5.0)


def _write_index(index_dir: Path, date_str: str, rows: List[Dict[str, str]]) -> None:
    full = [{**{c: "" for c in _INDEX_COLS}, "filed_date": date_str, **r} for r in rows]
    pd.DataFrame(full, columns=_INDEX_COLS).to_csv(index_dir / f"{date_str}.csv.gz", index=False, compression="gzip")


def _write_text(text: Edgar8kTextDownloader, date_str: str, press_releases: Dict[str, str]) -> None:
    """Write a text-cache day: {accession: EX-99.1 press-release text}."""
    records = [
        {
            "accession_number": acc,
            "status": "ok",
            "documents": [
                {"type": "8-K", "filename": "x.htm", "text": _COVER + "Item 8.01 Other Events. See the press release."},
                {"type": "EX-99.1", "filename": "ex99.htm", "text": f"Exhibit 99.1 {body}"},
            ],
        }
        for acc, body in press_releases.items()
    ]
    text._write_day(date.fromisoformat(date_str), records)


# ── Classification (no EDGAR) ───────────────────────────────────────────────


def test_fda_phrase_is_tier1(tmp_path):
    cat, pts = _bare_agent(tmp_path)._classify("8.01", "Acme Bio announced the FDA has approved Zentra tablets")
    assert cat == "fda_approval"
    assert pts == _CFG.points_tier1


def test_material_agreement_item_is_tier1(tmp_path):
    cat, pts = _bare_agent(tmp_path)._classify("1.01", "")
    assert cat == "material_agreement"
    assert pts == _CFG.points_tier1


def test_press_release_item_is_tier2(tmp_path):
    cat, pts = _bare_agent(tmp_path)._classify("7.01", "")
    assert cat == "press_release"
    assert pts == _CFG.points_tier2


def test_tier2_phrase_names_the_kind(tmp_path):
    cat, pts = _bare_agent(tmp_path)._classify("8.01", "The USPTO has awarded a new patent to the Company")
    assert cat == "patent"
    assert pts == _CFG.points_tier2


def test_purely_bearish_items_not_catalyst(tmp_path):
    cat, pts = _bare_agent(tmp_path)._classify("1.03", "")
    assert cat is None
    assert pts == 0.0


def test_neutral_officer_change_not_catalyst(tmp_path):
    cat, _ = _bare_agent(tmp_path)._classify("5.02", "")
    assert cat is None


def test_officer_bio_phrases_ignored_without_news_item(tmp_path):
    """A bare 5.02 filing's bio ("announced record quarterly revenue") must not score."""
    cat, _ = _bare_agent(tmp_path)._classify("5.02,9.01", "Ms. Doe previously announced record quarterly revenue at Foo")
    assert cat is None


def test_financing_text_overrides_material_agreement(tmp_path):
    """A 1.01 that is really a registered direct offering is no catalyst."""
    cat, pts = _bare_agent(tmp_path)._classify("1.01,9.01", "Item 1.01 Registered Direct Offering. On June 1 the Company sold shares")
    assert cat is None
    assert pts == 0.0


def test_company_name_alone_is_not_a_catalyst(tmp_path):
    """The old description keywords fired on names like 'NAPC Defense'; text phrases need an event."""
    cat, _ = _bare_agent(tmp_path)._classify("5.07", "NAPC Defense, Inc. held its annual meeting of stockholders")
    assert cat is None


# ── Recency ─────────────────────────────────────────────────────────────────


def test_recency_decays_with_age(tmp_path):
    agent = _bare_agent(tmp_path)
    assert agent._recency_multiplier(1) == 1.0
    assert agent._recency_multiplier(5) == 0.85
    assert agent._recency_multiplier(10) == 0.6
    assert agent._recency_multiplier(25) == 0.35
    assert agent._recency_multiplier(40) == 0.0


# ── Cache path (primary) ────────────────────────────────────────────────────


def test_cache_recent_fda_sets_high_score(tmp_path):
    agent, index_dir, text = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "111", "items": "8.01,9.01", "accession_number": "0000000111-26-000001"}])
    _write_text(text, "2026-06-24", {"0000000111-26-000001": "Acme Receives FDA Approval for Zentra"})
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == _CFG.points_tier1  # 90 * 1.0
    assert c.catalyst_signals == ["catalyst_fda_approval_2026-06-24"]
    cast(Any, agent._edgar).get_recent_filings.assert_not_called()  # cache path, no network


def test_cache_without_text_falls_back_to_item_codes(tmp_path):
    agent, index_dir, _ = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "111", "items": "8.01", "accession_number": "0000000111-26-000001"}])
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == _CFG.points_tier2
    assert c.catalyst_signals == ["catalyst_press_release_2026-06-24"]


def test_description_field_is_ignored(tmp_path):
    """The index description is boilerplate or a company name: it must not create a catalyst."""
    agent, index_dir, _ = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "111", "items": "5.07", "description": "FDA approval merger defense"}])
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == 0.0


def test_cache_old_filing_is_decayed(tmp_path):
    agent, index_dir, text = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-05", [{"cik": "111", "items": "8.01", "accession_number": "0000000111-26-000002"}])
    _write_text(text, "2026-06-05", {"0000000111-26-000002": "Acme Receives FDA Approval for Zentra"})
    c = _candidate()
    agent.run([c])
    assert abs(c.catalyst_score - 90.0 * 0.35) < 1e-6  # 20 days old


def test_cache_multi_catalyst_bonus(tmp_path):
    agent, index_dir, text = _cache_agent(tmp_path)
    _write_index(
        index_dir,
        "2026-06-24",
        [
            {"cik": "111", "items": "1.01,8.01", "accession_number": "0000000111-26-000003"},
            {"cik": "111", "items": "2.02", "accession_number": "0000000111-26-000004"},
        ],
    )
    _write_text(text, "2026-06-24", {"0000000111-26-000003": "Acme Enters into Definitive Merger Agreement with Foo"})
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == min(100.0, _CFG.points_tier1 + _CFG.multi_catalyst_bonus)
    assert set(c.catalyst_signals) == {"catalyst_merger_agreement_2026-06-24", "catalyst_earnings_2026-06-24"}


def test_cache_offering_press_release_is_not_catalyst(tmp_path):
    agent, index_dir, text = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "111", "items": "8.01", "accession_number": "0000000111-26-000005"}])
    _write_text(text, "2026-06-24", {"0000000111-26-000005": "Acme Announces Pricing of $5 Million Registered Direct Offering"})
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == 0.0
    assert c.catalyst_signals == []


def test_cache_leading_zero_cik_matches(tmp_path):
    """Index CIK stored without leading zeros still matches a resolved int CIK."""
    agent, index_dir, _ = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "0000111", "items": "1.01"}])
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == _CFG.points_tier1


def test_cache_no_catalyst_leaves_zero(tmp_path):
    agent, index_dir, _ = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "111", "items": "5.02"}])
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == 0.0
    assert c.catalyst_signals == []


def test_cache_filing_outside_lookback_ignored(tmp_path):
    agent, index_dir, _ = _cache_agent(tmp_path)
    # Written inside the scanned window but dated outside the lookback: the age filter applies.
    _write_index(index_dir, "2026-06-24", [{"cik": "111", "items": "1.01", "filed_date": "2026-04-01"}])
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == 0.0


def test_cache_unrelated_cik_not_scored(tmp_path):
    agent, index_dir, _ = _cache_agent(tmp_path)
    _write_index(index_dir, "2026-06-24", [{"cik": "999", "items": "1.01"}])
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == 0.0


# ── Legacy fallback (no index dir) ──────────────────────────────────────────


def test_legacy_fallback_reads_text_by_accession(tmp_path):
    agent, text = _legacy_agent(tmp_path)
    cast(Any, agent._edgar).get_recent_filings.return_value = [
        {"form": "8-K", "items": "8.01", "accessionNumber": "0000000111-26-000006", "filingDate": "2026-06-24"},
    ]
    _write_text(text, "2026-06-24", {"0000000111-26-000006": "Acme Awarded $12 Million U.S. Army Contract"})
    c = _candidate()
    agent.run([c])
    cast(Any, agent._edgar).get_recent_filings.assert_called()  # fallback path exercised
    assert c.catalyst_signals == ["catalyst_government_order_2026-06-24"]


def test_unresolved_cik_skipped(tmp_path):
    agent, _, _ = _cache_agent(tmp_path)
    cast(Any, agent._edgar).load_company_tickers.return_value = {}  # no CIK for TEST
    c = _candidate()
    agent.run([c])
    assert c.catalyst_score == 0.0
