"""
P17 Dilution Agent

Detects dilution risk signals from SEC EDGAR filing history.

Checks (in the filing's recent submissions JSON):
  - S-3 / S-3ASR: shelf registration → penalty_shelf_offering
  - 424B*: prospectus supplement (ATM offering) → penalty_atm_offering
  - 8-K item codes (the submissions JSON ``items`` field, e.g. "3.02,9.01"):
      3.03 material modification of holder rights → penalty_reverse_split
      3.02 unregistered equity + 2.03 new debt obligation → penalty_convertible_debt
      3.02 unregistered equity without 2.03 (PIPE / warrants) → penalty_warrant_issuance

The submissions JSON carries no filing text: ``primaryDocDescription`` on an 8-K is
just "8-K" / "Current Report", so keyword matching cannot work and item codes are
the only reliable signal available without downloading each filing. Item 5.03
(charter/bylaw amendment) alone is not penalised: about half of those filings are
plain bylaw changes, not reverse splits or authorised-share increases.

Total penalty is the SUM of all applicable penalties.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import FrozenSet, List, Union

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.downloader.edgar_downloader import EdgarDownloader
from src.ml.pipeline.p17_penny_stocks.config import P17ScoringConfig
from src.ml.pipeline.p17_penny_stocks.models.candidate import Candidate
from src.ml.pipeline.shared.edgar_cik import build_cik_map, parse_filing_date
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

_SHELF_FORMS = {"S-3", "S-3ASR", "S-1", "S-1/A"}
_ATM_FORMS = {"424B1", "424B2", "424B3", "424B4", "424B5", "424B8", "FWP"}
_ITEM_UNREGISTERED_EQUITY = "3.02"
_ITEM_HOLDER_RIGHTS_CHANGE = "3.03"
_ITEM_DIRECT_FINANCIAL_OBLIGATION = "2.03"


def parse_8k_items(raw: object) -> FrozenSet[str]:
    """
    Parse the comma-separated 8-K ``items`` field of the EDGAR submissions JSON.

    Args:
        raw: Field value, e.g. ``"1.01,3.02,9.01"``; None or non-strings yield an empty set.

    Returns:
        Set of item codes, e.g. ``{"1.01", "3.02", "9.01"}``.
    """
    if not isinstance(raw, str):
        return frozenset()
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def classify_8k_items(items: FrozenSet[str]) -> List[str]:
    """
    Map 8-K item codes to dilution signal kinds.

    Args:
        items: Item codes of one 8-K filing.

    Returns:
        Subset of ``["reverse_split", "convertible", "warrants"]`` in that order;
        "convertible" and "warrants" are mutually exclusive.
    """
    kinds: List[str] = []
    if _ITEM_HOLDER_RIGHTS_CHANGE in items:
        kinds.append("reverse_split")
    if _ITEM_UNREGISTERED_EQUITY in items:
        kinds.append("convertible" if _ITEM_DIRECT_FINANCIAL_OBLIGATION in items else "warrants")
    return kinds


class DilutionAgent:
    """
    Stage 5: Detect dilution risk from SEC EDGAR filings.

    Populates on each Candidate:
      - dilution_penalty (sum of applicable penalties)
      - dilution_signals (list of human-readable signal names)
    """

    def __init__(
        self,
        scoring_config: P17ScoringConfig,
        results_dir: Path,
        target_date: str,
        lookback_days_shelf: int = 365,
        lookback_days_atm: int = 180,
        lookback_days_8k: int = 90,
    ) -> None:
        self.cfg = scoring_config
        self.results_dir = results_dir
        self.target_date = target_date
        self.lookback_shelf = timedelta(days=lookback_days_shelf)
        self.lookback_atm = timedelta(days=lookback_days_atm)
        self.lookback_8k = timedelta(days=lookback_days_8k)
        self._edgar = EdgarDownloader()

    def run(
        self,
        candidates: List[Candidate],
        force_refresh: bool = False,
    ) -> List[Candidate]:
        """
        Populate dilution_penalty and dilution_signals on each candidate.

        Args:
            candidates: Candidate list to enrich.
            force_refresh: Bypass EDGAR cache.

        Returns:
            Same list with dilution fields set.
        """
        _logger.info("Dilution agent: analysing %d candidates via EDGAR", len(candidates))

        cik_map = build_cik_map(self._edgar, [c.ticker for c in candidates])
        if not cik_map:
            _logger.warning("CIK map empty — dilution detection skipped")
            return candidates

        today = datetime.strptime(self.target_date, "%Y-%m-%d")
        since_shelf = today - self.lookback_shelf

        enriched, skipped = 0, 0
        for c in candidates:
            cik = cik_map.get(c.ticker.upper())
            if cik is None:
                skipped += 1
                continue
            try:
                self._analyse_filings(c, cik, since_shelf, force_refresh)
            except Exception:
                _logger.exception("Dilution analysis failed for %s — leaving defaults", c.ticker)
                continue
            enriched += 1

        _logger.info("Dilution agent: %d analysed, %d skipped (no CIK)", enriched, skipped)
        return candidates

    # ── Filing analysis ────────────────────────────────────────────────────

    def _analyse_filings(
        self,
        c: Candidate,
        cik: Union[int, str],
        since: datetime,
        force_refresh: bool,
    ) -> None:
        try:
            filings = self._edgar.get_recent_filings(cik, since=since, force_refresh=force_refresh)
        except Exception:
            _logger.debug("Could not fetch filings for %s (CIK %s)", c.ticker, cik)
            return

        today = datetime.strptime(self.target_date, "%Y-%m-%d")
        penalty = 0.0
        signals: List[str] = []

        for filing in filings:
            form = str(filing.get("form") or "").upper().strip()
            date_str = str(filing.get("filingDate") or "")

            filing_date = parse_filing_date(date_str)
            if filing_date is None:
                continue

            age = today - filing_date

            if form in _SHELF_FORMS and age <= self.lookback_shelf:
                penalty += self.cfg.penalty_shelf_offering
                signals.append(f"shelf_{form}_{date_str[:7]}")

            elif form in _ATM_FORMS and age <= self.lookback_atm:
                penalty += self.cfg.penalty_atm_offering
                signals.append(f"atm_offering_{date_str[:7]}")

            elif form == "8-K" and age <= self.lookback_8k:
                for kind in classify_8k_items(parse_8k_items(filing.get("items"))):
                    penalty += self._8k_penalty(kind)
                    signals.append(f"{kind}_{date_str[:7]}")

        if penalty > 0:
            c.dilution_penalty = round(penalty, 1)
            c.dilution_signals = signals
            _logger.debug("%s dilution_penalty=%.0f signals=%s", c.ticker, penalty, signals)

    def _8k_penalty(self, kind: str) -> float:
        """Return the configured penalty for an 8-K signal kind from classify_8k_items."""
        if kind == "reverse_split":
            return self.cfg.penalty_reverse_split
        if kind == "convertible":
            return self.cfg.penalty_convertible_debt
        return self.cfg.penalty_warrant_issuance

