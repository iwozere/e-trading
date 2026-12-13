"""
P22 job — land ClinicalTrials.gov studies + version history for the current
universe snapshot (spec §2.2).

Queries CT.gov by company `name` from `latest_universe_rows()`, with legal-form
words stripped (`sponsor_names.ctgov_query_name` — the raw SEC name returned
nothing for 45% of targets). The hit list still includes trials where the
company is only a collaborator; `run_trial_normalization.py` decides which
trials are actually the company's (lead-sponsor match). This job only lands
raw data, it does not claim to have resolved sponsor identity.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p22_biotech_ma.ingest import raw_zone
from src.ml.pipeline.p22_biotech_ma.ingest.clinicaltrials_client import ClinicalTrialsClient
from src.ml.pipeline.p22_biotech_ma.ingest.sponsor_names import ctgov_query_name
from src.ml.pipeline.p22_biotech_ma.ingest.universe_snapshot import latest_universe_rows
from src.ml.pipeline.p22_biotech_ma.jobs.run_common import record_fetch_failures, setup_run_logging
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

# How far back to look for a study's last recorded update. One partition isn't enough: an interrupted run leaves a
# partial one, and using only that made every later run re-fetch ~10k unchanged histories and time out (2026-12-07..11).
_BASELINE_LOOKBACK_DAYS = 30


def _load_last_known_updates(before_date: date, *, root: Path | None = None) -> Dict[str, str]:
    """
    Build an `{nct_id: lastUpdatePostDate}` map from the
    `clinicaltrials_studies` partitions landed in the `_BASELINE_LOOKBACK_DAYS`
    days before `before_date` (so not today's in-progress partition). The
    newest partition holding a study wins.

    Used to skip the expensive history re-fetch (spec §2.2's rate-limited
    internal endpoint, see `clinicaltrials_client.py`) for any study whose
    `lastUpdatePostDate` hasn't moved since we last recorded its history —
    both cheaper and more correct for a daily "what changed" job. Returns an
    empty map on the very first run (no prior partitions), which is a correct
    "treat every study as new" fallback, not an error.

    Args:
        before_date: Only partitions strictly earlier than this date count.
        root: Override the raw-zone root (used by tests).
    """
    last_known: Dict[str, str] = {}
    for payload in raw_zone.iter_partitions_before(
        "clinicaltrials_studies", before_date, lookback_days=_BASELINE_LOOKBACK_DAYS, root=root
    ):
        if not isinstance(payload, list):
            continue
        for study in payload:
            nct_id = study.get("protocolSection", {}).get("identificationModule", {}).get("nctId")
            last_update = (
                study.get("protocolSection", {})
                .get("statusModule", {})
                .get("lastUpdatePostDateStruct", {})
                .get("date")
            )
            if nct_id and last_update:
                last_known[nct_id] = last_update
    return last_known


def run() -> dict:
    setup_run_logging()
    universe = latest_universe_rows()
    if not universe:
        _logger.warning("No universe rows available — run run_sec_universe_ingest.py first")
        return {"companies_attempted": 0, "studies_landed": 0}

    today = date.today()
    studies_landed = 0
    history_fetched = 0
    history_skipped_unchanged = 0

    last_known_updates = _load_last_known_updates(today)
    _logger.info("Loaded %d known NCT-ID last-update dates from the last %d days", len(last_known_updates), _BASELINE_LOOKBACK_DAYS)

    with ClinicalTrialsClient() as client:
        for row in universe:
            name = row.get("name")
            cik = row.get("cik")
            if not name:
                continue

            studies = client.fetch_studies_for_sponsor(ctgov_query_name(name))
            for study in studies:
                nct_id = study.get("protocolSection", {}).get("identificationModule", {}).get("nctId")
                if not nct_id:
                    continue
                last_update = (
                    study.get("protocolSection", {})
                    .get("statusModule", {})
                    .get("lastUpdatePostDateStruct", {})
                    .get("date")
                )
                if last_update and last_known_updates.get(nct_id) == last_update:
                    history_skipped_unchanged += 1
                    continue

                history = client.fetch_study_version_history(nct_id)
                history_fetched += 1
                if history:
                    raw_zone.write(
                        source="clinicaltrials_history", entity=nct_id, as_of_date=today, payload=history
                    )

            # Landed after the histories: these studies are the next run's "already known" baseline, so a run killed
            # halfway through a company must not mark its unfetched histories as known.
            if studies:
                raw_zone.write(source="clinicaltrials_studies", entity=cik or name, as_of_date=today, payload=studies)
                studies_landed += len(studies)
        failures = list(client.failures)

    summary = {
        "companies_attempted": len(universe),
        "studies_landed": studies_landed,
        "history_fetched": history_fetched,
        "history_skipped_unchanged": history_skipped_unchanged,
        "fetch_failures": record_fetch_failures(failures),
    }
    _logger.info("ClinicalTrials.gov ingest complete: %s", summary)
    return summary


if __name__ == "__main__":
    result = run()
    print(f"__SCHEDULER_RESULT__:{json.dumps(result)}")
