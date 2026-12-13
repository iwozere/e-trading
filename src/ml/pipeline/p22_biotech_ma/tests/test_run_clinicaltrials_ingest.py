"""Tests for jobs/run_clinicaltrials_ingest.py: the "already known" baseline and the landing order.

No live DB or network; `run()` is tested only for the order it lands data in,
with a fake client. `_load_last_known_updates` is pure raw-zone logic and
is worth testing on its own: it's the fix for the 2026-09-02 production
timeout (see config.py's CLINICALTRIALS_HISTORY_RATE_LIMIT_RPS docstring).
"""

import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p22_biotech_ma.ingest import raw_zone
from src.ml.pipeline.p22_biotech_ma.jobs import run_clinicaltrials_ingest as job
from src.ml.pipeline.p22_biotech_ma.jobs.run_clinicaltrials_ingest import _load_last_known_updates

_STUDY = {
    "protocolSection": {
        "identificationModule": {"nctId": "NCT00000001"},
        "statusModule": {"lastUpdatePostDateStruct": {"date": "2026-08-15", "type": "ACTUAL"}},
    }
}


def test_load_last_known_updates_no_prior_partition_returns_empty(tmp_path):
    assert _load_last_known_updates(date(2026, 9, 2), root=tmp_path) == {}


def test_load_last_known_updates_reads_prior_partition_not_today(tmp_path):
    raw_zone.write(
        source="clinicaltrials_studies", entity="0001", as_of_date=date(2026, 9, 1), payload=[_STUDY], root=tmp_path
    )

    result = _load_last_known_updates(date(2026, 9, 2), root=tmp_path)

    assert result == {"NCT00000001": "2026-08-15"}


def test_load_last_known_updates_ignores_todays_in_progress_partition(tmp_path):
    """A study landed under TODAY's own partition (this run already wrote it) must not count as
    'previously known' — otherwise every study would always look unchanged and history would
    never be fetched even for genuinely new studies."""
    raw_zone.write(
        source="clinicaltrials_studies", entity="0001", as_of_date=date(2026, 9, 2), payload=[_STUDY], root=tmp_path
    )

    result = _load_last_known_updates(date(2026, 9, 2), root=tmp_path)

    assert result == {}


def test_load_last_known_updates_skips_studies_missing_nct_id_or_date(tmp_path):
    incomplete = {"protocolSection": {"identificationModule": {}, "statusModule": {}}}
    raw_zone.write(
        source="clinicaltrials_studies", entity="0001", as_of_date=date(2026, 9, 1), payload=[incomplete], root=tmp_path
    )

    assert _load_last_known_updates(date(2026, 9, 2), root=tmp_path) == {}


def test_load_last_known_updates_merges_across_multiple_companies_in_same_partition(tmp_path):
    other_study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT00000002"},
            "statusModule": {"lastUpdatePostDateStruct": {"date": "2026-07-01"}},
        }
    }
    raw_zone.write(
        source="clinicaltrials_studies", entity="0001", as_of_date=date(2026, 9, 1), payload=[_STUDY], root=tmp_path
    )
    raw_zone.write(
        source="clinicaltrials_studies", entity="0002", as_of_date=date(2026, 9, 1), payload=[other_study], root=tmp_path
    )

    result = _load_last_known_updates(date(2026, 9, 2), root=tmp_path)

    assert result == {"NCT00000001": "2026-08-15", "NCT00000002": "2026-07-01"}


def _study(nct_id: str, updated: str) -> dict[str, Any]:
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct_id},
            "statusModule": {"lastUpdatePostDateStruct": {"date": updated}},
        }
    }


def test_load_last_known_updates_survives_a_partial_partition(tmp_path):
    """An interrupted run must not hide what older, complete partitions hold (2026-12-04 incident)."""
    full = [_study("NCT00000001", "2026-11-01"), _study("NCT00000002", "2026-11-02")]
    raw_zone.write(source="clinicaltrials_studies", entity="0001", as_of_date=date(2026, 12, 3), payload=full, root=tmp_path)
    partial = [_study("NCT00000001", "2026-12-04")]
    raw_zone.write(source="clinicaltrials_studies", entity="0001", as_of_date=date(2026, 12, 4), payload=partial, root=tmp_path)

    result = _load_last_known_updates(date(2026, 12, 7), root=tmp_path)

    assert result == {"NCT00000001": "2026-12-04", "NCT00000002": "2026-11-02"}


class _KilledClient:
    """Finishes the first company, then dies while fetching the second company's history."""

    failures: list[Any] = []

    def __enter__(self) -> "_KilledClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        pass

    def fetch_studies_for_sponsor(self, sponsor_name: str) -> list[dict[str, Any]]:
        return [_study("NCT00000001" if "alpha" in sponsor_name.lower() else "NCT00000002", "2026-12-01")]

    def fetch_study_version_history(self, nct_id: str) -> list[dict[str, Any]]:
        if nct_id == "NCT00000002":
            raise KeyboardInterrupt
        return [{"version": 0}]


def test_run_killed_mid_company_does_not_land_that_company(monkeypatch: pytest.MonkeyPatch):
    written: list[tuple[str, str]] = []
    monkeypatch.setattr(job, "setup_run_logging", lambda: None)
    monkeypatch.setattr(job, "latest_universe_rows", lambda: [{"name": "Alpha", "cik": "1"}, {"name": "Beta", "cik": "2"}])
    monkeypatch.setattr(job, "_load_last_known_updates", lambda _today: {})
    monkeypatch.setattr(job, "ClinicalTrialsClient", _KilledClient)
    monkeypatch.setattr(job.raw_zone, "write", lambda source, entity, **_kw: written.append((source, entity)))

    with pytest.raises(KeyboardInterrupt):
        job.run()

    assert written == [("clinicaltrials_history", "NCT00000001"), ("clinicaltrials_studies", "1")]
