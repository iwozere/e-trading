"""Tests for ingest/activist_positions.py (spec §2.6.2, §4.7). No live DB or network — repo/edgar
are MagicMocks/fakes."""

import sys
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p22_biotech_ma.ingest.activist_positions import (
    classify_filer_type,
    efts_names_by_cik,
    extract_pct_of_class,
    load_activist_filers,
    load_crossover_funds,
    parse_source_url,
    reclassify_filer_types,
    repair_missing_pct,
    parse_13dg_header,
    run,
)

# Trimmed from real primary_doc.xml files (0001731122-26-001384, 0002100121-26-001147), 2026-11-01.
_REAL_13D_XML = """<?xml version="1.0" encoding="UTF-8"?><edgarSubmission xmlns="http://www.sec.gov/edgar/schedule13D" xmlns:com="http://www.sec.gov/edgar/common">
  <schemaVersion>X0202</schemaVersion>
<headerData>
    <submissionType>SCHEDULE 13D/A</submissionType>
    <filerInfo>
      <filer>
        <filerCredentials>
          <!-- Field: Pseudo-Tag; ID: Name; Data: GLENBROOK CAPITAL MANAGEMENT -->
          <cik>0001273782</cik>
          <ccc>XXXXXXXX</ccc>
        </filerCredentials>
      </filer>
      <liveTestFlag>LIVE</liveTestFlag>
    </filerInfo>
  </headerData>
  <formData>
    <coverPageHeader>
      <issuerInfo>
        <issuerCIK>0001680378</issuerCIK>
        <issuerName>SenesTech, Inc.</issuerName>
      </issuerInfo>
    </coverPageHeader>
    <reportingPersons>
      <reportingPersonInfo>
        <reportingPersonCIK>0001273782</reportingPersonCIK>
        <reportingPersonNoCIK>N</reportingPersonNoCIK>
        <reportingPersonName>GLENBROOK CAPITAL &amp; CO</reportingPersonName>
        <percentOfClass>40.51</percentOfClass>
      </reportingPersonInfo>
    </reportingPersons>
  </formData>
</edgarSubmission>
"""

_REAL_13G_XML = """<?xml version="1.0" encoding="UTF-8"?><edgarSubmission xmlns="http://www.sec.gov/edgar/schedule13g" xmlns:com="http://www.sec.gov/edgar/common">
<schemaVersion>X0202</schemaVersion>
<headerData>
<submissionType>SCHEDULE 13G/A</submissionType>
<filerInfo>
<filer>
<filerCredentials>
<cik>0002100121</cik>
<ccc>XXXXXXXX</ccc>
</filerCredentials>
</filer>
</filerInfo>
</headerData>
<formData>
<coverPageHeader>
<issuerInfo>
<issuerCik>0000752642</issuerCik>
<issuerName>UMH Properties Inc</issuerName>
</issuerInfo>
</coverPageHeader>
<coverPageHeaderReportingPersonDetails>
<reportingPersonName>Vanguard Portfolio Management</reportingPersonName>
<classPercent>4.99</classPercent>
</coverPageHeaderReportingPersonDetails>
<items><item4><classPercent>4.99</classPercent></item4></items>
</formData>
</edgarSubmission>
"""

_REAL_HEADER = """SUBJECT COMPANY:\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tValion Bio, Inc.
\t\tCENTRAL INDEX KEY:\t\t\t0001787740
\t\tSTATE OF INCORPORATION:\t\t\tDE

FILED BY:\t\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\t3i, LP
\t\tCENTRAL INDEX KEY:\t\t\t0001841619
\t\tSTATE OF INCORPORATION:\t\t\tDE
"""

_MULTI_FILER_HEADER = """SUBJECT COMPANY:\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tTarget Biotech Inc
\t\tCENTRAL INDEX KEY:\t\t\t0000000042

FILED BY:\t\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tActivist Fund LP
\t\tCENTRAL INDEX KEY:\t\t\t0000000099

REPORTING-OWNER:\t

\tOWNER DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tActivist Fund GP LLC
\t\tCENTRAL INDEX KEY:\t\t\t0000000098
"""


# ---------------------------------------------------------------------
# parse_13dg_header
# ---------------------------------------------------------------------

def test_parse_13dg_header_single_filer():
    result = parse_13dg_header(_REAL_HEADER)
    assert result == {
        "subject_cik": "0001787740",
        "filers": [{"cik": "0001841619", "name": "3i, LP"}],
    }


def test_parse_13dg_header_multiple_filer_blocks():
    result = parse_13dg_header(_MULTI_FILER_HEADER)
    assert result is not None
    assert result["subject_cik"] == "0000000042"
    assert result["filers"] == [
        {"cik": "0000000099", "name": "Activist Fund LP"},
        {"cik": "0000000098", "name": "Activist Fund GP LLC"},
    ]


def test_parse_13dg_header_no_subject_company_returns_none():
    assert parse_13dg_header("not a real filing header") is None


def test_parse_13dg_header_no_filer_block_returns_empty_filers():
    text = "SUBJECT COMPANY:\n\tCOMPANY DATA:\n\t\tCENTRAL INDEX KEY:\t0000000001\n"
    result = parse_13dg_header(text)
    assert result == {"subject_cik": "0000000001", "filers": []}


def test_parse_13dg_header_xml_13d_pairs_filer_cik_with_reporting_person_name():
    assert parse_13dg_header(_REAL_13D_XML) == {
        "subject_cik": "0001680378",
        "filers": [{"cik": "0001273782", "name": "GLENBROOK CAPITAL & CO"}],
    }


def test_parse_13dg_header_xml_13g_lowercase_issuer_cik_and_no_reporting_cik():
    assert parse_13dg_header(_REAL_13G_XML) == {
        "subject_cik": "0000752642",
        "filers": [{"cik": "0002100121", "name": None}],
    }


def test_parse_13dg_header_xml_without_issuer_cik_returns_none():
    assert parse_13dg_header("<edgarSubmission><headerData/></edgarSubmission>") is None


# ---------------------------------------------------------------------
# efts_names_by_cik
# ---------------------------------------------------------------------

def test_efts_names_by_cik_parses_display_names_with_and_without_ticker():
    names = efts_names_by_cik([
        "SenesTech, Inc.  (SNES)  (CIK 0001680378)",
        "GLENBROOK CAPITAL MANAGEMENT  (CIK 0001273782)",
        "garbage",
    ])
    assert names == {"0001680378": "SenesTech, Inc.", "0001273782": "GLENBROOK CAPITAL MANAGEMENT"}


# ---------------------------------------------------------------------
# extract_pct_of_class
# ---------------------------------------------------------------------

def test_extract_pct_of_class_one_value():
    text = "<item5><percentOfClass>9.9</percentOfClass></item5>"
    assert extract_pct_of_class(text) == 9.9


def test_extract_pct_of_class_takes_highest_of_joint_filers():
    # Avoro on WHWK, 2026-05-14: adviser 19.99, fund 4.1, controlling person 19.99.
    text = "<percentOfClass>19.99</percentOfClass><percentOfClass>4.1</percentOfClass><percentOfClass>19.99</percentOfClass>"
    assert extract_pct_of_class(text) == 19.99


def test_extract_pct_of_class_repeated_same_value():
    text = "<percentOfClass>9.9</percentOfClass><percentOfClass>9.9</percentOfClass>"
    assert extract_pct_of_class(text) == 9.9


def test_extract_pct_of_class_none_when_absent():
    assert extract_pct_of_class("no percentages here") is None


def test_extract_pct_of_class_reads_13g_class_percent():
    assert extract_pct_of_class(_REAL_13G_XML) == 4.99


# ---------------------------------------------------------------------
# load_activist_filers
# ---------------------------------------------------------------------

def test_load_activist_filers_reads_real_repo_config():
    """Round-trips the real config/activist_filers.yaml file."""
    ciks = load_activist_filers()
    assert "0001577524" in ciks  # Sarissa Capital Management, live-verified in that file's header


def test_load_activist_filers_missing_file_returns_empty_set(tmp_path):
    assert load_activist_filers(tmp_path / "does_not_exist.yaml") == set()


def test_load_activist_filers_zero_pads_ciks(tmp_path):
    f = tmp_path / "filers.yaml"
    f.write_text("activist_filer_ciks:\n  - '1577524'\n", encoding="utf-8")
    assert load_activist_filers(f) == {"0001577524"}


# ---------------------------------------------------------------------
# classify_filer_type
# ---------------------------------------------------------------------

def test_classify_filer_type_activist_from_config_list():
    repo = MagicMock()
    result = classify_filer_type("0001577524", repo, {"0001577524"})
    assert result == "activist"
    repo.get_company_by_cik.assert_not_called()  # activist check short-circuits


def test_classify_filer_type_strategic_corporate_from_acquirer_role():
    repo = MagicMock()
    repo.get_company_by_cik.return_value = {"role": "acquirer"}
    assert classify_filer_type("0000000001", repo, set()) == "strategic_corporate"


def test_classify_filer_type_none_when_unrecognized():
    repo = MagicMock()
    repo.get_company_by_cik.return_value = None
    assert classify_filer_type("0000000001", repo, set()) is None


def test_classify_filer_type_none_when_target_role_not_acquirer():
    repo = MagicMock()
    repo.get_company_by_cik.return_value = {"role": "target"}
    assert classify_filer_type("0000000001", repo, set()) is None


def test_classify_filer_type_crossover_fund_from_config_list():
    repo = MagicMock()
    assert classify_filer_type("0001263508", repo, {"0001577524"}, {"0001263508"}) == "crossover_fund"
    repo.get_company_by_cik.assert_not_called()


def test_load_crossover_funds_reads_real_repo_config():
    crossover = load_crossover_funds()
    assert "0001263508" in crossover  # Baker Bros Advisors
    assert not crossover & load_activist_filers()  # the two lists never overlap


def test_load_crossover_funds_missing_key_returns_empty_set(tmp_path):
    f = tmp_path / "filers.yaml"
    f.write_text("activist_filer_ciks:\n  - '1577524'\n", encoding="utf-8")
    assert load_crossover_funds(f) == set()


def test_reclassify_filer_types_updates_only_changed_filers():
    repo = MagicMock()
    repo.get_company_by_cik.return_value = None
    repo.list_activist_position_filer_types.return_value = [
        ("0001263508", "activist"),   # Baker Bros: activist -> crossover_fund
        ("0001577524", "activist"),   # Sarissa: unchanged
        ("0000000009", None),         # unknown filer: unchanged
    ]
    repo.set_activist_position_filer_type.return_value = 40
    summary = reclassify_filer_types(repo)
    repo.set_activist_position_filer_type.assert_called_once_with("0001263508", "crossover_fund")
    assert summary == {
        "filers_checked": 3,
        "filers_changed": 1,
        "rows_updated": 40,
        "changes": {"activist->crossover_fund": 1},
    }


# ---------------------------------------------------------------------
# run
# ---------------------------------------------------------------------

def _hit(ciks, form, adsh, doc="primary_doc.xml", file_date="2026-09-01", display_names=None):
    source = {"ciks": ciks, "form": form, "adsh": adsh, "file_date": file_date}
    if display_names is not None:
        source["display_names"] = display_names
    return {"_id": f"{adsh}:{doc}", "_source": source}


def test_run_xml_13g_writes_position_named_from_efts_display_names():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 3, "cik": "0000752642"}]
    repo.get_company_by_cik.return_value = None
    edgar = MagicMock()
    edgar.efts_filings_search.return_value = [_hit(
        ["0000752642", "0002100121"], "SCHEDULE 13G/A", "0002100121-26-001147",
        display_names=["UMH PROPERTIES, INC.  (UMH, UMH-PD)  (CIK 0000752642)", "VANGUARD PORTFOLIO MANAGEMENT LLC  (CIK 0002100121)"],
    )]
    edgar.fetch_filing_document.return_value = _REAL_13G_XML

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["positions_written"] == 1
    assert summary["rejection_breakdown"] == {}
    kwargs = repo.upsert_activist_position.call_args.kwargs
    assert kwargs["company_id"] == 3
    assert kwargs["filer_cik"] == "0002100121"
    assert kwargs["filer_name"] == "VANGUARD PORTFOLIO MANAGEMENT LLC"
    assert kwargs["form_type"] == "SC 13G/A"
    assert kwargs["pct_of_class"] == 4.99


def test_run_xml_13d_falls_back_to_reporting_person_name():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 5, "cik": "0001680378"}]
    repo.get_company_by_cik.return_value = None
    edgar = MagicMock()
    edgar.efts_filings_search.return_value = [_hit(["0001680378", "0001273782"], "SCHEDULE 13D/A", "0001731122-26-001384")]
    edgar.fetch_filing_document.return_value = _REAL_13D_XML

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["positions_written"] == 1
    kwargs = repo.upsert_activist_position.call_args.kwargs
    assert kwargs["filer_name"] == "GLENBROOK CAPITAL & CO"
    assert kwargs["pct_of_class"] == 40.51


def test_run_writes_activist_position_for_subject_in_universe():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 7, "cik": "0001787740"}]
    repo.get_company_by_cik.return_value = None
    edgar = MagicMock()
    edgar.efts_filings_search.return_value = [_hit(["0001787740", "0001841619"], "SCHEDULE 13D", "0001-26-000001")]
    edgar.fetch_filing_document.return_value = _REAL_HEADER

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["positions_written"] == 1
    repo.upsert_activist_position.assert_called_once()
    kwargs = repo.upsert_activist_position.call_args.kwargs
    assert kwargs["company_id"] == 7
    assert kwargs["filer_cik"] == "0001841619"
    assert kwargs["form_type"] == "SC 13D"
    assert kwargs["stated_intent"] is None
    assert kwargs["filed_date"] == date(2026, 9, 1)
    assert kwargs["known_from"] == datetime(2026, 9, 1, tzinfo=timezone.utc)  # filing date, not ingest time (spec §8.3)


def test_run_dedupes_hits_across_form_queries():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 7, "cik": "0001787740"}]
    edgar = MagicMock()
    same_hit = _hit(["0001787740", "0001841619"], "SCHEDULE 13D", "0001-26-000001")
    # Same _id returned for every form query (a MagicMock without side_effect returns it every call).
    edgar.efts_filings_search.return_value = [same_hit]
    edgar.fetch_filing_document.return_value = _REAL_HEADER

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["filings_matched"] == 1  # deduped across the 4 form-type queries
    assert summary["positions_written"] == 1


def test_run_skips_subject_not_in_universe():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 7, "cik": "0000000999"}]
    edgar = MagicMock()
    edgar.efts_filings_search.return_value = [_hit(["0001787740", "0001841619"], "SCHEDULE 13D", "0001-26-000002")]
    edgar.fetch_filing_document.return_value = _REAL_HEADER

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["positions_written"] == 0
    assert summary["rejection_breakdown"] == {"subject_not_in_universe": 1}


def test_run_skips_document_fetch_failure():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 7, "cik": "0001787740"}]
    edgar = MagicMock()
    edgar.efts_filings_search.return_value = [_hit(["0001787740", "0001841619"], "SCHEDULE 13D", "0001-26-000003")]
    edgar.fetch_filing_document.return_value = None

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["rejection_breakdown"] == {"document_fetch_failed": 1}


def test_run_writes_one_row_per_filer_for_multi_filer_filing():
    repo = MagicMock()
    repo.list_companies_full.return_value = [{"company_id": 7, "cik": "0000000042"}]
    repo.get_company_by_cik.return_value = None
    edgar = MagicMock()
    edgar.efts_filings_search.return_value = [
        _hit(["0000000042", "0000000099", "0000000098"], "SCHEDULE 13D", "0001-26-000004"),
    ]
    edgar.fetch_filing_document.return_value = _MULTI_FILER_HEADER

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1))

    assert summary["positions_written"] == 2
    assert repo.upsert_activist_position.call_count == 2


# ---------------------------------------------------------------------
# parse_source_url / repair_missing_pct
# ---------------------------------------------------------------------

_URL = "https://www.sec.gov/Archives/edgar/data/1446847/000089914026000333/primary_doc.xml"


def test_parse_source_url_splits_cik_accession_filename():
    assert parse_source_url(_URL) == ("1446847", "000089914026000333", "primary_doc.xml")


def test_parse_source_url_rejects_other_urls():
    assert parse_source_url("https://example.com/x") is None
    assert parse_source_url("") is None


def test_repair_missing_pct_fetches_each_filing_once_and_updates_its_rows():
    repo = MagicMock()
    repo.list_activist_positions_missing_pct.return_value = [(1, _URL), (2, _URL), (3, None)]
    repo.set_activist_position_pct.return_value = 2
    edgar = MagicMock()
    edgar.fetch_filing_document.return_value = "<percentOfClass>5.6</percentOfClass><percentOfClass>5.8</percentOfClass>"

    summary = repair_missing_pct(repo, edgar)

    edgar.fetch_filing_document.assert_called_once_with("1446847", "000089914026000333", "primary_doc.xml")
    repo.set_activist_position_pct.assert_called_once_with([1, 2], 5.8)
    assert summary == {
        "filings_checked": 2,
        "filings_repaired": 1,
        "rows_updated": 2,
        "still_missing": {"bad_source_url": 1},
    }


def test_repair_missing_pct_counts_fetch_failures_and_documents_without_pct():
    other = _URL.replace("000089914026000333", "000089914026000334")
    repo = MagicMock()
    repo.list_activist_positions_missing_pct.return_value = [(1, _URL), (2, other)]
    edgar = MagicMock()
    edgar.fetch_filing_document.side_effect = [None, "<html>no tags</html>"]

    summary = repair_missing_pct(repo, edgar)

    repo.set_activist_position_pct.assert_not_called()
    assert summary["still_missing"] == {"document_fetch_failed": 1, "no_pct_in_document": 1}


def test_run_skips_filings_already_stored():
    """An overlapping daily window neither re-fetches nor re-counts a stored filing."""
    repo, edgar = MagicMock(), MagicMock()
    repo.list_companies_full.return_value = [{"cik": "0000000001", "company_id": 7}]
    repo.list_activist_position_source_urls.return_value = {
        "https://www.sec.gov/Archives/edgar/data/1/000000000126000001/primary_doc.xml"
    }
    edgar.efts_filings_search.return_value = [_hit(["0000000001"], "SCHEDULE 13D", "0000000001-26-000001")]

    summary = run(repo, edgar, as_of_date=date(2026, 9, 1), lookback_days=4)

    edgar.fetch_filing_document.assert_not_called()
    assert summary["positions_written"] == 0
    assert summary["rejection_breakdown"] == {"already_ingested": 1}
