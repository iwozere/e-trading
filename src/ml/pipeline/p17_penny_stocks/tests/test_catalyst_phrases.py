"""Tests for P17 catalyst phrases (lead extraction + phrase matching), using real 8-K wording."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.pipeline.p17_penny_stocks.agents.catalyst_phrases import document_lead, filing_leads, match_phrases

_COVER = "UNITED STATES SECURITIES AND EXCHANGE COMMISSION FORM 8-K ... Emerging growth company ☐ "


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("today announced that the U.S. Food and Drug Administration (FDA) has approved Lohypto (lorundrostat)", "fda_approval"),
        ("Acme Receives FDA 510(k) Clearance for its Vela Monitor", "fda_approval"),
        ("announcing positive topline results from QUELL-CV, a Phase 2 trial", "trial_success"),
        ("announcing its subsidiary was awarded a $10.6 Million U.S. Navy Task Order", "government_order"),
        ("Acme Secures $4 Million Contract with Regional Utility", "contract_award"),
        ("announced the execution of an Agreement and Plan of Merger in connection with its proposed acquisition", "merger_agreement"),
        ("Raised fiscal year 2027 outlook for revenue and adjusted EBITDA", "guidance_raise"),
        ("Foo Corp. commenced a tender offer for all outstanding shares of Acme at $4.10 per share in cash", "merger_agreement"),
        ("awarded a milestone U.S. Government Prime Contract award of $2.5 million", "contract_award"),
        ("Micron delivered record revenue and EPS in fiscal Q1", "record_revenue"),
    ],
)
def test_tier1_true_positives(text, kind):
    tier1, _, _ = match_phrases(text)
    assert kind in tier1


@pytest.mark.parametrize(
    "text",
    [
        "Item 1.01. Entry into a Material Definitive Agreement. On December 16, 2026, the Company entered",  # item title
        "a development plan designed to achieve U.S. Food and Drug Administration regulatory approval",  # a plan
        "the FDA cleared the Company's investigational new drug application to initiate a Phase 1/2 trial",  # IND
        "During his tenure, Walker helped drive record revenue, earnings and free cash flow",  # bio
        "Board Recommendation to Reject Cox Capital's Unsolicited Mini-Tender Offer",
        "a billion-dollar owner and operator of data centers; formerly CFO of a defense technology company",
        'announcing its intention to commence a modified "Dutch auction" tender offer (the "Offer") to purchase up to $80 million',
        "a debilitating and progressive disease with no FDA approved therapies",
        "the leading FDA-cleared device for home use",
    ],
)
def test_tier1_false_positives_from_prod_are_rejected(text):
    tier1, _, _ = match_phrases(text)
    assert tier1 == []


def test_ind_clearance_is_tier2():
    _, tier2, _ = match_phrases("the U.S. Food and Drug Administration (\"FDA\") cleared the Company's investigational new drug application")
    assert tier2 == ["fda_ind_clearance"]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Acme Announces Pricing of $20 Million Private Placement", "offering"),
        ("Item 1.01 Entry into a Material Definitive Agreement. Registered Direct Offering On December 21", "offering"),
        ("announced that its board approved a one-for-sixteen (1:16) reverse stock split", "reverse_split"),
        ("Item 3.01 Notice of Delisting or Failure to Satisfy a Continued Listing Rule", "delisting"),
    ],
)
def test_dilutive_phrases(text, kind):
    _, _, dilutive = match_phrases(text)
    assert kind in dilutive


@pytest.mark.parametrize(
    "text",
    [
        "Laris Growth Acquisition Corp. Announces the Pricing of $150 Million Initial Public Offering",
        "where he served as Chief Financial Officer during its initial public offering",
    ],
)
def test_ipo_mentions_are_not_dilutive(text):
    _, _, dilutive = match_phrases(text)
    assert dilutive == []


def test_launch_of_an_offering_is_not_a_product_launch():
    _, tier2, _ = match_phrases("BRC Group Holdings, Inc. Announces Launch of Exchange Offers for its 6.00% Senior Notes")
    assert "launch" not in tier2


def test_8k_lead_skips_cover_page_and_starts_at_first_item():
    doc = {"type": "8-K", "text": _COVER + "FDA approved in the cover? no. Item 8.01 Other Events. The FDA has approved Zentra."}
    lead = document_lead(doc)
    assert lead.startswith("Item 8.01")


def test_exhibit_lead_stops_at_forward_looking_statements():
    body = "Exhibit 99.1 Acme Launches Widget. Details of the new widget and its availability follow in this release. Forward-Looking Statements: the FDA has approved nothing"
    lead = document_lead({"type": "EX-99.1", "text": body})
    assert "FDA" not in lead
    assert lead.startswith("Acme Launches Widget")


def test_other_exhibits_are_ignored():
    assert document_lead({"type": "EX-10.1", "text": "the FDA has approved"}) == ""


def test_filing_leads_joins_documents():
    record = {
        "documents": [
            {"type": "8-K", "text": _COVER + "Item 7.01 Regulation FD Disclosure. See Exhibit 99.1."},
            {"type": "EX-99.1", "text": "Exhibit 99.1 Acme Receives FDA Approval for Zentra"},
        ]
    }
    leads = filing_leads(record)
    assert "Item 7.01" in leads
    assert "fda_approval" in match_phrases(leads)[0]
