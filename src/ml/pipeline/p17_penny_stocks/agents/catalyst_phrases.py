"""
P17 catalyst phrases: classify 8-K text into catalyst kinds.

Input is a filing record from the 8-K text cache (``Edgar8kTextDownloader``): the
8-K document and its EX-99 press releases as plain text. Matching only looks at
each document's *lead* — the press-release headline and opening paragraphs, and
the 8-K's item narrative after the cover page — because full filings are noisy:
risk-factor boilerplate mentions "FDA approval", option "grants", forward-looking
"guidance", and executive bios name past "defense" or "acquisition" work.

Phrases are deliberately multi-word events ("received FDA clearance",
"awarded a ... contract", "definitive merger agreement"), not topic words.
A lead that announces a financing (offering, registered direct, reverse split,
delisting notice) is flagged dilutive: the CatalystAgent then scores the filing
as no catalyst at all, whatever its item codes say.
"""

import re
from typing import Any, Dict, List, Mapping, Pattern, Tuple

#: Characters of each document's lead that are searched.
LEAD_CHARS = 1500

_COVER_END_RE = re.compile(r"emerging growth company", re.IGNORECASE)
_ITEM_RE = re.compile(r"\bItem\s+[1-9]\.\d{2}\b", re.IGNORECASE)
_LEAD_STOP_RE = re.compile(
    r"forward[- ]looking statements|safe harbor|\babout [A-Z][\w.&,' -]{1,60}\b(?:inc|corp|ltd|plc|holdings|company)\b|\bSIGNATURES?\b",
    re.IGNORECASE,
)
_EXHIBIT_PREFIX_RE = re.compile(r"^(?:document\s+)?(?:exhibit\s+99\.\d+\s*)?", re.IGNORECASE)


def _compile(patterns: Mapping[str, str]) -> Dict[str, Pattern[str]]:
    return {name: re.compile(p, re.IGNORECASE) for name, p in patterns.items()}


_FDA = r"(?:u\.s\. )?(?:fda|food and drug administration)(?: \(\W*fda\W*\))?"
_NOT_IND = r"(?![^.]{0,50}(?:investigational new drug|\bind\b))"  # an IND clearance only lets a trial start
# "FDA approved" used as an adjective ("no FDA approved therapies", "FDA-cleared devices") is not an event.
_NOT_ADJECTIVE = r"(?! (?:therap|treatment|drug|product|device|medic|option|indication|label)\w*)"

TIER1_PATTERNS = _compile(
    {
        "fda_approval": rf"(?<!\bno )\b{_FDA} (?:has )?(?:approved|cleared|granted (?:marketing )?approval)\b{_NOT_ADJECTIVE}{_NOT_IND}"
        rf"|\b(?:receive[sd]?|received|granted|obtain(?:s|ed)?|wins?|won) (?:the )?(?:\w+ )?{_FDA}[^.]{{0,30}}\b(?:approval|clearance)\b{_NOT_IND}"
        r"|\b510\(k\) clearance\b|\bbreakthrough (?:therapy|device) designation\b",
        "trial_success": r"\b(?:met|achieved|meets|achieves) (?:its|the|all) (?:\w+ ){0,2}primary (?:efficacy )?endpoints?\b"
        r"|\bpositive (?:topline|top-line|phase [123i]+\w*) (?:results|data)\b",
        "contract_award": r"\b(?:awarded|awards|wins|won|receives?|received|secures?|secured) (?:an? |the )?[^.]{0,60}\bcontract\b"
        r"|\bcontract awards?\b",
        "government_order": r"\b(?:department of defense|dod|u\.s\. (?:army|navy|air force|space force|marine corps)|darpa|nasa)\b"
        r"[^.]{0,80}\b(?:contract|award|order|task order|purchase order)\b",
        "merger_agreement": r"\bdefinitive (?:merger|acquisition) agreement\b|\bdefinitive agreement (?:to|under which|pursuant to which)\b"
        r"|\bagreement and plan of merger\b|\bto be acquired by\b|\bletter of intent to (?:acquire|merge|be acquired)\b"
        # A third-party offer for the shares; an issuer's own "Dutch auction" buyback says "to purchase up to $X".
        r"|\btender offer (?:for|to acquire) (?:all|any and all|the outstanding)\b",
        "guidance_raise": r"\b(?:rais|increas)(?:es|ed|ing) (?:its |the )?(?:full[- ]year |fiscal (?:year )?(?:\d{4} )?|annual |\d{4} )?"
        r"(?:revenue |sales |financial |earnings )?(?:guidance|outlook)\b",
        "record_revenue": r"\b(?:reports?|reported|announces?|announced|delivers?|delivered|achieves?|achieved) record\b[^.]{0,30}\brevenues?\b"
        r"|\brecord (?:first|second|third|fourth|q[1-4]|quarterly|annual|full[- ]year|fiscal (?:year )?\d{4}) (?:quarter )?revenues?\b",
    }
)

TIER2_PATTERNS = _compile(
    {
        "fda_ind_clearance": rf"\b{_FDA} (?:has )?cleared\b[^.]{{0,60}}\b(?:investigational new drug|ind)\b",
        "patent": r"\b(?:awarded|issued|granted|receives?|received|secures?|secured) (?:a |an )(?:new |key |additional )?"
        r"(?:u\.s\. |european |chinese |japanese )?patent\b|\bnotice of allowance\b|\bpatent (?:has been |was )?(?:issued|granted)\b",
        "partnership": r"\b(?:enter(?:s|ed)? into|announces?|announced|signs?|signed|forms?|formed) (?:an? |the )?(?:new )?"
        r"(?:strategic|commercial|exclusive|global) (?:partnership|collaboration|alliance|distribution agreement)\b",
        "launch": r"\b(?:commercial|product) launch\b|\b(?:announces?|announced|completes?|completed) (?:the )?(?:commercial )?launch\b"
        r"(?! of (?:an? |its |the )?(?:proposed )?(?:exchange|tender|public|underwritten|registered|notes|senior|debt|offering))",
        "uplisting": r"\bapproved (?:for listing|to list) on (?:the )?(?:nasdaq|nyse)\b|\buplist(?:ing|ed|s)? (?:to|on) (?:the )?(?:nasdaq|nyse)\b",
        "ai": r"\b(?:artificial intelligence|ai)[- ](?:powered|driven|native|platform|agents?|data cent(?:er|re)s?|infrastructure|compute)\b",
        "milestone": r"\bmilestone payments?\b|\b(?:achieves?|achieved|reach(?:es|ed)) (?:a |an |the )?(?:\w+ ){0,2}milestone\b",
        "grant_funding": r"\b(?:sbir|nih|non-dilutive|federal|government|research) grants?\b|\bgrant (?:award|funding)\b",
    }
)

DILUTIVE_PATTERNS = _compile(
    {
        "offering": r"(?<!initial )\b(?:public|registered direct|private placement|underwritten|at-the-market|best efforts) offering\b"
        r"|\bpricing of\b(?![^.]{0,60}\binitial public)[^.]{0,60}\b(?:offering|private placement)\b|\bannounces? (?:proposed )?(?:\$[\d.,]+ (?:million )?)?offering\b",
        "reverse_split": r"\breverse (?:stock )?split\b",
        "delisting": r"\b(?:notice|notification) of (?:delisting|non-?compliance)\b|\bdeficiency (?:letter|notice)\b",
        "going_concern": r"\bgoing concern\b",
    }
)


def _cut_lead(text: str) -> str:
    """Return the first ``LEAD_CHARS`` of ``text``, stopped early at boilerplate sections."""
    lead = text[:LEAD_CHARS]
    stop = _LEAD_STOP_RE.search(lead, 80)  # never stop inside the headline itself
    return lead[: stop.start()] if stop else lead


def document_lead(doc: Mapping[str, Any]) -> str:
    """
    Return the searchable lead of one cached document.

    Args:
        doc: ``{"type", "filename", "text"}`` from the 8-K text cache.

    Returns:
        For an EX-99 exhibit, its opening (headline + first paragraphs); for the 8-K document,
        the item narrative after the cover page; "" for anything else.
    """
    doc_type = str(doc.get("type", "")).upper()
    text = str(doc.get("text", ""))
    if doc_type.startswith("EX-99"):
        return _cut_lead(_EXHIBIT_PREFIX_RE.sub("", text, count=1))
    if doc_type in ("8-K", "8-K/A"):
        cover = _COVER_END_RE.search(text)
        item = _ITEM_RE.search(text, cover.end() if cover else 0)
        return _cut_lead(text[item.start() :]) if item else ""
    return ""


def filing_leads(record: Mapping[str, Any]) -> str:
    """Join the leads of every document in a cached filing record."""
    return " \n ".join(lead for lead in (document_lead(d) for d in record.get("documents", []) or []) if lead)


def match_phrases(text: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Find catalyst and dilution phrases in a lead text.

    Args:
        text: Lead text from ``filing_leads``.

    Returns:
        ``(tier1_kinds, tier2_kinds, dilutive_kinds)`` — names of the patterns that matched.
    """
    tier1 = [name for name, p in TIER1_PATTERNS.items() if p.search(text)]
    tier2 = [name for name, p in TIER2_PATTERNS.items() if p.search(text)]
    dilutive = [name for name, p in DILUTIVE_PATTERNS.items() if p.search(text)]
    return tier1, tier2, dilutive
