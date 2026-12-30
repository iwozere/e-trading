"""
Repository layer for all p22_* tables (P22 Biotech M&A pipeline).

Accepts a SQLAlchemy Session in __init__ — never opens its own session.
All writes call self.session.flush() to materialise generated keys/counts
within the current Unit-of-Work; the surrounding service commits on success.

`upsert_financial_fact_bitemporal` is the one generic restatement-safe write
path (spec §2.4, §3.1): it closes the prior open row's `valid_to` and inserts
a new row, and is never bypassed with an in-place `UPDATE ... SET value` —
see docs/Design.md for why that invariant matters.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from sqlalchemy import ColumnElement, delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from src.data.db.models.model_p22_biotech_ma import (
    P22ActivistPosition,
    P22Asset,
    P22Company,
    P22CompanyAlias,
    P22CorporateAction,
    P22CorporateProcessEvent,
    P22Deal,
    P22FetchFailure,
    P22FinancialFact,
    P22PartnershipStructure,
    P22PatentExpiry,
    P22PriceDaily,
    P22ReviewItem,
    P22Score,
    P22ScoreRun,
    P22Trial,
    P22TrialAsset,
)

# `ingest/price_archive.py`'s pure adjustment math is imported lazily, inside
# `get_adjusted_close` below, rather than at module scope, which keeps the
# DB layer importable on its own and avoids a module-load-order dependency
# on a specific pipeline package.


def _trial_public_by(as_of: date) -> ColumnElement[bool]:
    """
    A trial counts as of `as_of` once it was first posted on CT.gov, or started when the posted
    date is not landed. A trial with neither date is left out.
    """
    return func.coalesce(P22Trial.first_posted_date, P22Trial.start_date) <= as_of


class P22Repo:
    """All repository operations for p22_* tables, bound to a single Session."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Company
    # ------------------------------------------------------------------

    def upsert_company(
        self,
        *,
        cik: Optional[str],
        name: str,
        ticker: Optional[str] = None,
        exchange: Optional[str] = None,
        sic_code: Optional[str] = None,
        is_active: Optional[bool] = None,
        delisted_date: Optional[date] = None,
        role: Optional[str] = None,
    ) -> int:
        """
        Upsert a company keyed on `cik` (spec §2.0's universe is CIK-keyed).
        Returns the company_id.
        """
        values: Dict[str, Any] = {
            "cik": cik,
            "name": name,
            "ticker": ticker,
            "exchange": exchange,
            "sic_code": sic_code,
            "is_active": is_active,
            "delisted_date": delisted_date,
            "role": role,
        }
        insert_stmt = pg_insert(P22Company).values(**values)
        upsert_stmt = insert_stmt.on_conflict_do_update(
            index_elements=["cik"],
            set_={k: insert_stmt.excluded[k] for k in values if k != "cik"},
        ).returning(P22Company.company_id)
        result = self.session.execute(upsert_stmt)
        self.session.flush()
        return result.scalar_one()

    def get_company_by_cik(self, cik: str) -> Optional[Dict[str, Any]]:
        """
        One company by CIK, zero-padded or not.

        `p22_company.cik` holds the 10-digit form (`entity_resolution.normalize_cik`), while raw-zone
        manifests carry the bare CIK the universe snapshot lists ("1367083"). Until 2026-10-28 this
        compared them as-is, so every normalization job keyed on a manifest entity matched nothing.
        A non-numeric key (a CT.gov sponsor name) is looked up unchanged and simply finds nothing.
        """
        key = cik.strip()
        if key.isdigit():
            key = key.lstrip("0").zfill(10)
        row = self.session.execute(select(P22Company).where(P22Company.cik == key)).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22Company.__table__.columns}

    def list_companies(self) -> Dict[int, str]:
        """`company_id -> name` for the whole resolved roster — the match target for alias resolution."""
        rows = self.session.execute(select(P22Company.company_id, P22Company.name)).all()
        return {row.company_id: row.name for row in rows}

    def upsert_acquirer_company(
        self, *, name: str, ticker: str, cik: Optional[str] = None
    ) -> int:
        """
        Upsert one acquirer-roster company (spec §2.0.4). Looks up by `cik`
        FIRST when one is given, then falls back to `ticker` — because
        `p22_company.ticker` has no DB-level uniqueness to upsert against via
        `ON CONFLICT`, unlike `cik`, which does.

        **Bug found and fixed 2026-08-31, live, the first time this method
        ran against real acquirer CIKs**: an earlier version checked by
        `ticker` only, regardless of whether `cik` was given. That crashed on
        a real `UniqueViolation` for Bristol-Myers Squibb — its
        DERA-resolved `p22_company` row (CIK `0000014272`) already exists,
        but SEC's own current ticker snapshot maps that CIK to `CELG-RI` (a
        leftover Celgene contingent-value-right security ticker from the
        BMY/Celgene merger), not `BMY`. The ticker-only lookup found no match
        and tried to INSERT a new row with the real CIK, colliding with the
        row that already has it. Checking `cik` first finds the correct
        existing row regardless of what stale/unrelated ticker string SEC's
        snapshot happens to have on file for it.

        Critically, the ticker fallback path looks up by `ticker` regardless
        of whether the matching row already has a `cik` — an acquirer that's
        also SIC-coded into the DERA target universe (large-cap pharma
        routinely is) may already exist as a `role='target'` row with a real
        `cik` we don't know about yet (the config's own `cik` is `null`).
        Without this check, a naive insert would create a second, duplicate
        identity for the same real-world company.

        When any match is found, `role` is merged (`target` + `acquirer` ->
        `both`) rather than overwritten, and — since the curated acquirer
        config is the more authoritative source for these two fields, as the
        BMY/CELG-RI case above demonstrates — `ticker` and `name` are updated
        to the config's values. Other fields (`exchange`, `sic_code`,
        `is_active`, `delisted_date`) are left alone; the acquirer config
        doesn't know about those.
        """
        existing = None
        if cik:
            existing = self.session.execute(select(P22Company).where(P22Company.cik == cik)).scalars().first()
        if existing is None:
            existing = self.session.execute(select(P22Company).where(P22Company.ticker == ticker)).scalars().first()

        if existing is not None:
            new_role = "both" if existing.role in ("target", "both") else "acquirer"
            self.session.execute(
                update(P22Company)
                .where(P22Company.company_id == existing.company_id)
                .values(role=new_role, ticker=ticker, name=name)
            )
            self.session.flush()
            return existing.company_id

        row = P22Company(cik=cik, name=name, ticker=ticker, role="acquirer")
        self.session.add(row)
        self.session.flush()
        return row.company_id

    def list_acquirer_companies(self) -> Dict[int, str]:
        """`company_id -> name` for every company with `role in ('acquirer','both')` — the match
        target for resolving Orange Book `Applicant_Full_Name` strings (spec §2.3, §4.1)."""
        rows = self.session.execute(
            select(P22Company.company_id, P22Company.name).where(P22Company.role.in_(("acquirer", "both")))
        ).all()
        return {row.company_id: row.name for row in rows}

    def list_companies_full(self) -> List[Dict[str, Any]]:
        """Every `p22_company` row, all columns — for callers that need more than `list_companies`'s
        `{company_id: name}` (e.g. `ingest/fmp_universe.py`'s need for `cik`/`ticker` too)."""
        rows = self.session.execute(select(P22Company)).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22Company.__table__.columns} for r in rows]

    def get_companies_without_verified_alias(self) -> List[int]:
        """
        `company_id`s with no `p22_company_alias` row where `is_verified = TRUE` — spec §8.2's
        data-quality invariant ("No `company` row without at least one verified alias"), consumed
        by `features/quality.assert_every_company_has_a_verified_alias`.
        """
        verified_ids = select(P22CompanyAlias.company_id).where(P22CompanyAlias.is_verified.is_(True)).distinct()
        rows = self.session.execute(
            select(P22Company.company_id).where(P22Company.company_id.not_in(verified_ids))
        ).all()
        return [row.company_id for row in rows]

    # ------------------------------------------------------------------
    # Company alias
    # ------------------------------------------------------------------

    def add_company_alias(
        self,
        *,
        company_id: int,
        alias: str,
        source: str,
        is_verified: bool = False,
        known_from: Optional[datetime] = None,
    ) -> None:
        """
        Upsert an alias (company_id, alias, source). `known_from` must be the
        underlying filing/document date, never the review date (spec §3.4).
        """
        stmt = pg_insert(P22CompanyAlias).values(
            company_id=company_id,
            alias=alias,
            source=source,
            is_verified=is_verified,
            known_from=known_from,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["company_id", "alias", "source"],
            set_={"is_verified": stmt.excluded.is_verified, "known_from": stmt.excluded.known_from},
        )
        self.session.execute(stmt)
        self.session.flush()

    # ------------------------------------------------------------------
    # Financial fact — bitemporal restatement-safe write (spec §2.4, §3.1)
    # ------------------------------------------------------------------

    def upsert_financial_fact_bitemporal(
        self,
        *,
        company_id: int,
        metric: str,
        value: Optional[float],
        known_from: datetime,
        source_id: str,
        unit: str = "USD",
        period_end: Optional[date] = None,
        valid_from: Optional[date] = None,
        source_url: Optional[str] = None,
    ) -> int:
        """
        Write a financial fact, honoring the bitemporal restatement rule:
        never UPDATE an existing row's value in place. If an open row
        (`valid_to IS NULL`) exists for this `(company_id, metric)`, its
        `valid_to` is closed to `valid_from` of the new row (or `known_from`'s
        date if `valid_from` is not given) and a new row is inserted.

        This is the ONLY code path that should write p22_financial_fact.
        Every other call site — vendor ingest, SEC XBRL ingest, anything
        added later — must funnel through this method, not hand-roll the
        close-and-insert logic itself (spec §3.1 is the single most
        important correctness property in the system; one implementation
        of the invariant, not several slightly different ones).

        Returns:
            The new fact_id.
        """
        new_valid_from = valid_from or known_from.date()

        open_row = self.session.execute(
            select(P22FinancialFact).where(
                P22FinancialFact.company_id == company_id,
                P22FinancialFact.metric == metric,
                P22FinancialFact.valid_to.is_(None),
            )
        ).scalars().first()

        if open_row is not None:
            self.session.execute(
                update(P22FinancialFact)
                .where(P22FinancialFact.fact_id == open_row.fact_id)
                .values(valid_to=new_valid_from)
            )

        new_row = P22FinancialFact(
            company_id=company_id,
            metric=metric,
            value=value,
            unit=unit,
            period_end=period_end,
            valid_from=new_valid_from,
            valid_to=None,
            known_from=known_from,
            source_id=source_id,
            source_url=source_url,
        )
        self.session.add(new_row)
        self.session.flush()
        return new_row.fact_id

    def collapse_repeated_facts(self, *, metric: str, source_id: str) -> int:
        """
        Merge back-to-back rows from one source that repeat the previous row's value: the first row of
        each run keeps its `known_from` and takes the last row's `valid_to`; the repeats are deleted.
        Only contiguous rows (`valid_to` of one = `valid_from` of the next) are merged. A repeat adds no
        information, since the value was already known from the first row, so as-of reads are unchanged.

        Returns:
            The number of rows deleted.
        """
        rows = self.session.execute(
            select(P22FinancialFact)
            .where(P22FinancialFact.metric == metric, P22FinancialFact.source_id == source_id)
            .order_by(P22FinancialFact.company_id, P22FinancialFact.valid_from, P22FinancialFact.fact_id)
        ).scalars().all()
        deleted = 0
        keeper: Optional[P22FinancialFact] = None
        for row in rows:
            if (keeper is not None and keeper.company_id == row.company_id and keeper.value == row.value
                    and keeper.valid_to is not None and keeper.valid_to == row.valid_from):
                keeper.valid_to = row.valid_to
                self.session.delete(row)
                deleted += 1
                continue
            keeper = row
        self.session.flush()
        return deleted

    def insert_financial_fact_history(self, *, company_id: int, metric: str, facts: Sequence[Dict[str, Any]]) -> int:
        """
        Backfill facts known *before* every stored row of `(company_id, metric)` as closed history rows.

        `upsert_financial_fact_bitemporal` assumes writes arrive in time order: writing a 2016 fact
        after a 2026 one would close the 2026 open row. A history backfill instead inserts only the
        facts whose `known_from` precedes the earliest stored row, chaining each row's `valid_to` to the
        next row's `valid_from` (the last one's to the earliest stored row's, or left open when none is
        stored). Stored rows are never touched, so a rerun inserts nothing.

        Args:
            company_id: The company.
            metric: The metric.
            facts: Dicts with `known_from` (tz-aware), `value`, `source_id`, and optional `valid_from`,
                `period_end`, `unit`, `source_url`. Any order.

        Returns:
            Rows inserted.
        """
        earliest = self.session.execute(
            select(P22FinancialFact)
            .where(P22FinancialFact.company_id == company_id, P22FinancialFact.metric == metric)
            .order_by(P22FinancialFact.known_from.asc())
            .limit(1)
        ).scalars().first()
        history = sorted(
            (f for f in facts if earliest is None or f["known_from"] < earliest.known_from), key=lambda f: f["known_from"]
        )
        valid_froms = [f.get("valid_from") or f["known_from"].date() for f in history]
        for i, fact in enumerate(history):
            if i + 1 < len(history):
                valid_to: Optional[date] = valid_froms[i + 1]
            else:
                valid_to = earliest.valid_from if earliest is not None else None
            self.session.add(P22FinancialFact(
                company_id=company_id,
                metric=metric,
                value=fact["value"],
                unit=fact.get("unit", "USD"),
                period_end=fact.get("period_end"),
                valid_from=valid_froms[i],
                valid_to=valid_to,
                known_from=fact["known_from"],
                source_id=fact["source_id"],
                source_url=fact.get("source_url"),
            ))
        self.session.flush()
        return len(history)

    def list_financial_fact_keys(self, company_id: int) -> Set[Tuple[str, Optional[date], datetime, Optional[float], str]]:
        """
        `(metric, period_end, known_from, value, source_id)` of every stored fact for `company_id`, so a
        normalizer that re-reads a filer's whole history each day writes only the facts it lacks.
        """
        rows = self.session.execute(
            select(P22FinancialFact.metric, P22FinancialFact.period_end, P22FinancialFact.known_from,
                   P22FinancialFact.value, P22FinancialFact.source_id)
            .where(P22FinancialFact.company_id == company_id)
        ).all()
        return {(m, pe, kf, float(v) if v is not None else None, src) for m, pe, kf, v, src in rows}

    def count_duplicate_financial_facts(self) -> Tuple[int, int]:
        """`(total rows, rows delete_duplicate_financial_facts would delete)`."""
        total, distinct = self.session.execute(text("""
            SELECT count(*), count(DISTINCT (company_id, metric, period_end, known_from, value, source_id))
            FROM p22_financial_fact
        """)).one()
        return int(total), int(total) - int(distinct)

    def delete_duplicate_financial_facts(self) -> int:
        """
        Delete rows that repeat another row's `(company_id, metric, period_end, known_from, value,
        source_id)`, keeping the newest `fact_id` of each group. Until 2026-11-09 the daily XBRL
        normalizer re-inserted every company's full history on every run; each run wrote one complete
        `valid_from`/`valid_to` chain, so keeping the newest copies keeps the last run's chain and its
        open row. As-of reads are unchanged: the copies share `known_from` and value.

        Returns:
            The number of rows deleted.
        """
        result = self.session.execute(text("""
            DELETE FROM p22_financial_fact f
            USING (
                SELECT fact_id, row_number() OVER (
                    PARTITION BY company_id, metric, period_end, known_from, value, source_id
                    ORDER BY fact_id DESC
                ) AS rn
                FROM p22_financial_fact
            ) d
            WHERE f.fact_id = d.fact_id AND d.rn > 1
        """))
        self.session.flush()
        return int(getattr(result, "rowcount", 0) or 0)

    def get_open_financial_fact(self, company_id: int, metric: str) -> Optional[Dict[str, Any]]:
        """The open row (`valid_to IS NULL`) for (company_id, metric), or `None` when there is none."""
        row = self.session.execute(
            select(P22FinancialFact).where(
                P22FinancialFact.company_id == company_id,
                P22FinancialFact.metric == metric,
                P22FinancialFact.valid_to.is_(None),
            )
        ).scalars().first()
        return None if row is None else {c.key: getattr(row, c.key) for c in P22FinancialFact.__table__.columns}

    def get_financial_facts_as_of(
        self, company_id: int, metric: str, as_of_date: date
    ) -> List[Dict[str, Any]]:
        """
        Every fact for (company_id, metric) known as of `as_of_date` — i.e.
        `known_from <= as_of_date`. Backtests must never see a fact whose
        `known_from` is after the as-of date (spec §3.1).

        The upper bound is built with an explicit `tzinfo=timezone.utc` —
        `known_from` is `TIMESTAMPTZ` and every write site stamps it
        timezone-aware UTC (`datetime.now(timezone.utc)` or
        `datetime.combine(..., tzinfo=timezone.utc)`). A naive bound here
        would be interpreted in the DB session's own timezone rather than
        UTC, silently shifting this lookahead guard by hours if that session
        timezone is ever not UTC — exactly the class of bug this guard exists
        to prevent (spec §3.1, §8.3).

        Ordered by `known_from`, then `period_end` and `fact_id`, newest first: one filing can carry
        several periods (same `known_from`), and without the tie-breakers their order, and so the
        "latest" value, was up to the database.
        """
        rows = self.session.execute(
            select(P22FinancialFact)
            .where(
                P22FinancialFact.company_id == company_id,
                P22FinancialFact.metric == metric,
                P22FinancialFact.known_from <= datetime.combine(as_of_date, datetime.max.time(), tzinfo=timezone.utc),
            )
            .order_by(P22FinancialFact.known_from.desc(), P22FinancialFact.period_end.desc(), P22FinancialFact.fact_id.desc())
        ).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22FinancialFact.__table__.columns} for r in rows]

    # ------------------------------------------------------------------
    # Asset (spec §3.2, §4.2 Block B)
    # ------------------------------------------------------------------

    def upsert_asset(
        self,
        *,
        company_id: int,
        name: str,
        therapeutic_area: str,
        modality: Optional[str] = None,
        target_protein: Optional[str] = None,
        indication: Optional[str] = None,
        is_lead: Optional[bool] = None,
    ) -> int:
        """
        Insert one `p22_asset` row. Callers (`ingest/asset_normalization.py`)
        are responsible for checking `get_asset_by_company_and_name` first —
        this method itself does not dedupe, mirroring `upsert_trial`'s
        contract of doing exactly the DB operation its name says.
        """
        row = P22Asset(
            company_id=company_id,
            name=name,
            modality=modality,
            target_protein=target_protein,
            therapeutic_area=therapeutic_area,
            indication=indication,
            is_lead=is_lead,
        )
        self.session.add(row)
        self.session.flush()
        return row.asset_id

    def get_asset_by_company_and_name(self, company_id: int, name: str) -> Optional[Dict[str, Any]]:
        row = self.session.execute(
            select(P22Asset).where(P22Asset.company_id == company_id, P22Asset.name == name)
        ).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22Asset.__table__.columns}

    # ------------------------------------------------------------------
    # Trial (spec §2.2, §3.2)
    # ------------------------------------------------------------------

    def upsert_trial(
        self,
        *,
        nct_id: str,
        phase: Optional[str] = None,
        status: Optional[str] = None,
        enrollment: Optional[int] = None,
        primary_completion_date: Optional[date] = None,
        start_date: Optional[date] = None,
        first_posted_date: Optional[date] = None,
        uses_biomarker_selection: Optional[bool] = None,
        is_randomized: Optional[bool] = None,
        has_active_comparator: Optional[bool] = None,
        primary_endpoint_text: Optional[str] = None,
        endpoint_changed_midtrial: Optional[bool] = None,
        countries: Optional[List[str]] = None,
        known_from: Optional[datetime] = None,
    ) -> None:
        """
        Upsert a trial keyed on `nct_id` (spec §3.2's `p22_trial` primary key).
        Unlike `p22_financial_fact`, this is a plain upsert, not a bitemporal
        restatement chain — CT.gov re-fetches naturally overwrite a trial's
        latest known state in place (a trial's status/enrollment/phase evolve
        over its life and there is one current record per NCT ID, not a
        history of prior states to preserve here; the actual change-over-time
        signal spec §2.2 wants lives in the separate version-history endpoint,
        not in this table's row history). Company/asset attribution is NOT a
        column here — see `replace_trial_asset_links`.
        """
        values: Dict[str, Any] = {
            "phase": phase,
            "status": status,
            "enrollment": enrollment,
            "primary_completion_date": primary_completion_date,
            "start_date": start_date,
            "first_posted_date": first_posted_date,
            "uses_biomarker_selection": uses_biomarker_selection,
            "is_randomized": is_randomized,
            "has_active_comparator": has_active_comparator,
            "primary_endpoint_text": primary_endpoint_text,
            "endpoint_changed_midtrial": endpoint_changed_midtrial,
            "countries": countries,
            "known_from": known_from,
        }
        insert_stmt = pg_insert(P22Trial).values(nct_id=nct_id, **values)
        upsert_stmt = insert_stmt.on_conflict_do_update(
            index_elements=["nct_id"],
            set_={k: insert_stmt.excluded[k] for k in values},
        )
        self.session.execute(upsert_stmt)
        self.session.flush()

    def replace_trial_asset_links(self, company_id: int, links: Sequence[Tuple[str, int]]) -> None:
        """
        Make `links` (`(nct_id, asset_id)` pairs, assets owned by `company_id`) the company's complete
        set of `p22_trial_asset` rows: every existing link to any of the company's assets is deleted
        first, so links that no longer qualify (lead-sponsor or intervention rules) disappear on the
        next run. Other companies' links to the same NCT IDs are untouched. Every `nct_id` must
        already be in `p22_trial` (call `upsert_trial` first).
        """
        company_assets = select(P22Asset.asset_id).where(P22Asset.company_id == company_id)
        self.session.execute(delete(P22TrialAsset).where(P22TrialAsset.asset_id.in_(company_assets)))
        unique_links = sorted(set(links))
        if unique_links:
            self.session.execute(
                pg_insert(P22TrialAsset)
                .values([{"nct_id": nct_id, "asset_id": asset_id} for nct_id, asset_id in unique_links])
                .on_conflict_do_nothing()
            )
        self.session.flush()

    def get_trial(self, nct_id: str) -> Optional[Dict[str, Any]]:
        row = self.session.execute(select(P22Trial).where(P22Trial.nct_id == nct_id)).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22Trial.__table__.columns}

    def count_phase3_assets_by_therapeutic_area(self, company_id: int, as_of: Optional[date] = None) -> Dict[str, int]:
        """
        Count of DISTINCT `p22_asset` rows for `company_id` with at least one linked `p22_trial`
        whose `phase` includes Phase III, grouped by the asset's `therapeutic_area` (spec §4.1
        Block A's `pipeline_gap_by_ta`: "count of own Phase III assets in that TA"). Counts assets,
        not trials — an asset with several Phase III trials for the same indication counts once,
        matching spec's breadth-not-volume framing (cf. `asset_count_ph2plus`, spec §4.2).

        `phase` is CT.gov's raw, possibly-combined vocabulary (`trial_normalization.py`:
        `"/".join(phases)`, e.g. `"PHASE2/PHASE3"`) — split on `/` and match `"PHASE3"` exactly
        rather than a substring check, so a hypothetical future `"PHASE30"`-shaped value (CT.gov
        has never used one, but nothing guarantees it never will) can't false-match.

        Only reaches trials linked in `p22_trial_asset` — lead-sponsored, single non-placebo
        intervention trials only (`ingest/trial_normalization.py`); an asset whose only trials are
        multi-intervention and therefore unlinked is invisible here, same known gap as everywhere
        else that reads `p22_asset`.

        With `as_of`, only trials public by then count (`_trial_public_by`).
        """
        stmt = (
            select(P22Asset.asset_id, P22Asset.therapeutic_area, P22Trial.phase)
            .join(P22TrialAsset, P22TrialAsset.asset_id == P22Asset.asset_id)
            .join(P22Trial, P22Trial.nct_id == P22TrialAsset.nct_id)
            .where(P22Asset.company_id == company_id)
        )
        if as_of is not None:
            stmt = stmt.where(_trial_public_by(as_of))
        rows = self.session.execute(stmt).all()

        phase3_asset_ta: Dict[int, str] = {}
        for asset_id, therapeutic_area, phase in rows:
            if phase and "PHASE3" in phase.split("/"):
                phase3_asset_ta[asset_id] = therapeutic_area

        counts: Dict[str, int] = {}
        for therapeutic_area in phase3_asset_ta.values():
            counts[therapeutic_area] = counts.get(therapeutic_area, 0) + 1
        return counts

    def get_trials_for_company(self, company_id: int, as_of: Optional[date] = None) -> List[Dict[str, Any]]:
        """
        Every `p22_trial` row linked (via `p22_trial_asset`) to any `p22_asset` owned by
        `company_id` — the shared input for Block B's `phase_max`/`asset_count_ph2plus`/
        `catalyst_window`/`lead_asset_poa` (spec §4.2), all of which need the company's whole
        trial portfolio at once rather than one row at a time. Kept as one query + pure Python
        aggregation in `features/block_b.py`, rather than several narrower COUNT/MAX queries —
        same "dumb repo, smart feature module" split as `get_patent_expiries_for_acquirer`.

        Same coverage gap as `count_phase3_assets_by_therapeutic_area`: only reaches
        lead-sponsored, single-intervention-trial-linked assets (`docs/Tasks.md` item 8).

        With `as_of`, only trials public by then are returned (`_trial_public_by`). The other
        columns are still the trial's current state (phase rarely changes; `primary_completion_date`
        is the latest one, actual once the trial is done).

        Returns:
            `[{"nct_id", "asset_id", "asset_name", "therapeutic_area", "phase", "primary_completion_date", "status"}, ...]`.
        """
        stmt = (
            select(
                P22Trial.nct_id,
                P22TrialAsset.asset_id,
                P22Asset.name.label("asset_name"),
                P22Asset.therapeutic_area,
                P22Trial.phase,
                P22Trial.primary_completion_date,
                P22Trial.status,
            )
            .join(P22TrialAsset, P22TrialAsset.nct_id == P22Trial.nct_id)
            .join(P22Asset, P22Asset.asset_id == P22TrialAsset.asset_id)
            .where(P22Asset.company_id == company_id)
        )
        if as_of is not None:
            stmt = stmt.where(_trial_public_by(as_of))
        rows = self.session.execute(stmt).all()
        return [
            {
                "nct_id": r.nct_id,
                "asset_id": r.asset_id,
                "asset_name": r.asset_name,
                "therapeutic_area": r.therapeutic_area,
                "phase": r.phase,
                "primary_completion_date": r.primary_completion_date,
                "status": r.status,
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Patent expiry — acquirer side (spec §2.3, §4.1 Block A)
    # ------------------------------------------------------------------

    def upsert_patent_expiry(
        self,
        *,
        acquirer_id: int,
        application_no: str,
        loe_date: date,
        source: str,
        product_name: Optional[str] = None,
        therapeutic_area: Optional[str] = None,
        ttm_revenue_usd: Optional[float] = None,
        exclusivity_type: Optional[str] = None,
    ) -> int:
        """
        Insert one patent/exclusivity expiry row, idempotently. There's no
        natural DB-level unique key here — the spec's own §3.2 SQL sketch
        gives `patent_expiry` a bare serial primary key — so idempotency is
        enforced at the application level on `(acquirer_id, application_no,
        loe_date, source)`: re-processing the same landed Orange Book
        snapshot (e.g. a re-run before the next quarterly refresh) must not
        keep inserting duplicate rows. A patent's expiry date, once filed,
        doesn't change, so "already have this row" is treated as a true
        no-op, not a candidate for update.

        Returns:
            The (new or pre-existing) `patent_expiry_id`.
        """
        existing = self.session.execute(
            select(P22PatentExpiry.patent_expiry_id).where(
                P22PatentExpiry.acquirer_id == acquirer_id,
                P22PatentExpiry.application_no == application_no,
                P22PatentExpiry.loe_date == loe_date,
                P22PatentExpiry.source == source,
            )
        ).scalars().first()
        if existing is not None:
            return existing

        row = P22PatentExpiry(
            acquirer_id=acquirer_id,
            product_name=product_name,
            application_no=application_no,
            therapeutic_area=therapeutic_area,
            loe_date=loe_date,
            ttm_revenue_usd=ttm_revenue_usd,
            exclusivity_type=exclusivity_type,
            source=source,
        )
        self.session.add(row)
        self.session.flush()
        return row.patent_expiry_id

    def get_patent_expiries_for_acquirer(self, acquirer_id: int) -> List[Dict[str, Any]]:
        rows = self.session.execute(
            select(P22PatentExpiry).where(P22PatentExpiry.acquirer_id == acquirer_id)
        ).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22PatentExpiry.__table__.columns} for r in rows]

    # ------------------------------------------------------------------
    # Block G — revealed process signals (spec §2.6, §4.7)
    # ------------------------------------------------------------------

    def list_corporate_process_event_accessions(self) -> set[Tuple[int, str]]:
        """Every `(company_id, accession_no)` already in `p22_corporate_process_event` — the
        idempotency key of `upsert_corporate_process_event`, for skipping known 8-Ks before a fetch."""
        rows = self.session.execute(
            select(P22CorporateProcessEvent.company_id, P22CorporateProcessEvent.accession_no)
            .where(P22CorporateProcessEvent.accession_no.is_not(None))
        ).all()
        return {(company_id, accession_no) for company_id, accession_no in rows if accession_no is not None}

    def upsert_corporate_process_event(
        self,
        *,
        company_id: int,
        event_date: date,
        state: str,
        scope: Optional[str] = None,
        strength: Optional[str] = None,
        advisor_name: Optional[str] = None,
        accession_no: Optional[str] = None,
        matched_phrase: Optional[str] = None,
        is_verified: bool = False,
        known_from: Optional[datetime] = None,
        source_url: Optional[str] = None,
    ) -> int:
        """
        Insert one strategic-alternatives candidate (spec §2.6.1), idempotently on
        `(company_id, accession_no)` — `ingest/process_events.py` re-scans the SAME 8-K index
        entries every day the ingest window overlaps (it doesn't track a high-water mark), and a
        single 8-K should only ever produce one candidate event, not one per re-scan. Written with
        `is_verified = FALSE` by default (spec §4.7's verification gate) — visible in the review
        queue and dossier as "pending verification" immediately, per spec, not created only once a
        human confirms it (contrast `P22CompanyAlias`'s fuzzy-match flow, where confirm CREATES the
        row — Block G's candidates are pre-created so they're visible before review, matching
        spec's own "visible... as pending verification" framing).

        Returns:
            The (new or pre-existing) `event_id`.
        """
        if accession_no is not None:
            existing = self.session.execute(
                select(P22CorporateProcessEvent.event_id).where(
                    P22CorporateProcessEvent.company_id == company_id,
                    P22CorporateProcessEvent.accession_no == accession_no,
                )
            ).scalars().first()
            if existing is not None:
                return existing

        row = P22CorporateProcessEvent(
            company_id=company_id,
            event_date=event_date,
            state=state,
            scope=scope,
            strength=strength,
            advisor_name=advisor_name,
            accession_no=accession_no,
            matched_phrase=matched_phrase,
            is_verified=is_verified,
            known_from=known_from,
            source_url=source_url,
        )
        self.session.add(row)
        self.session.flush()
        return row.event_id

    def set_process_event_verified(self, event_id: int, *, is_verified: bool, scope: Optional[str] = None) -> None:
        """Flip a `p22_corporate_process_event` row's verification gate (spec §4.7) — the
        confirm/reject dispatch's job (`ingest/review_queue.py`), not the ingest's. `scope`, when
        given, replaces the ingest's 'unclear' with the reviewer's reading of the 8-K."""
        values: Dict[str, Any] = {"is_verified": is_verified}
        if scope is not None:
            values["scope"] = scope
        self.session.execute(
            update(P22CorporateProcessEvent)
            .where(P22CorporateProcessEvent.event_id == event_id)
            .values(**values)
        )
        self.session.flush()

    def get_verified_process_events(self, company_id: int, as_of: date) -> List[Dict[str, Any]]:
        """Every `is_verified = TRUE` process event for `company_id` KNOWN as of `as_of`, most
        recent event first — the ONLY rows `features/block_g.py` may read (spec §4.7's
        verification gate). Also lookahead-gated on `known_from <= as_of`: spec §4.7 calls Block G
        "the most likely place in the system for a subtle lookahead leak" — a backtest snapshot
        taken on `as_of` must not see a process event first written to this table after `as_of`,
        even if the event's own `event_date` (the 8-K's filing date) is earlier."""
        as_of_end = datetime.combine(as_of, datetime.max.time(), tzinfo=timezone.utc)
        rows = self.session.execute(
            select(P22CorporateProcessEvent)
            .where(
                P22CorporateProcessEvent.company_id == company_id,
                P22CorporateProcessEvent.is_verified.is_(True),
                P22CorporateProcessEvent.known_from.is_not(None),
                P22CorporateProcessEvent.known_from <= as_of_end,
            )
            .order_by(P22CorporateProcessEvent.event_date.desc())
        ).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22CorporateProcessEvent.__table__.columns} for r in rows]

    def upsert_activist_position(
        self,
        *,
        company_id: int,
        filer_cik: str,
        form_type: str,
        filed_date: date,
        filer_name: Optional[str] = None,
        filer_type: Optional[str] = None,
        pct_of_class: Optional[float] = None,
        stated_intent: Optional[str] = None,
        amendment_seq: Optional[int] = None,
        known_from: Optional[datetime] = None,
        source_url: Optional[str] = None,
    ) -> int:
        """
        Insert one Schedule 13D/G position, idempotently on `(company_id, filer_cik, form_type,
        filed_date)` — spec's own §3.2 schema gives this table no natural unique key (same gap as
        `p22_patent_expiry`), and `ingest/activist_positions.py` may re-scan an overlapping date
        window on consecutive daily runs. One filer files at most one of a given form type for a
        given company on a given date, so this tuple is a safe idempotency key.

        Returns:
            The (new or pre-existing) `position_id`.
        """
        existing = self.session.execute(
            select(P22ActivistPosition.position_id).where(
                P22ActivistPosition.company_id == company_id,
                P22ActivistPosition.filer_cik == filer_cik,
                P22ActivistPosition.form_type == form_type,
                P22ActivistPosition.filed_date == filed_date,
            )
        ).scalars().first()
        if existing is not None:
            return existing

        row = P22ActivistPosition(
            company_id=company_id,
            filer_cik=filer_cik,
            filer_name=filer_name,
            filer_type=filer_type,
            form_type=form_type,
            pct_of_class=pct_of_class,
            stated_intent=stated_intent,
            amendment_seq=amendment_seq,
            filed_date=filed_date,
            known_from=known_from,
            source_url=source_url,
        )
        self.session.add(row)
        self.session.flush()
        return row.position_id

    def list_activist_position_source_urls(self, filed_from: date) -> set[str]:
        """`source_url` of every position filed on or after `filed_from` — lets the daily 13D/G job re-scan an
        overlapping window without re-fetching, or re-announcing, filings it already stored."""
        rows = self.session.execute(
            select(P22ActivistPosition.source_url)
            .where(P22ActivistPosition.filed_date >= filed_from, P22ActivistPosition.source_url.is_not(None))
        ).scalars().all()
        return {url for url in rows if url is not None}

    def list_activist_position_filer_types(self) -> List[Tuple[str, Optional[str]]]:
        """Distinct `(filer_cik, filer_type)` pairs in `p22_activist_position`, for reclassification."""
        rows = self.session.execute(
            select(P22ActivistPosition.filer_cik, P22ActivistPosition.filer_type).distinct()
        ).all()
        return [(r[0], r[1]) for r in rows]

    def set_activist_position_filer_type(self, filer_cik: str, filer_type: Optional[str]) -> int:
        """Set `filer_type` on every position filed by `filer_cik`. Returns the number of rows updated."""
        result = self.session.execute(
            update(P22ActivistPosition)
            .where(P22ActivistPosition.filer_cik == filer_cik)
            .values(filer_type=filer_type)
        )
        self.session.flush()
        return int(getattr(result, "rowcount", 0) or 0)

    def list_activist_positions_missing_pct(self) -> List[Tuple[int, Optional[str]]]:
        """`(position_id, source_url)` for every `p22_activist_position` row with `pct_of_class` NULL."""
        rows = self.session.execute(
            select(P22ActivistPosition.position_id, P22ActivistPosition.source_url)
            .where(P22ActivistPosition.pct_of_class.is_(None))
            .order_by(P22ActivistPosition.position_id)
        ).all()
        return [(r[0], r[1]) for r in rows]

    def set_activist_position_pct(self, position_ids: Sequence[int], pct_of_class: float) -> int:
        """Set `pct_of_class` on the given positions. Returns the number of rows updated."""
        if not position_ids:
            return 0
        result = self.session.execute(
            update(P22ActivistPosition)
            .where(P22ActivistPosition.position_id.in_(list(position_ids)))
            .values(pct_of_class=pct_of_class)
        )
        self.session.flush()
        return int(getattr(result, "rowcount", 0) or 0)

    def get_verified_activist_positions(self, company_id: int, as_of: date) -> List[Dict[str, Any]]:
        """Every `p22_activist_position` row for `company_id` KNOWN as of `as_of`. No
        `is_verified` column exists on this table (spec §3.2's own schema has none; unlike process
        events and partnership structures, a 13D/G filing IS the verification — it's a real SEC
        filing, not a keyword candidate) — but the `known_from <= as_of` lookahead gate still
        applies (spec §4.7's bitemporal caution: "known_from is the filing date... using the
        crossing date would leak," which is exactly what a missing gate here would risk). Kept as
        a separate method (not folded into a generic getter) so `features/block_g.py` never has to
        know which Block G table does or doesn't gate on a verification flag."""
        as_of_end = datetime.combine(as_of, datetime.max.time(), tzinfo=timezone.utc)
        rows = self.session.execute(
            select(P22ActivistPosition)
            .where(
                P22ActivistPosition.company_id == company_id,
                P22ActivistPosition.known_from.is_not(None),
                P22ActivistPosition.known_from <= as_of_end,
            )
            .order_by(P22ActivistPosition.filed_date.desc())
        ).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22ActivistPosition.__table__.columns} for r in rows]

    def get_verified_partnership_structures(self, company_id: int, as_of: date) -> List[Dict[str, Any]]:
        """Every `is_verified = TRUE` partnership structure for `company_id` KNOWN as of `as_of`
        (spec §4.7's verification gate — `entry_method = 'keyword_detected'` rows start unverified
        same as process events; `entry_method = 'manual'` rows are written verified at entry time
        by the human doing the entry, per spec §2.6.3's manual-queue design). Lookahead-gated the
        same way as the other two Block G reads above."""
        as_of_end = datetime.combine(as_of, datetime.max.time(), tzinfo=timezone.utc)
        rows = self.session.execute(
            select(P22PartnershipStructure)
            .where(
                P22PartnershipStructure.company_id == company_id,
                P22PartnershipStructure.is_verified.is_(True),
                P22PartnershipStructure.known_from.is_not(None),
                P22PartnershipStructure.known_from <= as_of_end,
            )
        ).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22PartnershipStructure.__table__.columns} for r in rows]

    # ------------------------------------------------------------------
    # Review queue (spec §3.4)
    # ------------------------------------------------------------------

    def add_review_item(
        self,
        *,
        item_type: str,
        payload: Dict[str, Any],
        evidence_url: Optional[str] = None,
        priority: int = 0,
    ) -> int:
        row = P22ReviewItem(
            item_type=item_type,
            payload=payload,
            evidence_url=evidence_url,
            priority=priority,
            status="pending",
        )
        self.session.add(row)
        self.session.flush()
        return row.item_id

    def get_pending_review_items(self, item_type: Optional[str] = None) -> List[Dict[str, Any]]:
        stmt = select(P22ReviewItem).where(P22ReviewItem.status == "pending")
        if item_type:
            stmt = stmt.where(P22ReviewItem.item_type == item_type)
        stmt = stmt.order_by(P22ReviewItem.priority.desc(), P22ReviewItem.item_id.asc())
        rows = self.session.execute(stmt).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22ReviewItem.__table__.columns} for r in rows]

    def get_review_items(self, item_type: str, statuses: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Review items of one `item_type` in any status (or only `statuses`), oldest first — for dedup
        against items a human already resolved, which `get_pending_review_items` cannot see."""
        stmt = select(P22ReviewItem).where(P22ReviewItem.item_type == item_type)
        if statuses:
            stmt = stmt.where(P22ReviewItem.status.in_(statuses))
        rows = self.session.execute(stmt.order_by(P22ReviewItem.item_id.asc())).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22ReviewItem.__table__.columns} for r in rows]

    def get_review_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        row = self.session.execute(select(P22ReviewItem).where(P22ReviewItem.item_id == item_id)).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22ReviewItem.__table__.columns}

    def resolve_review_item(
        self,
        *,
        item_id: int,
        status: str,
        reviewed_by: str,
        note: Optional[str] = None,
    ) -> None:
        """
        Mark a review item confirmed/rejected/needs_info. `reviewed_at` is the
        actual review time (this is a plain audit timestamp, not a bitemporal
        fact-validity one) — the underlying-data timestamp that matters for
        any downstream write lives in `payload['known_from']` and is the
        caller's job to apply, not this method's (spec §3.4).
        """
        self.session.execute(
            update(P22ReviewItem)
            .where(P22ReviewItem.item_id == item_id)
            .values(status=status, reviewed_by=reviewed_by, reviewed_at=datetime.now(timezone.utc), note=note)
        )
        self.session.flush()

    # ------------------------------------------------------------------
    # Deal labels (spec §2.5) — written only by hand-verification (cli/deal_entry_cli.py)
    # ------------------------------------------------------------------

    def insert_deal(self, **fields: Any) -> int:
        """Insert one hand-verified `p22_deal` row; `fields` are column names. Returns `deal_id`."""
        row = P22Deal(**fields)
        self.session.add(row)
        self.session.flush()
        return row.deal_id

    def get_deal(self, deal_id: int) -> Optional[Dict[str, Any]]:
        row = self.session.execute(select(P22Deal).where(P22Deal.deal_id == deal_id)).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22Deal.__table__.columns}

    def update_deal(self, deal_id: int, **fields: Any) -> None:
        """Overwrite columns of one `p22_deal` row (hand amendment via `deal_entry_cli amend`)."""
        self.session.execute(update(P22Deal).where(P22Deal.deal_id == deal_id).values(**fields))
        self.session.flush()

    def find_deal_by_review_item(self, review_item_id: int) -> Optional[Dict[str, Any]]:
        """The deal entered from review item `review_item_id`, if any."""
        row = self.session.execute(select(P22Deal).where(P22Deal.review_item_id == review_item_id)).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22Deal.__table__.columns}

    def find_deal(self, target_id: int, announcement_date: date) -> Optional[Dict[str, Any]]:
        """The deal already entered for `(target_id, announcement_date)`, if any (unique per migration 011)."""
        row = self.session.execute(
            select(P22Deal).where(P22Deal.target_id == target_id, P22Deal.announcement_date == announcement_date)
        ).scalars().first()
        if row is None:
            return None
        return {c.key: getattr(row, c.key) for c in P22Deal.__table__.columns}

    def list_deals(self, target_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """Every deal (or one target's), ordered by announcement date."""
        stmt = select(P22Deal)
        if target_id is not None:
            stmt = stmt.where(P22Deal.target_id == target_id)
        rows = self.session.execute(stmt.order_by(P22Deal.announcement_date, P22Deal.deal_id)).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22Deal.__table__.columns} for r in rows]

    def get_corporate_actions_between(self, company_id: int, start: date, end: date) -> List[Dict[str, Any]]:
        """Corporate actions with `start <= ex_date <= end`, oldest first. Not lookahead-gated: used for
        deal-label review heuristics (a reverse split before announcement), not for features."""
        rows = self.session.execute(
            select(P22CorporateAction.ex_date, P22CorporateAction.action_type, P22CorporateAction.ratio)
            .where(
                P22CorporateAction.company_id == company_id,
                P22CorporateAction.ex_date >= start,
                P22CorporateAction.ex_date <= end,
            )
            .order_by(P22CorporateAction.ex_date)
        ).all()
        return [
            {"ex_date": r.ex_date, "action_type": r.action_type, "ratio": float(r.ratio) if r.ratio is not None else None}
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Scoring (spec §3.2, §5) — written by scoring/score_run.py
    # ------------------------------------------------------------------

    def get_assets_for_company(self, company_id: int) -> List[Dict[str, Any]]:
        """
        Every `p22_asset` row for `company_id` that has at least one linked trial (modality/indication for
        Block D's `fit()`, spec §4.4). Assets are only ever created from trials, so an asset with no link is
        one whose trials no longer qualify (e.g. created before the 2026-11-01 lead-sponsor check for a CRO
        or licensor) and must not count as this company's program.
        """
        linked = select(P22TrialAsset.asset_id).where(P22TrialAsset.asset_id == P22Asset.asset_id).exists()
        rows = self.session.execute(select(P22Asset).where(P22Asset.company_id == company_id, linked)).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22Asset.__table__.columns} for r in rows]

    def lookahead_audit_population(self, per_category: int = 1000) -> List[Dict[str, Any]]:
        """
        Random `(company_id, known_from, category)` rows for spec §8.3's stratified lookahead audit,
        up to `per_category` each: `vendor_fact` (derived market cap and vendor price rows),
        `13d_process_event` (13D/G positions and 8-K process events) and `sec_fact` (every other
        financial fact). 13F holdings are not stored yet (Block F), so that category is absent.
        """
        queries = [
            ("vendor_fact", select(P22FinancialFact.company_id, P22FinancialFact.known_from)
             .where(P22FinancialFact.metric == "market_cap")),
            ("vendor_fact", select(P22PriceDaily.company_id, P22PriceDaily.known_from)
             .where(P22PriceDaily.known_from.is_not(None))),
            ("13d_process_event", select(P22ActivistPosition.company_id, P22ActivistPosition.known_from)
             .where(P22ActivistPosition.known_from.is_not(None))),
            ("13d_process_event", select(P22CorporateProcessEvent.company_id, P22CorporateProcessEvent.known_from)
             .where(P22CorporateProcessEvent.known_from.is_not(None))),
            ("sec_fact", select(P22FinancialFact.company_id, P22FinancialFact.known_from)
             .where(P22FinancialFact.metric != "market_cap")),
        ]
        rows: List[Dict[str, Any]] = []
        for category, stmt in queries:
            for r in self.session.execute(stmt.order_by(func.random()).limit(per_category)).all():
                rows.append({"company_id": r.company_id, "known_from": r.known_from, "category": category})
        return rows

    def create_score_run(self, *, as_of_date: date, model_version: str, config_hash: str) -> int:
        row = P22ScoreRun(as_of_date=as_of_date, model_version=model_version, config_hash=config_hash)
        self.session.add(row)
        self.session.flush()
        return row.run_id

    def insert_scores(self, run_id: int, rows: List[Dict[str, Any]]) -> int:
        """Insert one `p22_score` row per dict (column names as keys) for `run_id`. Returns the count."""
        for fields in rows:
            self.session.add(P22Score(run_id=run_id, **fields))
        self.session.flush()
        return len(rows)

    # ------------------------------------------------------------------
    # Fetch failures (spec §7.2)
    # ------------------------------------------------------------------

    def log_fetch_failure(
        self,
        *,
        source: str,
        entity: Optional[str] = None,
        url: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> int:
        row = P22FetchFailure(source=source, entity=entity, url=url, error_message=error_message)
        self.session.add(row)
        self.session.flush()
        return row.failure_id

    def get_unresolved_fetch_failures(self) -> List[Dict[str, Any]]:
        rows = self.session.execute(
            select(P22FetchFailure).where(P22FetchFailure.resolved.is_(False))
        ).scalars().all()
        return [{c.key: getattr(r, c.key) for c in P22FetchFailure.__table__.columns} for r in rows]

    # ------------------------------------------------------------------
    # Price archive and corporate actions (spec §2.0.7, added v0.6)
    # ------------------------------------------------------------------

    def upsert_price_daily(
        self,
        *,
        company_id: int,
        trade_date: date,
        vendor: str,
        open_raw: Optional[float] = None,
        high_raw: Optional[float] = None,
        low_raw: Optional[float] = None,
        close_raw: Optional[float] = None,
        volume_raw: Optional[int] = None,
        known_from: Optional[datetime] = None,
    ) -> None:
        """
        Insert one RAW daily OHLCV row. On conflict with an existing
        `(company_id, trade_date, vendor)` row, do nothing — spec §2.0.7 is
        explicit that this table is "as traded, never rewritten." If a
        vendor genuinely needs to correct a bad print, that is a manual
        decision, not something an ingest re-run should do silently.
        """
        stmt = pg_insert(P22PriceDaily).values(
            company_id=company_id,
            trade_date=trade_date,
            vendor=vendor,
            open_raw=open_raw,
            high_raw=high_raw,
            low_raw=low_raw,
            close_raw=close_raw,
            volume_raw=volume_raw,
            known_from=known_from,
        )
        stmt = stmt.on_conflict_do_nothing(index_elements=["company_id", "trade_date", "vendor"])
        self.session.execute(stmt)
        self.session.flush()

    def upsert_corporate_action(
        self,
        *,
        company_id: int,
        ex_date: date,
        action_type: str,
        source: str,
        ratio: Optional[float] = None,
        cash_amount: Optional[float] = None,
        new_ticker: Optional[str] = None,
        is_verified: bool = False,
        known_from: Optional[datetime] = None,
        source_url: Optional[str] = None,
    ) -> None:
        """
        Upsert a corporate action keyed on `(company_id, ex_date, action_type)`.
        Unlike price rows, these ARE allowed to be revised in place — e.g. an
        `is_verified` flip once an SEC-filing reconciliation confirms a
        vendor-sourced split (spec §2.0.7's sourcing precedence).
        """
        values: Dict[str, Any] = {
            "company_id": company_id,
            "ex_date": ex_date,
            "action_type": action_type,
            "ratio": ratio,
            "cash_amount": cash_amount,
            "new_ticker": new_ticker,
            "source": source,
            "is_verified": is_verified,
            "known_from": known_from,
            "source_url": source_url,
        }
        insert_stmt = pg_insert(P22CorporateAction).values(**values)
        upsert_stmt = insert_stmt.on_conflict_do_update(
            index_elements=["company_id", "ex_date", "action_type"],
            set_={k: insert_stmt.excluded[k] for k in values if k not in ("company_id", "ex_date", "action_type")},
        )
        self.session.execute(upsert_stmt)
        self.session.flush()

    def insert_price_daily_bulk(self, rows: List[Dict[str, Any]]) -> int:
        """
        Insert many RAW daily OHLCV rows (`upsert_price_daily`'s columns), skipping existing
        `(company_id, trade_date, vendor)` keys — same never-rewrite rule, batched instead of one
        statement per row (a historical backfill is millions of rows).

        One statement with the rows passed as executemany parameters, so SQLAlchemy compiles it once and
        batches the VALUES itself ("insertmanyvalues"); building `.values(rows)` per chunk instead spent
        ~0.7 s compiling every 5,000 rows. RETURNING reports only the rows actually inserted.

        Returns:
            Number of rows actually inserted.
        """
        if not rows:
            return 0
        stmt = (
            pg_insert(P22PriceDaily)
            .on_conflict_do_nothing(index_elements=["company_id", "trade_date", "vendor"])
            .returning(P22PriceDaily.trade_date)
        )
        inserted = len(self.session.execute(stmt, rows).all())
        self.session.flush()
        return inserted

    def delete_price_daily(self, company_id: int, vendor: str) -> int:
        """
        Delete one company's `p22_price_daily` rows from `vendor` — the one exception to the never-rewrite rule.

        Only for replacing a vendor history that was wrong as delivered (e.g. FMP bars already split-adjusted,
        corrected by a reviewed price-basis override), inside the same unit of work as the re-insert.

        Returns:
            Number of rows deleted.
        """
        result = self.session.execute(
            delete(P22PriceDaily).where(P22PriceDaily.company_id == company_id, P22PriceDaily.vendor == vendor)
        )
        self.session.flush()
        return int(getattr(result, "rowcount", 0) or 0)

    def get_company_ids_with_prices(self, vendor: str) -> set[int]:
        """`company_id`s that already have at least one `p22_price_daily` row from `vendor`."""
        rows = self.session.execute(
            select(P22PriceDaily.company_id).where(P22PriceDaily.vendor == vendor).distinct()
        ).scalars().all()
        return set(rows)

    def get_corporate_action_keys(self, company_id: int) -> set[tuple[date, str]]:
        """`(ex_date, action_type)` of every `p22_corporate_action` row the company has."""
        rows = self.session.execute(
            select(P22CorporateAction.ex_date, P22CorporateAction.action_type).where(
                P22CorporateAction.company_id == company_id
            )
        ).all()
        return {(row.ex_date, row.action_type) for row in rows}

    def get_splits_as_of(self, company_id: int, as_of: date) -> List[Dict[str, Any]]:
        """
        Every split/reverse split for `company_id` known on or before `as_of`, oldest first.

        Same lookahead guard as `get_latest_raw_close_as_of`: a NULL `known_from` counts as "not yet
        known". Rows without a ratio are skipped, since they cannot rescale anything.

        Returns:
            `[{"ex_date": date, "ratio": float}, ...]` — ratio 4.0 for a 4:1 forward split, 0.05 for 1:20 reverse.
        """
        as_of_end = datetime.combine(as_of, datetime.max.time(), tzinfo=timezone.utc)
        rows = self.session.execute(
            select(P22CorporateAction.ex_date, P22CorporateAction.ratio)
            .where(
                P22CorporateAction.company_id == company_id,
                P22CorporateAction.action_type.in_(("split", "reverse_split")),
                P22CorporateAction.ratio.is_not(None),
                P22CorporateAction.known_from.is_not(None),
                P22CorporateAction.known_from <= as_of_end,
            )
            .order_by(P22CorporateAction.ex_date)
        ).all()
        return [{"ex_date": row.ex_date, "ratio": float(row.ratio)} for row in rows]

    def get_raw_close(
        self, company_id: int, trade_date: date, vendor: Optional[str] = None
    ) -> Optional[float]:
        """Raw close for one `(company_id, trade_date)`, optionally pinned to one vendor."""
        stmt = select(P22PriceDaily.close_raw).where(
            P22PriceDaily.company_id == company_id,
            P22PriceDaily.trade_date == trade_date,
        )
        if vendor is not None:
            stmt = stmt.where(P22PriceDaily.vendor == vendor)
        row = self.session.execute(stmt.limit(1)).scalars().first()
        return float(row) if row is not None else None

    def get_latest_raw_close_as_of(
        self, company_id: int, as_of: date, vendor: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        The most recent RAW (unadjusted) close on or before `as_of`, known on or
        before `as_of` — i.e. the closest thing to "the price this company was
        actually trading at, as seen by an observer standing on `as_of`."

        Deliberately RAW, not `get_adjusted_close`: `ingest/market_cap.py` pairs
        this with `shares_outstanding` (also an as-filed, unadjusted figure) to
        derive `market_cap`, and `ingest/price_archive.py`'s module docstring
        explains why that pairing must stay raw-on-raw — a retro-adjusted price
        times an as-filed share count is wrong by exactly the split factor.

        Args:
            company_id: The company to look up.
            as_of: Both the upper bound on `trade_date` and on `known_from` —
                a price row is only visible if it was both for a trading day
                on or before `as_of` AND already landed by `as_of` (spec §3.1's
                lookahead guard, same discipline as `get_financial_facts_as_of`).
            vendor: Optionally pin to one vendor; otherwise the most recent
                qualifying row from any vendor.

        Returns:
            `{"trade_date": date, "close_raw": float, "vendor": str}`, or
            `None` if no qualifying row exists.
        """
        as_of_end = datetime.combine(as_of, datetime.max.time(), tzinfo=timezone.utc)
        stmt = select(P22PriceDaily).where(
            P22PriceDaily.company_id == company_id,
            P22PriceDaily.trade_date <= as_of,
            P22PriceDaily.close_raw.is_not(None),
            # A NULL known_from means we don't actually know when this row was
            # learned — treated as "not yet known" (excluded), not "always
            # visible", mirroring get_adjusted_close's known_from_date=date.max
            # convention for corporate actions with the same gap.
            P22PriceDaily.known_from.is_not(None),
            P22PriceDaily.known_from <= as_of_end,
        )
        if vendor is not None:
            stmt = stmt.where(P22PriceDaily.vendor == vendor)
        stmt = stmt.order_by(P22PriceDaily.trade_date.desc()).limit(1)
        row = self.session.execute(stmt).scalars().first()
        if row is None or row.close_raw is None:
            return None
        return {"trade_date": row.trade_date, "close_raw": float(row.close_raw), "vendor": row.vendor}

    def get_raw_close_series(self, company_id: int) -> List[Dict[str, Any]]:
        """
        Every RAW close for `company_id`, oldest first, one per trading day.

        For the portfolio backtest (`backtest/holding_returns.py`), which needs each company's whole
        series and filters on `known_from` itself. Rows with a NULL close or `known_from` are left out,
        as in `get_latest_raw_close_as_of`; when two vendors have the same day, the first by vendor
        name is kept.

        Returns:
            `[{"trade_date": date, "close_raw": float, "known_from": datetime}, ...]`.
        """
        rows = self.session.execute(
            select(P22PriceDaily.trade_date, P22PriceDaily.close_raw, P22PriceDaily.known_from)
            .where(
                P22PriceDaily.company_id == company_id,
                P22PriceDaily.close_raw.is_not(None),
                P22PriceDaily.known_from.is_not(None),
            )
            .order_by(P22PriceDaily.trade_date, P22PriceDaily.vendor)
        ).all()
        out: List[Dict[str, Any]] = []
        for row in rows:
            if out and out[-1]["trade_date"] == row.trade_date:
                continue
            out.append({"trade_date": row.trade_date, "close_raw": float(row.close_raw), "known_from": row.known_from})
        return out

    def get_adjusted_close(
        self,
        company_id: int,
        trade_date: date,
        as_of: date,
        vendor: Optional[str] = None,
    ) -> Optional[float]:
        """
        Split-adjusted close for `(company_id, trade_date)` as of `as_of`
        (spec §2.0.7). Combines the raw price lookup with every corporate
        action for the company; `ingest/price_archive.adjusted_close` applies
        the `known_from <= as_of` lookahead guard and the split-factor math.
        `None` if no raw price is on file — never a synthetic zero.
        """
        from src.ml.pipeline.p22_biotech_ma.ingest.price_archive import (
            CorporateActionRatio,
            adjusted_close,
        )

        raw_close = self.get_raw_close(company_id, trade_date, vendor=vendor)
        if raw_close is None:
            return None

        action_rows = self.session.execute(
            select(P22CorporateAction).where(P22CorporateAction.company_id == company_id)
        ).scalars().all()
        actions = [
            CorporateActionRatio(
                ex_date=a.ex_date,
                action_type=a.action_type,
                ratio=float(a.ratio) if a.ratio is not None else None,
                # A missing known_from means we don't actually know when the
                # pipeline learned this fact — treat it as "not yet known"
                # (date.max) rather than defaulting to ex_date, which would
                # optimistically assume same-day knowledge and risk exactly
                # the lookahead leak this table exists to prevent.
                known_from_date=a.known_from.date() if a.known_from is not None else date.max,
            )
            for a in action_rows
        ]
        return adjusted_close(raw_close, actions, trade_date, as_of)
