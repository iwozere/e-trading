# Tasks

## Implementation Status

### ✅ COMPLETED FEATURES

- [x] Database migration `002_kestrel_schema.py` — all 12 k20_* tables
- [x] Universe loader treats an all-empty `Fundamentals` (Yahoo 429) as a failure (2026-10-27) — pass 2 retry now runs, and tickers that still fail keep their stored balance-sheet columns instead of being nulled
- [x] `src.data.db.models.model_kestrel` — ORM models (in shared data layer, git-tracked)
- [x] `src.data.db.repos.repo_kestrel` — Session-based KestrelRepo class
- [x] `src.data.db.services.kestrel_service` — KestrelService(BaseDBService) with @with_uow
- [x] All P20 modules migrated to `KestrelService` — no direct session_scope() usage
- [x] `config.py` — All tuning constants
- [x] `ingest/universe_loader.py` — Nasdaq CSV → fundamentals → k20_universe
- [x] `ingest/eod_ingest.py` — EOD OHLCV + technicals → k20_signals
- [x] `ingest/filings_ingest.py` — Form 4, 8-K, 13D/G → k20_signals + llm_queue
- [x] `ingest/calendar_sync.py` — Catalyst T-10/T-3 alert countdown
- [x] `calendar_sync` retires rows each run (2026-11-07): past events → `passed`; Finnhub earnings dates that moved
  → old row `cancelled` (natural key includes `event_date`, so moves left stale "upcoming" duplicates — 380/863
  rows were past-dated, 165 tickers had several earnings rows). Repo: `mark_past_catalysts_passed`,
  `cancel_superseded_catalysts`.
- [x] Finnhub pacing shared in `ingest/finnhub_client.py` (1.1 s between calls, one retry after a 429): catalyst sync
  fired ~7 calls/s against the 60/min free tier, so most tickers silently got no earnings dates (upserts 34-227 per
  run). Failed fetches are now counted (`finnhub_fetch_failures`) and never treated as "no earnings". Job timeout 900 s.
- [x] `sentiment/alias_builder.py` — Company alias table + legal-name normalization
- [x] `sentiment/gdelt_processor.py` — GKG z-score pipeline with fuzzy matching
- [x] `sentiment/social_poll.py` — StockTwits/Reddit/ApeWisdom with rate limiting
  - 2026-10-14 fixes: StockTwits had failed for every ticker (Cloudflare 403 on the bare `Mozilla/5.0` UA, swallowed at DEBUG) and, when it worked, stored the page size (30) instead of a daily volume; ApeWisdom read only page 1 and never wrote zero days, biasing its z-score history; `xxx` placeholder Reddit creds caused a daily 401 warning. Now: curl_cffi Chrome impersonation (a browser UA alone still got 403 on the Pi), 24h volume estimate, block/429 circuit breaker, 600s StockTwits budget with date-rotated order, full ApeWisdom table with zero-fill, placeholder creds treated as unset
  - `wiki_article_resolver` 2026-10-14: `{{New York Stock Exchange|…}}` alias (UI), ambiguous Wikidata tickers settled by a current infobox listing (SE), foreign-only `traded_as` no longer a contradiction (NVO → Novo (company)); `_RESOLVER_VERSION` re-resolves cached misses after rule changes
- [x] `sentiment/wiki_pageviews_poll.py` — Wikipedia pageviews (replaced `trends_poll.py`/pytrends 2026-10-14: pytrends was never installed in prod, so it wrote 0 rows while sleeping 30–60s per batch until the grown watchlist hit the 1800s timeout)
- [x] `sentiment/av_budgeted.py` — AlphaVantage priority queue with daily quota
- [x] `sentiment/sentiment_aggregator.py` — §7.6 crowding score
- [x] `screening/sleeve_a.py` — Hard filters + interim scoring (§4.2.1)
- [x] `screening/sleeve_b.py` — FDA run-up + activist screen
- [x] `screening/sleeve_c.py` — RS rank + regime filter + crowding overlay
- [x] `llm/prompts.py` — All prompt constants
- [x] `llm/client.py` — Budget-aware Anthropic client with caching
- [x] `llm/classifier_8k.py` — 8-K thesis impact classifier
- [x] `llm/dossier.py` — Candidate dossier generator
- [x] `llm/risk_diff.py` — 10-K/Q risk factor change detector
- [x] `risk/risk_checker.py` — Intraday stop/target/loss monitor
- [x] `pos/pos_commands.py` — /pos Telegram command parser
- [x] `reporting/daily_digest.py` — 07:30 digest builder + sender
- [x] `reporting/data_health.py` — 07:00 freshness guard
- [x] `reporting/weekly_report.py` — Sunday performance report
- [x] `jobs/register_jobs.py` — One-time job schedule registration (21 jobs)
- [x] 22 `run_*.py` scheduler entry scripts (21 scheduled + 1 manual backfill)
- [x] Test suite (16 test files, ~130 tests)
- [x] Module documentation (README, Requirements, Design, Tasks)
- [x] Sleeve B2 (spin-offs) — `screen_b2()` in sleeve_b.py; `get_past_spinoffs()` repo; B2 in run()
- [x] `llm/risk_diff.py` — wired: `run_llm_risk_diff.py` entry point + registered in jobs (Sunday 18:00 UTC)
- [x] `universe_loader.py` async batch — `_fetch_all_fundamentals()` with `asyncio.gather()` in 50-ticker batches
- [x] `gdelt_processor.py` multi-day backfill — `run_backfill(start, end)` + `run_gdelt_backfill.py`
- [x] `risk_checker.py` YAML fallback — removed; always reads k20_positions
- [x] Deploy runbook — added to README.md
- [x] Telegram bot hook example for /pos — added to README.md
- [x] Integration tests (2 test files: morning chain + /pos roundtrip)
- [x] Revisions feed ingest (gap 10.1, §4.2.1) — `ingest/revisions_ingest.py`
      populates `revisions_score` from Yahoo `eps_trend`/`upgrades_downgrades`
      (FMP until 2026-11-08) + Finnhub `recommendation` trends, registered as
      `p20_revisions_ingest` (20:30 UTC weekdays). Ships in **shadow mode**: writes signals but
      `REVISIONS_FEED_AVAILABLE` stays `False` (zero scoring impact) until
      reviewed.
- [x] Sleeve B1/B2 ingestion (gap 10.2, C12) — `ingest/pdufa_calendar_ingest.py`
      (pdufa.bio PDUFA/AdCom/readout calendar) + `ingest/spinoff_ingest.py`
      (EDGAR Form 10 quarterly-index scan), registered as
      `p20_pdufa_calendar_ingest` / `p20_spinoff_ingest` (20:52/20:53 UTC
      weekdays). `PDUFA_CALENDAR_AVAILABLE` / `SPINOFF_MONITOR_AVAILABLE` are
      `True` — see C12 for the full writeup and the LLM-confirmed-spin-off-date
      follow-up under Planned Enhancements.

### 🔄 IN PROGRESS

- [ ] **Sleeve A / Sleeve C empty-funnel diagnosis** — production logs show `Sleeve A: N tickers, 0 passed
      filters, 0 candidates` and `Sleeve C: N tickers → 0 top decile → 0 candidates` on **every single run**
      since deploy (2026-07-03 for Sleeve A, confirmed unbroken through 2026-09-04 — ~45 consecutive trading
      days, ~6,200+ tickers screened each time). Sleeve B's zeros are plausible (event-driven, naturally rare);
      A and C are compound quantitative screens, and a persistent literal 0 for two months is far more likely a
      data/filter bug than a genuinely empty universe. See **C13** for one confirmed contributing bug (SPY
      regime signal). Root cause for the rest not yet found — `run()` discarded the per-ticker fail reason
      instead of aggregating it (same class of gap as **C11**), so there was no visibility into *why*.
      Instrumented 2026-09-07: both `sleeve_a.run()` and `sleeve_c.run()` now count rejections by category
      (`rejection_breakdown` in the returned dict, logged as a warning whenever the funnel is empty). Next
      step: read tonight's `p20_screen_turnaround` / `p20_momentum_rank` logs for the dominant rejection
      reason and fix it there.
      **2026-10-13 — third Sleeve A bug fixed:** `balance_sheet_too_weak` rejected ~100% of tickers that reached
      it. `universe_loader.py` read `net_debt_ebitda`/`interest_coverage`/`revenue_yoy_growth` off
      `Fundamentals`, which has none of those fields (always None), and nothing ever wrote the `net_cash`
      signal. Now derived from Yahoo's `totalDebt`/`totalCash`/EV/`enterpriseToEbitda` (new
      `k20_universe.net_debt` column, migration 008); `interest_coverage` stays None (Yahoo has no
      EBIT/interest field). Scoring's balance-sheet component had the mirror bug (missing → full 15 pts) — fixed.
      Gross-margin and revenue-growth filters were also silently skipped (None) and are now live.

### 🚀 PLANNED ENHANCEMENTS

- [ ] Revisions feed flag flip — after reviewing shadow-mode `revisions_score`
      output for a few weeks, set `REVISIONS_FEED_AVAILABLE=True` in
      `config.py`. Verify `weekly_report.py` shows the §4.2.1 two-week
      dual-score calibration overlap before flipping.
- [ ] Recalibrate `REVISIONS_*` component weights in `config.py` once real
      shadow-mode data is available — current weights are a first-cut
      heuristic, not backtested.
- [ ] Sleeve A: EV/EBITDA relative valuation scoring when data available
- [ ] Performance attribution — realized P&L by sleeve in weekly report
- [ ] Backtester integration — validate sleeve screens against historical data
- [ ] **Sleeve B2 follow-up — LLM-confirmed spin-off distribution dates.** `ingest/spinoff_ingest.py` (built
      2026-08-27, closes the filing-detection half of gap 10.2) upserts `event_date` as the Form 10 *filing*
      date, not the true distribution date — those are frequently weeks apart and the filing itself often
      doesn't state a firm date yet. Closing that properly needs the spec's "mandatory LLM Form-10 dossier"
      (§8.1, already listed in `llm/prompts.py`'s prompt templates but currently unreachable since nothing
      ever triggers it) to read and confirm a distribution date from filing text, then update the catalyst
      row. Not built — the filing-date proxy (tagged `confidence: "estimated"`) is a working first version,
      not the final form.
- [ ] **Sleeve B1 follow-up — verify `adcom`/`clinical_readout` coverage from pdufa.bio holds up over time.**
      `ingest/pdufa_calendar_ingest.py` (built 2026-08-27) sources all three of `screen_b1()`'s `fda_types`
      values from one endpoint (`pdufa.bio/search-index.json`), which turned out to already carry `AdComm`
      and `Readout` categories alongside `PDUFA` — better than the original plan assumed (a 3rd-party
      unofficial site, not an official FDA/clinicaltrials.gov source). Spec's own "weekly manual verify"
      caution (`pipeline-specification.md:361`) still applies: spot-check a sample of upcoming B1 candidates
      against the source pages periodically, since a single unofficial site is a single point of failure for
      all three event types.

## Technical Debt

See [Code-Review-2026-07-03.md](Code-Review-2026-07-03.md) for full details.

- [x] **C2** — Crowding score (§7.6) never computed — fixed: z-scores derived in aggregator from history
- [x] **C3** — push alerts never sent — fixed: `notify.send_push()` wired into calendar_sync + risk_checker
- [x] **C4** — `get_signals(ticker, date)` arg misuse in sleeves A/C — fixed via `get_signals_for_date`
- [x] **C5** — sleeve_c regime filter treated float as dict — fixed
- [x] **C6** — sleeve_b B1 crowding check unreachable — fixed: applies to whole entry window
- [x] **C7** — `normalize_alias` left dangling punctuation — fixed
- [x] **H1** — risk_checker alert dedup — fixed: one (ticker, trigger) per day
- [x] **H4** — insider 90-day aggregation in sleeve_a — fixed
- [x] **M1** — aggregator scope reduced to watchlist ∪ positions — fixed
- [x] **H2** — Reddit polling — fixed: app-only OAuth via donotshare REDDIT_API_KEY/SECRET/USER_AGENT
- [x] **H3** — 13D/G matching — fixed: accession grouping + CIK→ticker + curated activists.json (Sleeve B3 live)
- [x] **H1b** — risk_checker intraday prices — fixed: yfinance delayed quote with EOD-close fallback
- [x] **M3** — data_health staleness — fixed: checks full STALENESS_DAYS window, not just yesterday
- [ ] **M2** — eod_ingest per-ticker fallback speed — monitor first production run
- [x] **C8** — Daily digest type conversion crash — fixed: reads float directly
- [x] **C9** — 8-K classifier key mismatch skips — fixed: uses accession_number and constructs URL
- [x] **C10** — Risk factor diff HTML index fetch — fixed: gets primaryDocument text
- [x] **H5** — Watchlist candidate drawdown fallback — fixed: calls get_latest_signal()
- [x] **L1** — LLM client cost fallback test failure — fixed
- [x] **C11** — Sleeve C (`screening/sleeve_c.py`) read `adv_20d` only from the `k20_universe` row, which
      `universe_loader.py` never populates — the field is only ever written as a daily `k20_signals` row by
      `eod_ingest.py`. Every ticker was rejected by the liquidity filter before RS was ever computed, so
      `p20_momentum_rank` silently produced zero candidates on every trading day from at least 2026-08-10
      through 2026-08-25 (confirmed via production logs). Fixed by falling back to the signals dict, matching
      the pattern `sleeve_a.py`'s `_passes_hard_filters` already used; added `test_run_falls_back_to_signal_adv_20d`
      / `test_run_rejects_when_adv_20d_missing_everywhere` as regression guards (found 2026-08-26 solution-architect
      review — `run()` had no test coverage at all before this, only the pure helpers did, which is how it went
      unnoticed).
- [x] **C13** — `daily_digest.py`'s regime line (`_build_regime_line`) and `sleeve_c.py`'s
      `_regime_allows_new_entry()` both read `get_latest_signal("SPY", "price_vs_200dma")`, but SPY is an ETF
      and P20 explicitly excludes ETFs from its stock universe (`k20_universe`) — so SPY never appears in
      `get_active_tickers()` and is never picked up by `eod_ingest.py`'s per-ticker loop. The signal was never
      populated. `sleeve_c.py` happens to fail *open* on `None` (defensive by design), but `daily_digest.py`
      treated `None` as "SPY below 200DMA" and permanently reported `RISK-OFF` regardless of the real market —
      confirmed via production logs: every single daily digest since 2026-07-03 says `RISK-OFF`, including
      alongside VIX readings of 14–16 (a calm-market reading, not risk-off). Fixed 2026-09-07:
      - `ingest/eod_ingest.py` — new `_ingest_spy_signal()`, called from `run()` alongside the existing VIX
        ingestion, fetches SPY OHLCV directly (bypassing the universe) and reuses `_compute_signals_for_ticker`
        so SPY gets the same `price_vs_200dma`/`sma_200`/etc. rows as any other ticker.
      - `reporting/daily_digest.py` — `_build_regime_line()` now reports `Regime: UNKNOWN (no SPY signal yet)`
        when the signal is still missing, instead of asserting a false `RISK-OFF`.
      - Regression tests added in `test_eod_ingest.py` (`test_ingest_spy_signal_*`, `test_run_includes_spy_signal`)
        and `test_daily_digest.py` (`test_build_digest_regime_*`).
- [x] **C12** — Sleeve B1 (`screening/sleeve_b.py`'s `screen_b1()`) and B2 (`screen_b2()` / `get_past_spinoffs()`)
      filtered `k20_catalysts` for event types (`pdufa`/`adcom`/`fda_readout`/`clinical_readout`, `spinoff`)
      that nothing in the codebase ever wrote — `ingest/calendar_sync.py` only ever implemented the Finnhub
      earnings half of what `implementation-plan.md` Phase 6 scoped for it. Confirmed via production logs:
      `B1=0`/`B2=0` every single day 2026-08-10 through 2026-08-26 (17/17). Spec gap **10.2**, marked
      CRITICAL. Fixed 2026-08-27:
      - `ingest/pdufa_calendar_ingest.py` (new) — one fetch of `pdufa.bio/search-index.json` covers all three
        FDA event types (`PDUFA`→`pdufa`, `AdComm`→`adcom`, `Readout`→`clinical_readout`); scoped to
        `get_active_tickers()` (the tracked universe, not just watchlist ∪ positions, so B1 can actually
        *discover* new candidates); circuit breaker (`_fetch_pdufa_bio_index`) logs a warning and leaves
        existing rows untouched on fetch failure per `implementation-plan.md:556`; date-precision
        (`p`: day/month/quarter) mapped to `confidence` (confirmed/estimated).
      - `ingest/spinoff_ingest.py` (new) + `EdgarDownloader.download_form10_filings()` (new) — same
        quarterly-`form.idx` approach `download_13dg_filings()` already used (EFTS doesn't reliably index
        every Form 10 variant), scanning for `10-12B`/`10-12B/A`/`10-12G`/`10-12G/A`. CIK→ticker resolved via
        `company_tickers.json`, same pattern as `filings_ingest.py`'s `_build_cik_to_ticker`. Known
        simplification (documented in the module docstring, not silently dropped): `event_date` is the
        *filing* date, not the confirmed *distribution* date — see the Planned Enhancements follow-up.
      - Both jobs registered in `register_jobs.py` (`p20_pdufa_calendar_ingest`, `p20_spinoff_ingest`,
        20:52/20:53 UTC weekdays, before `p20_screen_spinoffs`); `PDUFA_CALENDAR_AVAILABLE` /
        `SPINOFF_MONITOR_AVAILABLE` flipped `True` in `config.py` — unlike `REVISIONS_FEED_AVAILABLE` these
        don't gate a scoring formula, only the Data Health warning, so there was no shadow-mode review gate
        to wait out.
      - 22 new tests (`test_pdufa_calendar_ingest.py`, `test_spinoff_ingest.py`,
        `test_download_form10_parses_real_quarterly_index_schema` +
        `test_download_form10_ignores_non_form10_and_wrong_date_lines` in `test_edgar_efts_schema.py`) plus 2
        in `test_daily_digest.py` for the warning toggle.

## Known Issues

- Sleeve C before 2026-12-29 rejected most stocks because of empty cached bars (missing averages counted as "below"); fixed in
  `UnifiedCache`, and missing averages are now reported as `dma_missing`
- `_regime_allows_new_entry()` uses the latest stored SPY signal without checking its age

- GDELT GKG alias fuzzy matching at 0.93 threshold may miss 2-char ticker typos
- Wikipedia article resolution covers ~57% of the watchlist from tickers alone (more with alias-table legal names); unresolved tickers simply have no `wiki` component
- `EdgarDownloader.download_form4_filings()` downloads ALL form 4s for a date — large payload on busy days
- ~~Hardcoded `R:/data-cache` paths in 4 modules~~ — fixed 2026-07-03 (C1)
- **Direct Reddit API (H2) is blocked at the platform level, not a code bug** — Reddit's Aug-2025 "Responsible
  Builder Policy" replaced self-serve app creation at `/prefs/apps` with an approval-gated request form;
  legitimate small non-commercial apps commonly get no response or a generic rejection. `social_poll.py`'s
  app-only OAuth code (H2) is correct and untouched; `REDDIT_API_KEY`/`SECRET`/`USER_AGENT` are left empty in
  `donotshare/.env` on purpose (2026-08-16). `_get_reddit_headers()` skips cleanly when unset, and ApeWisdom
  (`pipeline-specification.md` §social) already serves as the free, keyless Reddit-mention fallback in the
  composite `z_social` score — do not re-investigate the "not set; skipping" log line as a regression.
- ~~**Sleeve B1 (FDA run-ups) and B2 (spin-offs) can never surface a candidate — missing ingestion, not a code
  bug.**~~ — fixed 2026-08-27 (C12). Confirmed via production logs: `B1=0`/`B2=0` every
  single day from at least 2026-08-10 through 2026-08-26 (17/17). `screening/sleeve_b.py`'s `screen_b1()`
  filters `k20_catalysts` for `event_type ∈ {pdufa, adcom, fda_readout, clinical_readout}`; `screen_b2()`
  reads `get_past_spinoffs()`, which filters for `event_type='spinoff'`. Nothing in the codebase ever wrote
  either event type: `ingest/calendar_sync.py` only implemented the Finnhub **earnings** half of what
  `implementation-plan.md` Phase 6 scoped for it (line 556: "PDUFA: scrape pdufa.bio ... → event_type='pdufa'";
  line 559: "Spin-off dates: scan `k20_llm_runs` for Form 10 filings → event_type='spinoff_distribution'") —
  neither the PDUFA scrape nor the Form-10 spin-off scan had been built. This was spec gap **10.2**
  (`pipeline-specification.md:361`, marked CRITICAL) — only its earnings half had shipped. B3 (activist 13D via
  `filings_ingest.py`, index changes via P15's Wikipedia scrape) was already correctly wired and produced
  candidates on real event days (confirmed non-zero `B3_idx` on 2026-08-10/19/20/21) — see C12 for what was
  built and Planned Enhancements for the two follow-ups (LLM-confirmed spin-off dates; ongoing pdufa.bio
  spot-checks) that weren't. Data Health still warns if either flag ever needs to go back to `False` so
  this can't silently persist unnoticed again the way it did for 17+ days.

## Testing Requirements

- [x] Integration test: full morning chain with mock DB — `test_integration_morning_chain.py`
- [x] Integration test: /pos add → confirm_add → risk_checker roundtrip — `test_integration_pos_roundtrip.py`
- [x] Sleeve B: Index inclusion event screening (S&P/Nasdaq adds/removes) — Scraped via Wikipedia inside `p15_daily.py`, cached as CSV, and screened in `sleeve_b.py`
- [x] Unit tests for revisions_ingest.py (EPS-row selection, grades window, Finnhub momentum, score blending, shadow-mode run()) — `test_revisions_ingest.py`
- [ ] Performance test: universe_loader with 3000+ tickers (requires live data or large fixture)

## Documentation Updates

- [x] Add Telegram bot hook example for /pos handler — in README.md
- [x] Add deploy runbook (migration → register_jobs → enable jobs) — in README.md
