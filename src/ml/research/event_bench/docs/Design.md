# Design

## Purpose
Cheap, honest screening of trading ideas before a pipeline is built. P04 (boom prediction), P22 (biotech M&A) and
P24 (falling knife) each took a full pipeline build before the backtest showed no edge. The bench measures an
event's forward returns against the universe and the bare event in one run, so most ideas are rejected cheaply.

## Architecture

```
jobs/run_event_bench.py      CLI: universe, fundamentals, run, report
bench.py                     process-pool runner; per security: bars → forward returns → event rows + universe sums
returns.py                   fixed-horizon open→close returns, costs, suspect flags, equal-weight universe means
fundamentals.py              earnings-date cleaning, point-in-time RESHE
earnings_setups.py           ch. 12 features per report (+ type-3 rows with their own entry)
report.py                    setups = named filters on event rows; tables with month-block CIs vs universe and control
portfolio.py                 calendar-time portfolios of a setup (lots, equal-weight open lots, slot book, statistics)
portfolio_report.py          Markdown report of the portfolio check
jobs/run_portfolio.py        CLI: portfolio check of one setup from an existing run
```

### Event rows, not per-setup runs
Each earnings report yields one `post` row with every feature (reaction, gap, volume ratio, breakout, consolidation
range, pre-report drop, RESHE flags, EPS surprise) and all forward returns. Setups are boolean filters over those
rows in `report.py`, so adding or changing a setup needs only `--report-only`, not a re-run.

### Returns
Entry at the open of the entry bar; exit at the close `h − 1` bars later. Costs: P24 per-side tiers on the
as-traded price. A delisting before the horizon exits at the last close (FMP has no delisting returns — mildly
optimistic for failures). A `jump_no_split` bar inside the holding path marks the row `suspect`; suspect rows are
left out of the report and of the universe means.

### Benchmark
Equal-weight mean gross forward return of every eligible security entered on the same open. This removes market
and small-cap beta from event returns. Universe gross vs event net makes `xs` slightly conservative.

### Portfolio check
Per-trade excess does not show drawdown, concurrency or what a book would earn. `run_portfolio.py` turns every row of
a setup (and of its control) into a lot: bought at the entry open, held `h` sessions or to the last close, daily
returns on total-return prices (dividends included, unlike the per-trade rows), costs on entry and exit day. Two views:
- **Equal weight of open lots**, rebalanced daily, built separately from each signal period's lots, compared with the
  control's portfolio and with VT/IWM/RSP/SPY on the same days (monthly active return t-stat, daily beta/alpha).
- **Slot book**: 40 slots, one per symbol; a signal for a held symbol extends the holding, no free slot = skipped,
  idle slots earn VT. One continuous book over all periods, reported by date window.

### Earnings-call text change (`transcripts.py`)
"Lazy Prices" applied to calls, no LLM. Per call: hashed bag-of-words cosine similarity with the company's previous
call (`sim_prev`), with the call a year earlier (`sim_yoy`), and `dsim` = `sim_prev` minus the mean of its last four.
Speaker labels stripped, English stop words dropped. Computed once per vintage (process pool, streamed by security)
into `results/event_bench/transcripts/features_<vintage>.parquet`. A call joins a report when it is dated −1…+3 days
from the report and on or before the signal date. Quintiles are point-in-time: cutoffs from the calls of the four
preceding calendar quarters.

## Data Flow
1. Securities: vintage plain US common stocks (P24 `is_common_stock`).
2. Earnings: `events/earnings` without EPS / weekend / period-end-dated rows, deduped within 20 days.
3. Balance sheets: `retainedEarnings`, `totalStockholdersEquity`, `filing_date`.
4. Per chunk: bulk daily read → P24 `prepare_daily` → eligibility → forward returns → rows + universe sums.
5. Join universe means by entry date → `xs_<h>` → `events.parquet` → `report.md`.

## Design Decisions
- **No BMO/AMC timing in the vintage** → two-session reaction window, entry at `d0 + 2`. Late for before-open
  reports, but never uses unknown prices.
- **RESHE as of the decision day using `filing_date`** — many 10-Qs are filed after the release, so the just-reported
  quarter is often missing; `reshe_fresh` records whether it was in.
- **Holdout rows are not produced without `--holdout`**, the same discipline as P24 §7.3.
- **`upper_bound` (2012–2021) is survivor-biased**: absolute excess there is optimistic. Comparisons of a setup with
  its own control are less affected, because both sides share the bias.

## Integration Patterns
Research only; nothing is scheduled. A setup that survives the train period and then the holdout becomes its own
pipeline (P25+).
