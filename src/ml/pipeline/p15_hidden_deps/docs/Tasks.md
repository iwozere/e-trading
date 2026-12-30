# P15 Pipeline — Tasks

## ✅ Completed

- [x] **Daily bundle runner** (`p15_daily.py`) — Tue–Sat 13:00 UTC, 10 jobs
- [x] **Morning filings** (`p15_filings_morning.py`) — Tue–Sat 07:00 UTC, Form 4 + 13D/G before P17 (took over from P18, 2026-12-30)
- [x] **Weekly bundle runner** (`p15_weekly.py`) — Saturday 14:00 UTC, 6 jobs
- [x] **Self-healing gap detection** — each daily job fills up to 60 days of gaps per run;
      cutoff 2010-01-01, gaps healed most-recent-first
- [x] **Pipeline file log** — `results/p15_hidden_deps/pipeline.log` (RotatingFileHandler)
- [x] **yfinance prices** — 57-ticker P15 universe, range-fill into `ohlcv/{TICKER}/1d/YYYY.csv.gz`
- [x] **CBOE put/call ratio** — full daily file replacement
- [x] **8-K text** (`edgar_8k_text`, 2026-12-27) — plain text of every 8-K in the daily index (8-K document +
      EX-99 press releases) → `edgar/8k/text/YYYY-MM-DD.jsonl.gz`; 240 s budget per run, newest day first;
      one-off backfill from 2024-11-01 via `src/data/utils/backfill_edgar_8k_text.py`
- [x] **CNN Fear & Greed** — incremental append (daily) + full rebuild (weekly)
- [x] **GDELT v2 GKG & Events** — range fill via `download_gkg_range` / `download_events_range`
- [x] **FRED daily/weekly/monthly/quarterly** — incremental update, combined `fred/fred_combined.csv.gz` rebuilt weekly
- [x] **FRED series expansion (2026-05-17)** — added 19 new series to `FRED_SERIES` in `fred_downloader.py`:
      *Daily*: `DTB3` (3M T-bill discount), `DGS3MO` (3M CMT yield — used by P16 for BS pricing),
      `DGS1`, `DGS5`, `DGS30` (yield curve), `SOFR`, `DAAA`, `DBAA` (credit spreads), `DTWEXBGS` (USD index);
      *Weekly*: `CCSA` (continued jobless claims), `NFCI` (Chicago Fed financial conditions);
      *Monthly*: `HOUST`, `PERMIT`, `RSAFS`, `PCE`, `PSAVERT`, `DGORDER`, `SAHMCURRENT`, `TOTALSL`.
      Total FRED series tracked: ~50.
- [x] **SEC EDGAR submissions + facts** — daily submissions, quarterly facts via date-check
- [x] **FINRA TRF** — weekday range fill; silently skipped when credentials absent
- [x] **AAII investor sentiment** — weekly full download (Thursday publish cycle)
- [x] **GDELT 1.0 GKG cache** — one-shot backfill via `populate_gdelt1_cache.py` (2013-04-01 to present)
- [x] **Single-file / daily-file cache format** — all downloaders migrated away from per-year `YYYY.csv.gz`
      (shared `yearly_csv` utility deleted):
      CBOE → `cboe/cboe_putcall.csv.gz` (fully replaced each run);
      Fear & Greed → `fear_greed/cnn_fear_greed.csv.gz` (incremental append+dedup);
      AAII → `aaii/aaii.csv.gz` (fully replaced each run; columns extended to include
      `bullish_8wk_avg`, `bull_bear_spread`, `sp500_high/low/close`);
      FRED → `fred/{SERIES_ID}.csv.gz` per series + `fred/fred_combined.csv.gz`;
      GDELT v2 → `gdelt/gkg/YYYYMMDD.gkg.csv.gz` and `gdelt/events/YYYYMMDD.events.csv.gz`;
      FINRA TRF → `trf/YYYY-MM-DD.csv.gz`;
      yfinance prices → `ohlcv/{TICKER}/1d/YYYY.csv.gz` via `DataManager.get_ohlcv_batch()`

---

## 🔄 In Progress

*(nothing currently)*

---

## 🚀 Planned Enhancements

### ALFRED — Point-in-Time FRED Vintage Data

**Priority**: High — required for backtest correctness

**Why**: The current `FredDownloader` uses the standard FRED API (latest-revised values).
For heavily-revised macro series, this introduces look-ahead bias: a backtest on 2022-03-14
would see the revised CPI figure published months later, not the one available to traders
on that date. ALFRED (Archival FRED) provides point-in-time values using the same API key.

**Affected series** (only 6 of the 28 tracked series are significantly revised):

| Series      | Description         | Notes                          |
|-------------|---------------------|--------------------------------|
| `PAYEMS`    | Nonfarm payrolls    | Revised ±100k, up to 3 months |
| `CPIAUCSL`  | CPI                 | Minor but persistent revisions |
| `CPILFESL`  | Core CPI            | Same                           |
| `PCEPILFE`  | Core PCE            | Same                           |
| `UNRATE`    | Unemployment rate   | Minor                          |
| `INDPRO`    | Industrial prod.    | Occasional large revisions     |

Market/financial series (`DFF`, `T10Y2Y`, yield spreads) are never revised — no change needed.

**What changes**:
- New `vintages/` cache under `DATA_CACHE_DIR/fred/` with `(date, vintage_date)` MultiIndex
- New `FredDownloader.build_combined_realtime(as_of: date)` for point-in-time snapshots
- New quarterly job in the daily bundle to refresh vintage history
- Full spec in [`src/data/docs/Tasks.md`](../../../../data/docs/Tasks.md)

---

### Historical Backfill Scripts

**Priority**: Medium

One-shot scripts for sources without existing backfill tooling:

- [ ] `populate_prices_cache.py` — yfinance prices from 2010-01-01 to today
      (mirrors `populate_gdelt1_cache.py` pattern; daily bundle caps at 60 days so
      a fresh install takes ~months to catch up otherwise)
- [ ] `populate_fear_greed_cache.py` — run `download(full_rebuild=True)` once,
      then daily incremental handles the rest
- [ ] `populate_finra_cache.py` — iterate 2014-04-01 to today, weekdays only;
      heavy (~2500 API calls), run once manually

---

### Data Quality Monitoring

**Priority**: Medium

- [ ] Add a `p15_healthcheck.py` script that reads the latest run's
      `pipeline.log`, checks each source's watermark against yesterday,
      and emits a summary / alert if any source is more than 2 days stale
- [ ] Store per-run watermarks in `results/p15_hidden_deps/watermarks.json`
      so health checks don't require reading full parquet files

---

### GDELT v1 GKG Integration into Daily Bundle

**Priority**: Low

Currently populated via a separate one-shot script. Could be added as job #11
in `p15_daily.py` with a gap window using `_GDELT_V1_START = date(2013, 4, 1)`.
The `Gdelt1Downloader.download_gkg_range()` already handles skip-if-cached.
