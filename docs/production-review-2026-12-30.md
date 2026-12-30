# Production log and pipeline review, 30 December 2026

Covers the prod logs from 19 to 29 December 2026. All fixes are on main; they are not on the Pi until the commands under "What to run on the Pi" have been run.

## Summary

- No scheduler job failed or timed out between 22 and 29 December. The real faults were silent: jobs reported success with missing data.
- The worst fault was in the shared price cache. Empty price rows disabled the 200-day average for most stocks, which made Kestrel's momentum screen and its market-regime switch unreliable.
- Nine faults are fixed and tested. The one-off repairs on the Pi are listed under "What to run".
- Of the pipelines in the signal ledger, only P05 has a positive verdict. P17 and P19 lose money on paper.

## Faults fixed

| # | Fault | Effect | Fix |
|---|---|---|---|
| 1 | Empty price rows in the shared cache. Yahoo batches share one date index, so a stock got an empty row for any day only another symbol traded. New empty rows also overwrote good prices. | 375 of 400 sampled files affected. About half of the live stocks had lost January to July 2026. In a sample of 279, only 13 had a 200-day average. | Empty rows are dropped on download, write and read. The existing gap check then downloads the missing months again. |
| 2 | Kestrel's momentum screen (Sleeve C) counted a missing average as "below average". | 3 to 4 of 6,180 stocks passed the trend filters on 28 and 29 December. | Fixed by 1. Missing data is now its own rejection reason, `dma_missing`. |
| 3 | P24 asked Yahoo for about 5,100 stocks in one call, one thread each. | "Can't start new thread" almost every weekday night since early November, then rate limits and stale prices. | Batches of 250. |
| 4 | Three jobs scanned only "yesterday" and ran Monday to Friday: P22 activist positions, P22 process events, P20 spin-offs. | Friday's SEC filings were never read. | Each run now covers the last 4 days without counting a filing twice. |
| 5 | P05's earnings calendar used an FMP address that no longer exists. | No earnings warnings in P05 (checked 10 November, 1 and 29 December) or in the position manager. | Moved to Finnhub. |
| 6 | SEC search errors (HTTP 500) were swallowed. | Incomplete results looked complete; worst from 23 to 25 December. | More retries, a second pass, and an error in the log if results are still incomplete. |
| 7 | BRK-B and similar tickers were not recognised as stocks. | No prices for them in P18. | Symbol rule corrected. |
| 8 | False Monday alarm about stale GDELT data. | Noise. | Staleness counts weekdays. |
| 9 | About 75,000 "possible restatement" warnings a week, and warnings about empty P24 files. | Hid real problems. | Lowered to debug level. |

Two dated effects of fault 1:

- **P17, 15 and 22 December:** every candidate had empty returns and landed in the lowest tier, yet the run reported success. The output matches an empty last price row. I did not reproduce the run itself.
- **Kestrel regime:** the digest said "risk-on" from 7 to 14 December, but SPY closed below its 200-day average from 4 to 23 December. The screen uses the last stored value however old it is, so a missing value went unnoticed. This is the likely cause, not a proven one.

## Checks

- Affected test groups passed after the cache fix: 1,913 tests. One more test was added afterwards, and its file passed (13).
- The project-wide type check (mypy and pyright) passed, and flake8 was clean on the changed files.
- Live: the Finnhub calendar returned correct dates, a split Yahoo batch returned 600 of 600 symbols, and three damaged stocks healed from about 120 to about 498 daily prices on a temporary copy.
- Not tested live: the SEC search retries. Nothing has run on the Pi yet.

## Still open

- **Fake prices in the prod cache.** 16 symbols hold generated "mock" prices for 2020 to 2024 and most or all of 2025, written on 9 September 2025: GOOG, IONQ, LULU, MASI, MRNA, NFLX, NVDA, PFE, PSNY, QBTS, QTUM, RPD, SMCI, TSLA, VT, VUSD. NVDA "closed" at 4,530 in 2024. Anything that reads these files for more than one year back is wrong for these names. I changed nothing here; it needs your decision.
- **Single missing days** (for example 24 July and 22 September 2026) stay missing. The gap check only looks for holes longer than 8 days.
- **Requests for prices before a stock was listed** cause about 2,000 error lines a week. The cache does not remember a first available date.
- **Dead or renamed tickers** (ROKU, TECH, KVUE, ACLX, CCRN, XOMA and others) return no data. The universe needs a clean-up.
- **External and temporary:** Yahoo outage on 24 December, FRED 502 errors, and rate limits at ClinicalTrials.gov, FMP, NewsAPI and Finnhub.
- **Log size:** the scheduler records all output of its jobs as warnings; one P24 run wrote 15.7 MB. I left this because the log monitor matches on that text.

## Pipeline review

Ledger figures are the average return above the benchmark after 10 trading days, as of 29 December. I read P05, P18, P20 and the P22 ingest jobs most closely. For P15, P19 and P21 I read the main code and outputs, not every module.

| Pipeline | State | Finding | Recommendation |
|---|---|---|---|
| P05 AI selector | Working, +2.1% (t = 2.0, 565 signals) | The P18 input is worthless: every finalist checked got the same score of 65, and institutional selling counts as a plus. P18 also triggers the notification almost every time. | Keep. Remove P18 from score and trigger, then compare. |
| P18 institutional flow | Runs, not useful | 722 of 1,409 stocks score 60 or more, all "exits". Three institutions are enough, and the whole earlier position is counted instead of the amount sold. Index funds rank in the top 10. | Redesign the score, or keep only the data. |
| P20 Kestrel | Runs, screens weak | A: 0 candidates; 2,737 stocks fall under the $500M size limit and 438 have no market cap. B: 68. C: see fault 2. The digest lists about 80 trial "readouts" on 31 December that are only period-end placeholders. | Judge Sleeve C again after a week of clean data. Filter the placeholders. |
| P17 penny stocks | Runs, -3.2% (t = -3.9) | Paper book -18.3%. The best tiers show no edge either. | Stop acting on its signals. Keep collecting only if you want the data. |
| P19 penny intraday | Runs, -23.9% | Paper book -64.8%. Most sentiment sources return nothing: no Alpha Vantage access, no Discord channels, NewsAPI at its limit. | End the shadow phase, or study it as a warning signal. |
| P21 momentum | Healthy | Complete prices, no anomalies, and it already guards against empty rows. Paper book -5.1%, benchmark -5.3%. Too early to judge. | Keep. Check the rebalance on 31 December. |
| P22 biotech M&A | Parked, jobs run | Market cap for only 718 of 1,701 companies. 15 deal candidates wait for review. | Leave parked, or switch off its jobs. |
| P24 falling knife | Runs, -2.9% (25 signals) | Too few signals to judge. Nightly price refresh was unreliable (fault 3). | Keep on paper and judge after more clean data. |
| P15 data collection | Healthy | 16 steps succeeded, 0 failed on 29 December, including the new 8-K text step. | Keep. |

P05, P17, P20 and P24 results up to now include days with damaged prices, so treat their past numbers with some caution.

## What to run on the Pi

Not between 05:30 and 08:00 UTC on a weekday.

```bash
cd /opt/apps/e-trading
git pull
.venv/bin/python src/ml/pipeline/p22_biotech_ma/jobs/run_activist_positions_ingest.py --lookback-days 60
.venv/bin/python src/ml/pipeline/p22_biotech_ma/jobs/run_process_events_ingest.py --start 2026-10-30
.venv/bin/python src/ml/pipeline/p20_kestrel/jobs/run_ingest_eod.py
```

The two P22 lines recover the lost Friday filings of the last 60 days; use an earlier date to go further back. The last line repairs the price cache for the Kestrel stocks. It downloads several months for about half of them, so its first run will be slow, and running it by hand avoids the scheduler's time limit. Spin-off filings from before the fix cannot be backfilled: that job has no date option.

Next day, check the Kestrel log: `dma_missing` in the Sleeve C line should be small.

## Reminder: EODHD

The EODHD data is final up to 18 December. Two steps were still open in my notes: copy it to the backup disk and cancel the plan, which was due on 22 December.
