# Production log and pipeline review, 30 December 2026

Covers the prod logs from 19 to 29 December 2026. The first fixes went live on the Pi on 30 December; see "Follow-up on 30 December" for the rest.

## Summary

- No scheduler job failed or timed out between 22 and 29 December. The real faults were silent: jobs reported success with missing data.
- The worst fault was in the shared price cache. Empty price rows disabled the 200-day average for most stocks, which made Kestrel's momentum screen and its market-regime switch unreliable.
- Nine faults are fixed and tested. The price cache has been repaired (see "Follow-up").
- Of the pipelines in the signal ledger, only P05 has a positive verdict. P17 and P19 lose money on paper.

## Faults fixed

| # | Fault | Effect | Fix |
|---|---|---|---|
| 1 | Empty price rows in the shared cache. Yahoo batches share one date index, so a stock got an empty row for any day only another symbol traded. New empty rows also overwrote good prices. | 375 of 400 sampled files affected. About half of the live stocks had lost January to July 2026. In a sample of 279, only 13 had a 200-day average. | Empty rows are dropped on download, write and read. The existing gap check then downloads the missing months again. |
| 2 | Kestrel's momentum screen (Sleeve C) counted a missing average as "below average". | 3 to 4 of 6,180 stocks passed the trend filters on 28 and 29 December. | Fixed by 1. Missing data is now its own rejection reason, `dma_missing`. |
| 3 | P24 asked Yahoo for about 5,100 stocks in one call, one thread each. | "Can't start new thread" almost every weekday night since early November, then rate limits and stale prices. | Smaller batches. |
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
- Not tested live: the SEC search retries.

## Still open

- **Single missing days**: the gap check only looks for holes longer than 8 days, so a new single-day hole will not heal by itself.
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

## Follow-up on 30 December

- **Price cache repaired.** Full daily history was downloaded again for 6,669 of 6,921 symbols and written to the Pi. Active symbols
  without any missing trading day: 6,413 of 6,503 (before: 194 of 6,313). The other 252 symbols are delisted, renamed or unknown to Yahoo.
- **Fake prices deleted.** 480 generated files of 16 symbols, including 5m, 15m, 1h and 4h files. 14 symbols have real daily prices
  again. MASI and VUSD no longer exist on Yahoo. Fake intraday files were not replaced.
- **Backup** of the old daily files: `D:\data-cache-backup-2026-12-30` on the dev PC.
- **"Too many open files"** in the manual price run: every ticker in a Yahoo batch left connections open. Batches are now 100 symbols and
  are cleaned up after each one.
- **Correction to fault 1:** if a day had two rows with different clock times, the older row could win. The new row now always wins.
- **SPY** is downloaded fresh for the Kestrel regime check; before, a price up to 8 days old was accepted.
- **P18 stopped.** Its run also fetched the insider filings P17 needs at 08:00 UTC, so the new job `P15 Morning Filings` (07:00 UTC,
  Tuesday to Saturday) does that now. P05 is unchanged and keeps reading the last P18 result.

To switch the jobs on the Pi after a pull:

```bash
cd /opt/apps/e-trading
.venv/bin/python src/data/pipeline/register_jobs.py --category p18
.venv/bin/python src/data/pipeline/register_jobs.py --category p15
```

## Decisions on 30 December

- EODHD: backup made and plan cancelled.
- P05, P17 and P19 stay as they are for now. P18 is stopped.
