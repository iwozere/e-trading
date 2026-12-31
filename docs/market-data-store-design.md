# Central market data store: design and migration plan

30 December 2026. Status: **phase 1 built on branch `feat/market-data-store`** (`src/data/market_store`); nothing reads from the store yet. The owner's decisions are in section 9.

## 1. Summary

- Store **raw prices** (as traded) once. Never rewrite them because of a split or dividend.
- Store splits, dividends and spin-offs in **one events table**. Calculate adjusted prices when reading.
- Keep **both daily and 15-minute bars**. Daily is the main series; 15-minute is an addition, not its source.
- Use **Alpaca** for the daily update, not Yahoo. Yahoo becomes a cross-check.
- **One job writes. Everything else only reads.** A read never triggers a download.
- Build on `src/data/fmp_pipeline`, which already has raw history, adjustment, stable security IDs and a `DataManager` connection.

This covers prices of US stocks and ETFs. Other downloaders (EDGAR, GDELT, FRED, ...) keep their own storage.

## 2. Bar size: daily, 15-minute or 5-minute?

**Daily bars cannot be rebuilt from intraday bars.** The official close comes from the closing auction, and part of the volume is reported outside the regular session.

Alpaca, 29 December 2026, regular session, 15-minute bars combined into a day and compared with Alpaca's own daily bar:

| | All 6,179 stocks | 1,904 stocks trading over $20M |
|---|---|---|
| Open exact | 96% | 91% |
| High / low exact | 99% / 99% | 99% / 100% |
| **Close exact** | **35%** | **31%** |
| Close off by more than 0.5% | 13% | 1% |
| Median share of daily volume | 84% | 78% |

FMP's 5-minute bars match FMP's own daily bars worse: open off by more than 0.5% on 22% of days, median volume share 64% (250 active securities, 2026). The two samples are not the same, so this must be compared properly before FMP intraday history is used (phase 4).

| Option | For | Against |
|---|---|---|
| Daily only | Small (1.0 GB for all history). Serves every current pipeline | No intraday research or entries |
| **Daily + 15-minute** | One day of the whole universe is about 180,000 rows and took 23 seconds to download | Second series to maintain |
| Daily + 5-minute | More detail | About 3 times the rows. FMP's 5-minute history alone is about 36 GB |

**Recommendation: daily + 15-minute.** I found no pipeline under `src/ml/pipeline` that names an intraday bar size (P19 has its own feed), so daily goes live first and 15-minute follows. 5-minute bars can be downloaded later if a strategy needs them, because Alpaca keeps the history.

## 3. Source of the daily update

| | Yahoo (yfinance) | Alpaca (existing free key) |
|---|---|---|
| 15-minute history | last 60 days only | tested back to January 2016 |
| Price basis | already split-adjusted; must be converted back | **raw** (NVDA 1203.82 before, 118.79 after its 10:1 split) |
| Whole universe, one day | about 1 second per 20 tickers in a small test; known rate limits | daily: 35 requests, 5 s; 15-minute: 35 requests, 23 s; no errors |
| Volume | full market | full market (AAPL 20.63M, Yahoo 20.66M) |
| Events | splits, dividends | splits, dividends, **spin-offs**, mergers, name changes, removals |
| Status | unofficial | official API |

**yfinance can deliver 15-minute bars, but it should not be the main source:**

1. A job that is down for more than 60 days leaves a permanent hole.
2. Its split adjustment is wrong for some stocks. For BRTX and CAPS, Yahoo applies the 2026 split only back to 2 January 2026: 1.17 on 31 December, 24.40 on 2 January. Downloading again gives the same error. **22 of 498** comparable stocks that split in 2026 have this kind of break in the current cache; BRTX and CAPS were confirmed directly at Yahoo.

### Is the free Alpaca plan enough?

**Yes for volume.** Measured with the existing key on 30 December 2026; the first three rows also match Alpaca's documentation.

| Limit | Value | What we need |
|---|---|---|
| Requests | 200 per minute | about 35 for daily bars and 35 for 15-minute bars per night, plus events |
| Newest full-market data | 15 minutes old (14 minutes refused, 16 accepted) | the job runs after the close |
| History | from 2016 | from 2016 |
| Rows per request | 10,000 | already included above |

- The request limit is shared by everything that uses the account. The job therefore stays below 150 per minute.
- Alpaca covers 6,433 of 6,889 US-style tickers in the current cache. Almost all of the other 456 no longer trade or were renamed (section 11).
- **15-minute history from 2016:** roughly 330 to 490 million rows, or 33,000 to 49,000 requests. The limit allows that in about 4 hours; at the measured speed, one request at a time, it takes up to 18 hours.
- **Delisted stocks are only partly covered.** Daily bars found for random samples of 150 stocks that stopped trading in that year: 2016 68%, 2018 77%, 2020 68%, 2022 88%, 2024 87%. Intraday backtests on early years must state this gap.

### Alpaca's terms

Source: Master Market Data Services User Agreement, last updated 19 October 2026. This is a reading of the text, not legal advice.

| Clause | Effect |
|---|---|
| Individuals may use the data for personal, non-commercial purposes; no redistribution | Never publish the data or put it in git |
| When the agreement or a data product ends, all stored data must be deleted within 5 business days. Alpaca may end it with 30 days' notice | The store must survive without Alpaca rows |
| Market data may not be used to train, fine-tune or evaluate an "AI Tool" unless expressly permitted. The definition includes **any machine-learning model** | The owner confirmed on 30 December 2026 that local models may be trained with it |

**Design consequences**

1. Every row carries its `source`, and Alpaca rows are in their own files, so they can be removed completely.
2. The nightly Yahoo cross-check covers the whole universe and is **stored**, converted to raw. If Alpaca ends, daily history continues from FMP, EODHD and Yahoo. 15-minute data from Alpaca would be lost.
3. The owner confirmed on 30 December 2026 that the data may be stored locally and used to train local models. The rule about deleting it when the agreement ends still shapes the layout.

## 4. Storage

```
<DATA_CACHE_DIR>/market-store/
  base/                    pointer to the FMP vintage; EODHD for delisted stocks (both read-only)
  bars/1d/source=alpaca/   new days, one file per trading day
  bars/1d/source=yahoo/    same, cross-check and fallback
  bars/15m/source=alpaca/  same
  events/events.parquet    all events, all sources
  reference/               securities, symbol history, trading calendar
  holds.parquet            securities held back, with the reason
  runs/                    one JSON report per run
```

**Rules**

1. Bars are only added. A correction adds a new version with a reason; the old row stays traceable.
2. Files are written to a temporary name, checked and then renamed.
3. The Pi is the only writer. The PC receives a copy.
4. `security_id` is the key, not the ticker, so renamed and reused tickers stay correct.
5. Daily bars are keyed by trading date. 15-minute bars use the bar's start in UTC plus the New York trading date.

One file per day means one write per night instead of about 6,000 small files, and a failed day can simply be repeated.

**Bar columns:** `security_id, date` (or `ts_utc, date_et, session`), `open, high, low, close, volume, source, ingested_at, flags`. `session` separates regular from extended hours.

## 5. Events

One Parquet table. JSON is only an export for reading a single ticker.

| Column | Example | Meaning |
|---|---|---|
| `security_id` | 123 | |
| `type` | `split` | `split`, `dividend`, `spinoff`, `symbol_change`, `merger`, `delisting` |
| `ex_date` | 2024-06-10 | first day at the new price |
| `numerator`, `denominator` | 10, 1 | a reverse split is 1, 10 |
| `amount`, `currency` | 0.01, USD | dividends, per share as traded on that day |
| `child_security_id`, `rate` | | spin-offs: new company, shares received per share |
| `source` | alpaca | |
| `status` | `confirmed` | `confirmed`, `pending` (not traded since the ex-date), `suspect`, `rejected`, `duplicate` |
| `reason`, `ingested_at` | | |

**Only `confirmed` events change prices.**

**An event must count only once.** Sources describe the same event differently: AT&T's 2022 WarnerMedia spin-off is a 1.324 "split" at FMP and a spin-off at Alpaca. Applying both would corrupt all earlier prices. For each security and ex-date, one row is confirmed and the others become `duplicate`.

**Confirming a split.** The split is compared with the raw overnight price change:

| Event | Price jump | Result |
|---|---|---|
| yes | fits | `confirmed` |
| yes | does not fit | `suspect`, security held |
| no | at an exact split ratio | security held, checked against a second source |
| no | no | normal day |

**What happens at the next split:** one new event row. No new download, no rewritten prices.

**Spin-offs** need a price factor based on the new company's first price. The job stores that value; a person confirms it. Alpaca also lists payout rights and warrants as spin-offs. Those below 2% of the price, or without a visible effect on it, are accepted automatically.

## 6. Daily job

| Step | Time (UTC) | Action |
|---|---|---|
| 1 | 22:15, Mon to Fri | Events **processed** from 10 days back to 400 days ahead |
| 2 | after 1 | Raw daily bars for the last 5 sessions; add new ones, compare the others |
| 3 | after 2 | Checks: coverage against the previous day, splits against prices, all tickers against Yahoo |
| 4 | after 3 | Mark the day as complete, or raise an alert |
| 5 | 01:30, Tue to Sat | 15-minute bars of the day |

- Alpaca filters events by processing date, which for dividends is the payment date, often weeks after the ex-date. A window of 7 days ahead would have missed about half of the current dividends.
- The job is **separate from P15**, but registered in the same place (`src/data/pipeline`). P15 runs at 13:00 UTC on the next day, too late for the evening pipelines, and shares one 600-second limit among all its downloads.
- 22:15 UTC is after the US close plus the 15-minute delay, in summer and winter.
- The request must end at an exact time. Alpaca reads a plain date as the end of that day and refuses it all evening (HTTP 403); this stopped the first scheduled run on 30 December 2026. The store now ends each request at the daily bar's own stamp, midnight in New York.
- After an outage the job finds the missing days itself and fetches them.
- Consumers check the "complete" mark instead of relying on a start time. Several evening jobs start too early for this; see section 11.
- The job fails visibly if fewer than 98% of the previous day's securities arrive (starting value, to be tuned).

### Doubtful tickers and alerts

1. A doubtful ticker is **left out of pipeline results** from that night on.
2. The job first tries to settle it alone: it asks the second source and checks again the next night.
3. If it is still open after the second night, you get **one message per night listing all such tickers**, by Telegram and email. Each entry has the ticker, the reason, the prices seen and the full command to accept or reject the event.
4. Open cases are repeated weekly, not nightly.
5. **A ticker with an open position is reported immediately, the same night.** Stored prices of a doubtful ticker never trigger an exit, because an unrecognised split looks like a crash. The message says that the stop is not being checked from stored prices, so you can decide.
6. A failed or incomplete job is reported the same night.

The existing `NotificationServiceClient.send_to_admins` is used with `channels=["telegram", "email"]`. Its default is email only. Phase 1 includes a real test message on both channels.

## 7. Reading

`DataManager.get_ohlcv` and `get_ohlcv_batch` stay the entry points, so the roughly 150 existing calls keep working.

- `adjust`: `total` (as today), `split` or `raw`.
- New `max_age_sessions`: how many trading days old the newest bar may be. Too old is an error, not silent data.
- Held securities are left out by default and listed in the log.
- US stocks in the store are never filled by a download during a read.
- Crypto, indices and tickers missing from the store stay on the current cache.

Three things need care:

- **`force_refresh=True` skips the store.** The new Kestrel market check for SPY uses it. It must move to `max_age_sessions`.
- **Some code does not use `DataManager`:** P17's market agent reads the cache directly, and P21 and the signal ledger have their own price modules.
- **Adjusted prices change after each dividend.** That is correct, but saved signals must keep the price they were based on.

## 8. Migration

Each phase ends with a check. If it fails, the next phase does not start.

| Phase | Work | Done when |
|---|---|---|
| **0. Clarify** (done) | Classify the tickers Alpaca lacks. Check FMP's terms; ask Alpaca about storage and model training. List all price readers and their start times. Compare what the Pi holds with the PC | Every active ticker has a planned source |
| **1. Daily store** (built, see section 12) | Alpaca raw daily bars and events, checks, holds, run report. Fill mid-October 2026 to today | Raw prices match EODHD for the days up to 18 December, differences explained |
| **2. Shadow run** | Job runs nightly on the Pi, nobody reads from it. Daily comparison with the current cache | 10 sessions in a row complete; at least one real split and one dividend handled correctly |
| **3. Switch readers** | One pipeline at a time: P21, P24, Kestrel, P17, signal ledger | Old and new results compared, every difference explained, before the next one |
| **4. 15-minute bars** | Nightly job, then history. Compare Alpaca with FMP 5-minute data and pick the better source | 10 complete sessions; history covers the agreed period |
| **5. Close the old path** | Current cache becomes read-only for US stocks. Add spin-off factors. Remove duplicate downloads | No job writes US stock prices outside the store |

**Going back:** until phase 5 the current cache keeps running, and switching a pipeline back is one setting. This costs double downloads for a few weeks.

**History load for 15-minute bars:** runs in parts at night and can be resumed (size and time in section 3). Delisted stocks that Alpaca lacks are filled from FMP's 5-minute data where it exists.

### Fix now, independent of this plan

- **Raw prices can enter the adjusted cache.** When Yahoo fails, `DataManager` falls back to Alpaca, whose downloader returns raw prices by default (`src/data/downloader/alpaca_data_downloader.py`, `adjustment`). No current file was last written by Alpaca, so this has left no visible trace. Tiingo keeps its adjusted prices in separate columns, so its normal columns look unadjusted too; it last wrote 17 of the 2026 files. That needs checking.
- **Reloading from Yahoo does not repair stocks like BRTX and CAPS.** The cleanup needs another source for them, or should mark them as unusable.

## 9. Decisions

| # | Question | Decision | By |
|---|---|---|---|
| 1 | Bar sizes | Daily first; 15-minute once daily runs; no 5-minute | owner, 30 December |
| 2 | Daily source | Alpaca, with Yahoo as cross-check, if the limits allow it. They do | owner, 30 December |
| 3 | Doubtful data | Left out of pipeline results until checked; Telegram and email when manual work is needed | owner, 30 December |
| 4 | 15-minute history | From 2016 where available | owner, 30 December |
| 5 | History | FMP for active stocks, EODHD for delisted stocks and cross-checks | proposed |
| 6 | Events | One Parquet table with `status`; JSON only as export | proposed |
| 7 | Writer | The Pi only | proposed |
| 8 | Extended hours in 15-minute bars | Stored, marked by `session`, left out by default | proposed |
| 9 | Model training on Alpaca data | Allowed for local models | owner, 30 December |
| 10 | FMP data after cancelling | May be kept | owner, 30 December |
| 11 | Place of the daily job | A job of its own, not part of P15 | proposed |

## 10. Risks

| Risk | Answer |
|---|---|
| Alpaca ends or changes the free plan | Its rows must be deleted (section 3). Daily bars continue from the stored Yahoo copy; 15-minute bars from Alpaca are lost |
| An event arrives late or is wrong | Price check in section 5; events are re-read for 7 days |
| Strategy results change after the switch | Expected where the old prices were wrong; phase 3 explains each difference |
| Disk on the Pi | 278 GB free; 15-minute bars are estimated at 1 to 2 GB a year |
| Loss of the store | Weekly copy to the PC, plus the backup disk |

## 11. Phase 0 results (30 December 2026)

### Tickers Alpaca does not have

An earlier count of 704 was too high: it used a single day and therefore also counted 217 tickers that simply had no trades. Over 15 to 29 December, **456 of 6,889** tickers have no bars:

| Group | Tickers |
|---|---|
| Last real trade before October 2026 | 198 |
| Never had real data in the cache | 107 |
| Last real trade October to 9 December 2026 | 103 |
| Traded on or after 10 December | 48 |

32 of them still have Yahoo prices on or after 28 December:

- **12 were renamed**, and Alpaca has the same price under the new ticker (MSGS is now MSGK, QNCX is IRLA, LAB is TRLN).
- **13 trade over the counter (OTC)**, for example LKNCY and MDRX.
- **7 are unexplained:** BKHA, MACI, NXTC, OMEX, RITE, TCBIO, TWOD.

144 of the 456 were renamed since June. Yahoo keeps serving some old tickers, so one company can appear under two names. `symbol_change` events are therefore needed from phase 1, not later. OTC stocks stay on Yahoo.

112 of the 456 have year files without a single real price, for example MLNX and ABAX, which stopped trading years ago. They can be removed in the cache cleanup.

### Alpaca adds tickers without trades later

The identical request for 29 December returned 6,185 tickers at about 08:25 UTC on 30 December and 6,402 at 08:48 UTC. The difference of 217 is exactly the number of tickers with zero volume that day. **All tickers that traded were there in the first answer.**

- The coverage check counts only tickers with trades. A ticker without a bar is "no trades", not an error, if it traded recently.
- Zero-volume bars are stored with a flag, so they are not mistaken for real prices.
- Not yet tested: how complete the data is at 22:15 UTC. Phase 1 measures this on several evenings before the time is fixed.

### PC and Pi

The FMP and EODHD stores have the same files and sizes on both. All 68 files of each EODHD store and all FMP event and reference tables have identical content; of the FMP price files, 150 per bar size were compared and are identical. The Pi therefore already holds the full base.

One difference: `fmp-data/overrides/price_basis.csv` (7 split corrections) exists only on the Pi. Copy it to the PC, otherwise both calculate different prices for KLRS, CTXR, DWTX and FFR.

### Who reads prices

| Reader | Start (UTC) | Source today | Change |
|---|---|---|---|
| P20 EOD Ingest | 20:00 | `DataManager`; `force_refresh` for SPY | too early; move after the store. In winter it already runs one hour before the US close |
| P20 screens, momentum rank | 21:00 to 21:30 | P20's own tables | move with P20 EOD Ingest |
| P21 rebalance, daily mark | 21:30 | Yahoo directly | too early; needs a store reader |
| P22 Daily Price Ingest | 22:00 | yfinance directly | too early; needs a store reader |
| P24 scan | 22:45 | `DataManager`, last days with `force_refresh` | needs `max_age_sessions` |
| Signal ledger | 06:00 | Yahoo directly | needs a store reader |
| P17 | 08:00 | Yahoo directly | needs a store reader |
| P05 | 10:00 | `DataManager` | works through the adapter |
| P19 label backfill, watchlist | 12:00, 12:50 | `DataManager` | works through the adapter |
| P15 daily | 13:00 | `DataManager` | works through the adapter |

Portfolio alerts and price alerts also use `DataManager`. P19 polling and the P20 risk check need live prices and stay as they are. P18 is switched off.

**Consequence:** the evening jobs must start after the store is complete, at about 23:00 UTC or later (the job takes about 25 minutes on the PC; the Pi is not measured yet). Results would still be ready before the US market opens. P21 orders execute at 14:35 and 14:45 UTC, so they are not affected.

### Licence questions

Answered by the owner on 30 December 2026: Alpaca data may be stored locally and used to train local models; FMP data may be kept after cancelling.

## 12. Phase 1 results (30 December 2026)

Measured on a test store on the PC. Nothing has run on the Pi.

| Item | Result |
|---|---|
| Fill 5 October to 29 December | 60 sessions, 782,398 bars, about 13,200 securities; Alpaca part 2.5 minutes |
| Normal night | 24.6 minutes, nearly all of it Yahoo; no rate limit; 11,908 of 11,908 common shares and ETFs checked |
| Coverage | lowest day 98.86% (24 December, half day) |
| Doubtful securities | 22 open cases for 19 tickers expected in a new store; none from the nightly price comparison |

### Accuracy

**Against Yahoo:** on a normal day 0 or 1 of about 7,300 closes differ by more than 0.3%.

**Against EODHD, to 18 December:** 583,012 bars of 11,005 securities. 98.78% of the closes agree within 0.1%; 1,771 (0.30%) differ by more than 1%:

| Cause | Bars |
|---|---|
| EODHD rounds to a cent | 807 |
| One constant ratio per ticker (EODHD apparently already restated) | 633 |
| No single cause found | 331 |

Of all 7,098 differing bars, Yahoo can decide 623 (it had data for only 7,400 tickers at that time): 603 for Alpaca, 20 for EODHD. The 20 look like the gap below.

### Known gap: missing closing trades at Alpaca

On 17 December about 50 closes are wrong by up to 7%, all of Nasdaq shares and mostly with tickers from I to L. On 29 December it is 19, all with A or B. The narrow range of letters points to a gap in one part of the Nasdaq feed. Reading 29 December again an hour later returned the same values. The job reports such a day once. For the shares that differ, `MarketStore.prices` returns Yahoo's close with a flag (owner's decision); both source files stay as delivered.

### Open cases

- **Split does not fit the price:** SLTE, AVZO, TRUG
- **Jump without a known split:** OMSW (three times)
- **Spin-off value to confirm:** CRESY, HAFN, IP, JAGX, MSGK, SKYD, SNTI, TORO
- **Differs from the FMP history:** AXTQ, AXTX, BC.PRC, FHIL, OUSL, QCJL, SKYD, XNDX

### Error found and fixed at the end

A jump within 5 days of a known split was explained with that split, which was then counted twice (RETO, SMX). A split from Yahoo now has to fall on the day of the jump and must not be known already. If Alpaca reports it later, only Alpaca's row counts. Replayed for all 145 jumps since October: 141 are real moves, 1 split is added (AVRX, unknown to Alpaca), 3 stay open. The test stores were filled before this fix; the Pi starts with a new one.

### First fill on the Pi (30 December 2026)

29 minutes. All 782,398 Alpaca bars equal those of the PC. Yahoo refused requests after about 9,900 of 11,909 tickers, and the job reported success anyway. Now refusals are recognised, and a normal night asks Yahoo for 3,000 tickers in rotation. About 2,000 tickers lack Yahoo's bars from 5 October to 22 December; Alpaca's are complete.

### Not tested yet

- A complete new fill with the final code (its parts were tested separately)

- Completeness of Alpaca at 22:15 UTC (needs several evenings)
- Real Telegram and email message
- Run time and memory on the Pi
