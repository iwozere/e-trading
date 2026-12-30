# Design

## Purpose
One place for US daily prices. It replaces the per-ticker cache, whose adjusted prices end up on different bases when a
stock splits between two downloads.

## Architecture
| Module | Task |
|---|---|
| `alpaca_client` | requests, pacing, retries, page tokens |
| `identity` | security ids and tickers over time |
| `events` | Alpaca's records in one table; duplicates; changes and withdrawals |
| `checks` | splits against prices, jumps, spin-offs, coverage |
| `crosscheck` | Yahoo download, comparison, settling doubts |
| `holds` | doubtful securities and decisions |
| `alerts` | messages, open positions |
| `job` | order of the steps |
| `store`, `schemas` | files and table layouts |
| `validate` | comparison with EODHD |

## Data Flow
1. Read events, apply ticker changes.
2. Read bars of the last 5 sessions, or from the first incomplete one.
3. Check splits, spin-offs and overnight jumps.
4. Read Yahoo, store its bars, compare closes, settle doubts.
5. Save holds, mark sessions complete, send alerts.

## Design Decisions
- **Event window.** Alpaca filters events by *processing* date. Dividends are processed on their payment date, often
  weeks after the ex-date. The job therefore asks from 10 days back to 400 days ahead.
- **Ticker changes.** Alpaca returns the full history under the new ticker, so only the ticker table changes. A new
  ticker whose bars equal those of a vanished one is the same security, even without an announcement.
- **A split must fit the price.** Tolerance: half of the split (logarithmic), at most a factor of two. Ratios below 1.2
  cannot be seen in one night's prices and are accepted.
- **What the job settles alone**
  - a jump that fits a split at Yahoo on that day, not known from Alpaca: the split is added; it gives way if Alpaca reports it later
  - a jump without a split, with the same closes at Yahoo: a real move
  - an announced split that neither the prices nor Yahoo show: rejected; if it happens later, it appears as a jump
  - payout rights and warrants without visible effect on the price: accepted
- **Yahoo in rotation.** Yahoo refused requests after about 9,900 tickers (Pi, 30 December 2026), and other pipelines need
  it in the same hour. The job asks for 3,000 tickers a night: doubts and open positions first, then those checked longest
  ago. Everybody is checked every 4 nights, within the 5 sessions that are read again, so no day is missing.
- **yfinance hides refused requests.** It logs them and returns the rest; the downloader turns that into an error.
- **Yahoo's split list and prices can disagree.** It may list a split before it restates the older prices, or restate them
  the evening before. Bars that are off by exactly one split ratio are corrected before they are stored. Yahoo also
  restates prices for spin-offs; those stored bars stay restated (example: IP before 2026-12-07).
- **Price differences** hold a security only if most of the last 5 closes differ by over 2%, or the newest by over 10%.
  Many small differences on one day mean that Alpaca lacks closing trades: reported once, nobody is held.
  `MarketStore.prices` then returns Yahoo's close for the shares that differ (owner's decision), marked with a flag. Both
  source files stay as delivered; the choice is in `closes.parquet` and is dropped if Alpaca corrects the day.
- **Decisions by a person are final.** Later downloads do not change them. Accepted price differences expire after 30 days.
- **Warrants, rights and units** are stored but not checked for jumps, because they double at fractions of a cent.
- **Coverage** counts only securities that traded in each of the previous three sessions. Rarely traded ones would
  otherwise look like missing data.
- **One file per session**, not merged by month: about 0.5 MB each.

## Integration Patterns
Readers check `MarketStore.is_complete(day)` and leave out `holds.held_ids(store.holds())`. A reader never downloads.
