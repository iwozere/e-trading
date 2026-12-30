# Architecture review: downloaders, DB layer, trading framework

30 December 2026. Base: main at `3bc51e3c` plus the uncommitted changes in the working tree. No code was changed.

Evidence labels: **[run]** = reproduced by running code. **[read]** = found by reading the code only.

## Verdict

| Area | State | Main point |
|---|---|---|
| Trading framework | **Not ready for paper or live use** | In the bot's signal mode the strategy opens positions but never closes them. Open positions are also lost on restart. |
| Downloaders and price cache | Works, but stores wrong prices without noticing | The cache mixes prices from before and after a split. One damaged file can erase most of a year. |
| DB layer | The strongest of the three | Clean structure, models match migrations. An empty database cannot be built from the migrations. |

The common cause is that errors turn into normal-looking results: an empty list, `True`, a partial series. The 29 December production review found the same pattern.

## 1. Trading framework

### Critical

**T1. The strategy never exits. [run]**
`CustomStrategy` checks its exit rule only when Backtrader reports a position (`src/strategy/custom_strategy.py`, `_execute_strategy_logic`). In signal mode it sends signals instead of Backtrader orders, so that position stays 0. `StrategyInstance` always uses signal mode (`src/trading/strategy_instance.py:389`), for paper and live.
Same strategy, same 200 bars: classic backtest 10 buys and 10 sells; signal mode 10 buys and **0 sells**.
Backtest results therefore say nothing about how the bot behaves.

**T2. Repeated buys, with only the last one tracked. [run]**
The Backtrader callback calls `execute_trade` directly and skips the "already in position" check in `process_signals`. Three buy signals sent three orders; the bot tracked 5 units instead of 15.

**T3. Open positions are lost on restart. [run]**
`TradingBotService.get_open_trades` compares the integer `bot_id` from the DB with the string ID the bot passes (`src/trading/services/trading_bot_service.py`). They never match, so nothing is restored. The next buy signal bought again on top of the existing position. Reconciliation does report the mismatch, but trading continues.

**T4. A DB error after a fill leaves an untracked position. [run]**
The order is filled first, then the trade is written, then the position is stored in memory. If the write fails, the bot believes it is flat and buys again on the next signal.

### High

- **T5. Risk settings are not applied. [run]** The bot reads `stop_loss_pct` from the top level of its config, but `StrategyInstance` puts it under `risk_management`. The 2% default always applies. With 1% risk per trade this caps a position at 50% of equity, whatever the manifest says. Manifests also use percent (3.0) where the code expects a fraction (0.03).
- **T6. Drawdown and trailing-stop controls are never called. [read]** `drawdown_check` and `real_time_adjustments` have no callers, and `max_drawdown_pct` and `max_exposure` are stored but unused.
- **T7. Notional caps can block an exit. [read]** `check_live_order_guard` treats buys and sells alike. The daily total is held in memory per broker object, so it resets on restart and is not shared between bots.
- **T8. The bot goes blind after a feed reconnect. [read]** `_monitor_data_feed` stops the old feed and creates a new one, but Backtrader stays attached to the old one. The heartbeat continues, so the bot looks healthy.
- **T9. Endless restarts. [read]** An engine crash does not raise `error_count`, and a successful start resets it, so the limit of 3 attempts does not apply.

### Medium

- P&L leaves out the entry commission. **[read]**
- The `trading_positions` table is never written by the bot, yet crash recovery reads it. The recovered data is not used anywhere. **[read]**
- In live mode, Backtrader sizes orders from the configured paper balance, not the account. **[read]**
- `state.json` is not written atomically. **[read]**
- Tests write to the real `logs/json` files. **[run]**

## 2. Downloaders and price cache

### Critical

**D1. Prices from before and after a split are mixed. [run]**
Yahoo prices are adjusted at download time. The cache keeps old rows and only downloads the missing dates, so after a split the old rows stay on the old basis. A simulated 4:1 split gave a false -75% day. Nothing in `src` detects this for the shared cache.
Production check after the cache reload of 30 December (read-only): **22 of 498 comparable stocks that split in 2026 have 2025 and 2026 prices on different bases**, for example BRTX, CAPS and DKI. For BRTX and CAPS, Yahoo itself serves the broken series, so a new download does not repair them.
Correction: the first version of this report counted 106 symbols with split-like jumps. That scan ran while the cache was being reloaded and partly described old files.
Most exposed: P17, P24 and Kestrel, which work with small stocks, sharp falls and long averages.

**D2. One unreadable file erases the year. [run]**
If a year file cannot be read, `put()` treats it as missing and overwrites it with the new rows only. A truncated file went from 237 rows to 8, and `put()` returned `True`. The gap check may download the data again, except for delisted stocks.

### High

- **D3. Up to 8 days of stale data counts as fresh. [run]** A request up to 30 December returned data ending 22 December with no download and no warning. P24 and Kestrel each needed their own workaround. The stricter check, `_get_cached_data`, has no callers.
- **D4. Time zones are mixed. [run]** `_normalize_ohlcv` drops the zone without converting: 09:30 New York became 09:30 instead of 14:30 UTC. Yahoo single downloads and Alpaca convert themselves; any provider that does not is stored wrongly.
- **D5. Rate limits are per object. [read]** Up to 10 scheduler jobs run at once, each with its own limiter, and 44 modules outside `src/data` import downloaders directly and bypass the limiter in `DataManager`.
- **D6. Parallel jobs can overwrite each other's cache updates. [read]** Read, merge and write happen without a lock. Each write is atomic, the sequence is not. The shared `symbols.json` is rewritten in full on every `put()`, and not atomically.

### Medium

- **"No data" and "failed" look the same. [read]** Most downloaders return `None`, `[]` or an empty frame for both.
- **The retry on `get_ohlcv` does not work. [run]** Errors are caught inside, so a network error gave 1 call, not 3.
- **Finnhub has its own `RateLimitException`. [run]** `DataManager` does not recognise it and treats it as a general error.
- **The base class does not fit. [read]** More than a dozen downloaders (EDGAR, FRED, CBOE, GDELT, ...) must implement `get_ohlcv` only to say they have no prices.
- **Unused code. [read]** `advanced_caching`, `file_based_cache` and `performance_optimization` in `src/data/utils` are used only by tests, and `data_downloader` by nothing.

## 3. DB layer

### What is good

- One engine, repositories, services, and one transaction per operation. Almost no code bypasses it.
- Money columns are `Numeric`, not float.
- `alembic check` finds no difference between models and migrations. **[run]**
- 149 DB tests pass on a real Postgres. **[run]**

### High

- **B1. An empty database cannot be built from the migrations. [run]** `alembic upgrade head` fails with `relation "job_schedule_runs" does not exist`. Recovery depends on a backup, or on `create_all` plus `stamp head`. CI builds its schema from the models, so it never sees this.
- **B2. Trading times depend on the server's time zone. [run]** `trading_trades`, `trading_positions` and `trading_bots` use columns without a zone, while the code writes UTC. On this machine (Europe/Berlin) 07:50 UTC was stored as 08:50. The daily P&L query assumes UTC. I did not check the Pi's setting.

### Medium

- **B3. Connection limits. [read]** Each process may open 30 connections and the scheduler runs up to 10 jobs. Postgres here allows 100 **[run]**. There is no statement timeout and no application name to show who holds a connection.
- **B4. `create_all` runs when the API and the notification bot start. [read]** A new model can create its table before its migration runs, which then fails.
- **B5. The DB layer depends on layers above it. [read]** `trading_service` imports from `src.trading`, and the notification and P22 repositories import from their feature modules. Every transaction also creates all repositories, including those of parked pipelines.

## 4. Tests

| Group | Result | In CI |
|---|---|---|
| `src/trading` | 138 passed | yes |
| `src/data/db/tests` | 149 passed | yes |
| `src/strategy` | 193 passed, **4 failed** | **no** |
| `src/data` (offline selection) | 45 passed, 1 failed | **no** |

- The `src/data` failure is timing: that file passed (8 of 8) when run with less load.
- The strategy failures are real: OBV, SuperTrend and two RSI/Ichimoku tests.
- I did not run the downloader tests, or `src/data` tests that may call live services.
- The trading tests pass despite T1 to T4 because they replace the strategy and the repository with stand-ins. No test covers the full path from strategy to broker to DB and back.

## 5. Target design

1. **One owner for positions.** The bot's own record, built from fills, is the truth. The Backtrader bridge reports that position, so entries and exits work the same in backtest, paper and live. This fixes T1 and T2 together.
2. **Record the order before sending it.** Save the intent with its client order ID, send, then save fills. After a restart, compare open intents with the broker and refuse new entries until both agree. This fixes T3 and T4.
3. **Store raw prices plus splits and dividends, adjust on read.** The FMP pipeline already does this (`src/data/fmp_pipeline/adjust`). Extend it to the shared cache.
4. **One gateway for provider calls**, with a rate limit shared between processes and three clear outcomes: data, no data, failed.
5. **Callers state how fresh data must be**, counted in trading days. Data that is too old is an error, not a silent result.

## 6. Order of work

| # | Action | Fixes | Size |
|---|---|---|---|
| 1 | Keep the bot off paper and live accounts until 2 to 4 are done | | none |
| 2 | Report the bot's position to Backtrader; block a buy while a position is open | T1, T2 | medium |
| 3 | Compare bot IDs as integers; stop entries when reconciliation finds a mismatch | T3 | small |
| 4 | Save the order intent first; keep a filled position in memory if the DB fails | T4 | medium |
| 5 | Full-path test: entry, restart, exit, with the real strategy class and a test DB | T1 to T4 | medium |
| 6 | Refuse to overwrite an unreadable cache file; set it aside and log an error | D2 | small |
| 7 | Build the raw price store with an events table (see `market-data-store-design.md`) | D1, D3, D6 | large |
| 8 | Repair or mark the affected symbols from a source other than Yahoo; stop raw fallback prices entering the adjusted cache | D1 | small |
| 9 | Replace the 8-day tolerance at the end of a series with a trading-day check | D3 | small |
| 10 | Read risk settings from `risk_management`, fix the units, let exits pass the caps, call the drawdown check | T5 to T7 | small to medium |
| 11 | Repair the base migration; build a DB from migrations in CI | B1 | medium |
| 12 | Move trading times to columns with a zone, after checking the Pi's time zone | B2 | small |
| 13 | Use small or no connection pools in batch jobs; add timeouts and application names | B3 | small |
| 14 | Add `src/strategy` and the offline `src/data` tests to CI; fix the 4 failures | | small |

Items 6 to 9 matter most today, because the price cache feeds pipelines that already run. Items 2 to 5 matter before the bot is used at all.

## Not covered

- IBKR and Binance were not tested against a real connection.
- I did not query the production database.
- The FMP, EODHD and Sharadar pipelines were not reviewed in depth.
- 16 symbols with generated "mock" prices in the production cache are still open from the production review.
