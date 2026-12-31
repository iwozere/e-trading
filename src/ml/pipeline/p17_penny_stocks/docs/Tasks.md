# Tasks

## Implementation Status

### ✅ COMPLETED FEATURES
- [x] Stages 1–7: universe, market data, technicals, short squeeze, dilution, scoring, reporting
- [x] Stage 5.5 CatalystAgent (8-K items from the shared daily 8-K index + phrases from the 8-K text cache)
- [x] Stage 8 Tier A/B email via the notification service
- [x] Survival filter actually narrows the universe (cash runway, debt/cash)
- [x] `backtest.py` best-case backtest; `strategy_sim.py` stop/trailing simulator + Optuna (spec §15.0–15.1)
- [x] Extension gate - already-run names capped at Tier C, never EXPLOSIVE (2026-11-06, spec §11.1)
- [x] Pre-breakout setup score, shadow mode + signal-ledger `p17_setup` stream (2026-11-06, spec §11.2)
- [x] `replay.py` point-in-time replay with forward returns (2026-11-06)
- [x] OHLCV always re-downloaded (no stale or partial intraday bars from the shared cache), no look-ahead past
  `target_date` (2026-11-07, CR-2026-11-06 §5)
- [x] Stage 5.6 FilingsAgent - Form 4 buys/sells/clusters + fresh 13D/G from the P15 cache, annotation only
  (2026-11-07, CR-2026-11-06 §6)
- [x] Stage 5.7 KestrelCalendarAgent - next scheduled catalyst column (live runs only)
- [x] Email "Watch — fresh 13G filings" section + signal-ledger `p17_fresh_13g` stream
- [x] DilutionAgent 8-K penalties read the submissions `items` codes (3.03 → reverse split, 3.02+2.03 →
  convertible, 3.02 alone → warrants/PIPE); the old keyword match read a `description` field EDGAR does not
  serve, so these three penalties never fired in any prod run before 2026-12-27
- [x] CatalystAgent phrases read 8-K text (P15 `edgar_8k_text`, backfilled from 2024-11-01) instead of the index
  `description`, which matched only 46 of 142,615 prod 8-Ks, mostly company names (2026-12-27); financing
  press releases no longer score as catalysts

### 🔄 IN PROGRESS
- [x] Deploy the extension gate to the Pi (2026-11-07)
- [ ] Deploy the OHLCV freshness fix; confirm the log shows one full batch download and few/no lagging tickers
- [ ] Confirm the first gated runs (fewer Tier A/B emails, `extended=` / `setups=` in the `Result:` log line)
- [ ] Watch the signal-ledger scorecard for `p17_tier_ab` (gated) and `p17_setup` once ≥ 20 cohorts mature
- [ ] Deploy filings/calendar stages + 13D/G cache fix; backfill empty 13D/G days and the Form 4 gaps
- [ ] Decide on a 13G score weight once `p17_fresh_13g` has ≥ 20 matured cohorts

### 🚀 PLANNED ENHANCEMENTS
- [ ] Kestrel catalysts point-in-time history (needed before calendar events can carry score weight)
- [ ] Intraday trigger: P19 alerts when watchlist names cross time-of-day-normalised RVOL + price levels
- [ ] Two-tier universe: looser liquidity (median volume / ~$300–500k dollar volume, pre-jump market cap & float) for
  the watchlist, strict liquidity only for the actionable alert
- [ ] Strategy automation resume point (spec §15.2): walk-forward, paper trading, gap-risk model

## Technical Debt
- [ ] Shared UnifiedCache stores partial intraday daily bars for every pipeline that reads it during market hours
  (P17 now bypasses it; other readers are still exposed) — consider a "complete after close" marker in the cache
- [ ] Tier A practically never fires (spec §24.5 calibration decision still open)
- [ ] `ReportingAgent.get_alert_candidates` and `P17AlertConfig.min_alert_score` are unused

## Known Issues
- Kestrel `k20_catalysts` never marks past events `passed` and has duplicate earnings rows (agent filters past
  dates itself).
- Until 2026-12-31 up to 24% of the universe was missing from the snapshot on days when Yahoo refused requests (5,184 of
  6,851 tickers on 2026-12-29), without a log message. The download now pauses and asks again; the log line
  `Yahoo snapshot:` shows how many stayed unanswered. 2-5% have no usable data at Yahoo even on good days.
- Replay is limited to tickers that passed the universe filters on each day (only those rows are saved).
- Sample sizes are small (20 gated episodes over 6 months); treat the gate result as encouraging, not proven.

## Testing Requirements
- [x] Unit tests for scoring (incl. extension gate and setup), technicals (incl. setup features), replay helpers,
  notification, catalyst, config, pipeline, backtest, strategy sim
- [x] Tests for refused Yahoo requests in the universe download (`tests/test_universe_agent.py`)
- [x] Tests for the OHLCV freshness rule (`tests/test_market_agent.py`)
- [x] Tests for filings / Kestrel agents, watch email, filing signals (`test_filings_agent.py`,
  `test_kestrel_calendar_agent.py`, `test_notification_agent.py`, `test_scoring_agent.py`)

## Documentation Updates
- [x] README / Requirements / Design / Tasks (2026-11-06)
- [ ] Update spec §24 calibration backlog once the Tier A decision is made
