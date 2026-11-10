# Tasks

## Implementation Status

### ✅ COMPLETED FEATURES
- [x] Forward returns, costs, delisting truncation, suspect flags, equal-weight universe benchmark
- [x] Earnings-date cleaning (period-end dates, weekends, duplicates) and point-in-time RESHE
- [x] Book ch. 12 setups: R_up, R_up_brk, T1, R_dn, T2, GAPDN, T3, each also with RESHE
- [x] Report with month-block CIs vs universe and vs control
- [x] First full run on vintage 2026-10 (train + upper bound): run 20261110-ch12
- [x] Holdout run once on frozen setups (run 20261110-ch12-holdout), 126 sessions, xs vs universe:
  - E0_all+RESHE **passed**: +4.1% (CI +0.9…+7.6), +4.4% vs bare reports (n 171, 68 symbols); UB +2.2%, train +7.0%.
    Right-tail edge: median ≈ 0, without the top 5% winners ≈ −0.5%; 2025 ≈ 0.
  - R_up+RESHE failed (+2.7%, CI −7.1…+13.7, n 50); R_up_brk not significant (+2.2%, CI −0.5…+5.5);
    E0_all+REG (RE growth without the equity test) failed (+0.1%) → the equity condition carries the effect.

### 🚀 PLANNED ENHANCEMENTS
- [ ] Calendar-time portfolio check of E0_all+RESHE (concurrent positions, drawdown) before any P25 build
- [ ] Earnings-call transcript change scores (LLM) as an event feature (idea 1 after ch. 12)
- [ ] Insider cluster/opportunistic buying events (Form 4)
- [ ] Book ch. 1 volume breakout, ch. 2 ATR/CMF channel breakout as non-earnings event families
- [ ] Portfolio-level view (max positions, overlap) for surviving setups

## Technical Debt
- [ ] Shared helpers live in P24; move to a shared module if P24 is removed

## Known Issues
- Earnings dates before ~2021 are partly period-end dates; cleaning drops those, so early-year coverage is thinner
- No delisting returns in FMP: failures exit at the last traded close
- `epsEstimated` may not be strictly point-in-time

## Testing Requirements
- [x] Unit tests for returns, RESHE, features, setups (`tests/test_event_bench.py`)
