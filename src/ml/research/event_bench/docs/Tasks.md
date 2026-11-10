# Tasks

## Implementation Status

### ✅ COMPLETED FEATURES
- [x] Forward returns, costs, delisting truncation, suspect flags, equal-weight universe benchmark
- [x] Earnings-date cleaning (period-end dates, weekends, duplicates) and point-in-time RESHE
- [x] Book ch. 12 setups: R_up, R_up_brk, T1, R_dn, T2, GAPDN, T3, each also with RESHE
- [x] Report with month-block CIs vs universe and vs control
- [x] First full run on vintage 2026-10 (train + upper bound)

### 🚀 PLANNED ENHANCEMENTS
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
