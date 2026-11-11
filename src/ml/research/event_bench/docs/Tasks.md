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

- [x] Calendar-time portfolio check of E0_all+RESHE (`run_portfolio.py`, report in
  `20261110-ch12-holdout/portfolio_E0_all_RESHE/`). Equal weight of open lots (~35 open), active return vs the
  bare-report portfolio: UB +3.8%/yr (t 1.3), train +11%/yr (t 1.6), holdout +22%/yr (t 1.9); holdout CAGR +37% vs
  bare reports +11%, VT +20%, IWM +15%; beta 0.8–1.4, max DD −40% (UB), −28% (train), −22% (holdout).
  Without the 5 best holdout symbols +30% CAGR, without the 10 best +15% (≈ IWM): the edge sits in ~10 of 76 names.
  Slot book (40 slots, VT fill, mean 25 held): 2024+ +23.6% CAGR vs VT +18.4% (active +4.7%/yr, t 1.1);
  2012–2021 ≈ RSP/SPY; 2022–2023 +2.1% vs VT 0%. Consistent sign, no period individually significant.

- [x] Earnings-call text-change features without LLM (`run_transcripts.py`, run 20261110-ch12,
  `report_transcripts.md`; 249k calls, 83–85% of reports matched). 126 sessions, vs all reports with a call:
  - `TX_sim_prev_q1` (changers): train −3.2% (CI −4.7…−1.4), UB −0.7% (n.s.; −0.3% significant at 5 sessions).
  - `TX_sim_prev_q5`: train +1.4% (CI +0.3…+2.4), UB +0.6% (CI +0.1…+1.1).
  - `TX_sim_yoy_q5`: train +2.1% (CI +1.3…+2.9), UB +0.5% (n.s.).
  - `dsim` (change vs own habit): nothing.
  Not a size effect: q1→q5 rises within each dollar-volume tercile; OLS with size, reaction and length keeps
  q1 at −3.3% (train) / −0.8% (UB). Holdout NOT run; candidates to freeze: `TX_sim_prev_q1`, `TX_sim_yoy_q5`.

### 🚀 PLANNED ENHANCEMENTS
- [ ] Holdout of the frozen transcript setups (owner decision)
- [ ] LLM transcript scoring only if the text-change effect survives the holdout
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
