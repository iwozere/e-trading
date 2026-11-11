# Event Bench

## Overview
Research harness for quickly screening trading setups (book chapters, academic anomalies) on the FMP vintage before
anything is built as a pipeline. Each event gets fixed-horizon forward returns (5/21/63/126 sessions, entry at the
next open, P24 cost tiers) and is compared with:

- the **equal-weight eligible universe** entered on the same open (`xs_<h>` = excess return), and
- the **bare event** it is built from (paired month-block bootstrap of the difference).

This applies the main lesson from P24, where the indicator stack added nothing over "buy every 40% drop": always test
whether the filters add anything over the raw event.

## Features
- Point-in-time universe (P24 eligibility: ≥ $1 as traded, ≥ $1M median dollar volume, 90% non-zero volume days)
- Delisted securities included; a delisting before the horizon exits at the last close
- Periods: `upper_bound` 2012–2021 (survivor-biased, information only), `train` 2022–2023, `holdout` 2024+
  (rows produced only with `--holdout`, once, for frozen setups)
- First setup family: book ch. 12 (RESHE filter + three earnings-report patterns)
- Calendar-time portfolio check of a setup: equal-weight open lots vs its control and ETFs, plus a slot book in the
  signal-ledger convention (40 slots, one per symbol, idle slots in VT)

## Quick Start
```bash
# smoke run
.venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_event_bench.py --symbols AAPL MSFT --workers 1 --run-id smoke
# full run (train + upper bound)
.venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_event_bench.py --run-id <id>
# rebuild the report after editing setups in report.py
.venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_event_bench.py --report-only results/event_bench/<id>
```
Output in `results/event_bench/<run_id>/`: `events.parquet` (one row per event, all features and returns),
`universe_daily.parquet`, `report.md`, `manifest.json`, `errors.csv`.

```bash
# calendar-time portfolio check of one setup from an existing run (~2 min)
.venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_portfolio.py --run-dir results/event_bench/<id> --setup E0_all+RESHE
```
Writes `portfolio_<setup>/report.md` and `daily.parquet` into the run directory.

```bash
# earnings-call text-change setups (features cached once per vintage, ~10 min the first time)
.venv/Scripts/python.exe src/ml/research/event_bench/jobs/run_transcripts.py --run-dir results/event_bench/<id>
```
Writes `report_transcripts.md` and `events_transcripts.parquet` (train + upper bound only).

## Integration
- `src.data.fmp_pipeline` — vintage reader (`FmpStore`)
- `src.ml.pipeline.p24_falling_knife` — daily bar preparation, universe/eligibility, cost model, bootstrap statistics

## Configuration
All thresholds live in `config.py` (`BenchConfig`). Data root defaults to `D:/data-cache/fmp-data`.

## Related Documentation
- [Requirements](docs/Requirements.md)
- [Design](docs/Design.md)
- [Tasks](docs/Tasks.md)
