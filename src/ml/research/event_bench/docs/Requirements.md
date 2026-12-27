# Requirements

## Python Dependencies
- `pandas` >= 3.0, `numpy`, `pyarrow` (vintage parquet tables)
- `duckdb` (bulk daily reads through `FmpStore.bulk_daily`)
- `pandas_market_calendars` (via P24 `data`)

## External Dependencies
- `src.data.fmp_pipeline.datamanager_adapter.fmp_store` — read-only vintage access
- `src.ml.pipeline.p24_falling_knife.data` — `load_daily_batch` (flag filtering, split adjustment, raw columns)
- `src.ml.pipeline.p24_falling_knife.universe` — `Security`, `is_common_stock`, `eligibility_mask`, `median_dollar_volume`
- `src.ml.pipeline.p24_falling_knife.config` — `CostModel`, `UniverseParams`
- `src.ml.pipeline.p24_falling_knife.validation` — month-block bootstrap CIs
- `src.notification.logger`

If P24 is ever removed, move these helpers to a shared module first.

## External Services
None: works offline on the FMP vintage (`events/earnings`, `fundamentals/balance_sheet`, `prices/1d`).

## System Requirements
- Full universe run: process pool (`cpu_count − 1` workers), a few GB of RAM, a few minutes to tens of minutes.

## Security Requirements
None (no credentials, read-only data).

## Performance Requirements
Research tool; a full run should finish within an hour so that many setups can be screened per day.
