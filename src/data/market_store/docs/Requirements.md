# Requirements

## Python Dependencies
- `pandas`, `numpy`, `pyarrow` - tables and Parquet files
- `requests` - Alpaca REST API
- `yfinance` - second source
- `pandas_market_calendars` - NYSE sessions and half days
- `sqlalchemy` - open positions, for urgent alerts

## External Dependencies
- `src.data.fmp_pipeline` - `FmpStore` (`init`), `yfinance_to_raw`, atomic writes and the writer lock
- `duckdb` (`requirements-fmp-reader.txt`) - only for `cli.py init`, which reads the FMP vintage
- `src.data.downloader.yahoo_data_downloader` - `get_unadjusted_history`
- `src.data.eodhd_pipeline` - `EodhdStore`, only for `validate`
- `src.data.db` - trade ledger, Kestrel and bot positions
- `src.notification` - logger and `NotificationServiceClient`

## External Services
- Alpaca, free plan: 200 requests a minute; the job stays below 150. Data newer than 15 minutes is refused.
- Yahoo through `yfinance`: unofficial, can throttle. The job then finishes without the missing comparisons.
- Licence: Alpaca allows personal, non-commercial use. Never publish the data or add it to git. The owner confirmed on
  30 December 2026 that local storage and training local models are allowed. Alpaca rows are in their own folder
  (`source=alpaca`), so they can be deleted completely.

## Performance Requirements
- Complete before the evening pipelines read (from phase 3: about 23:00 UTC)
- See `Design.md` for measured times
