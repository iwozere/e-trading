# Market data store

## Overview
Raw daily prices of all US listings, plus one table of splits, dividends and other events. Prices are stored as traded
and never rewritten after a split; adjusted prices are calculated when reading. Overall design and migration plan:
[docs/market-data-store-design.md](../../../docs/market-data-store-design.md).

State: phase 1. The job works; **no pipeline reads from the store yet**.

## Features
- Raw daily bars from Alpaca, one Parquet file per session; missed evenings are filled automatically
- Splits, dividends, spin-offs and ticker changes; each split is checked against the prices
- A security keeps its id when its ticker changes
- Yahoo as second source: its bars are stored and compared
- Doubtful tickers are held back; Telegram and email ask for a decision when the job cannot settle a case

## Quick Start
```
cli.py init         # once, on the writer machine: ticker table and fill from the end of the FMP vintage
cli.py run          # every evening (job "Market Data Store Daily")
cli.py status       # last sessions and holds
cli.py holds        # doubtful tickers, with the meaning of accept and reject
cli.py accept 12
cli.py validate     # compare with EODHD
cli.py test-alert   # Telegram and email test
```

```python
from datetime import date
from src.data.market_store import holds
from src.data.market_store.config import default_store_root
from src.data.market_store.store import MarketStore

store = MarketStore(default_store_root())
bars = store.prices(date(2026, 12, 1), date(2026, 12, 29))
bars = bars[~bars["security_id"].isin(holds.held_ids(store.holds()))]
```

## Integration
- `src.data.fmp_pipeline` - history before 17 October 2026, security ids, price adjustment
- `src.data.pipeline` - schedule (`specs/market_store_specs.py`)
- `src.notification` - Telegram and email

## Configuration
`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `DATA_CACHE_DIR`. The store is `DATA_CACHE_DIR/market-store`.
Only the machine that ran `init` can write; a copy elsewhere is read-only.

## Related Documentation
- [Requirements](docs/Requirements.md)
- [Design](docs/Design.md)
- [Tasks](docs/Tasks.md)
