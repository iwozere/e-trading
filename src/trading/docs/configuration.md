# Trading Bot Configuration (Current)

This document describes the effective config shape consumed by `StrategyInstance` and `BaseTradingBot`.

Ready-to-copy example file:

- `config/trading/example_current_paper_bot.json`
- `config/trading/example_current_live_ibkr_bot.json`

## Minimal bot manifest

```json
{
  "id": "101",
  "name": "BTC paper bot",
  "user_id": 12,
  "enabled": true,
  "symbol": "BTCUSDT",
  "broker": {
    "type": "binance",
    "trading_mode": "paper",
    "cash": 10000
  },
  "strategy": {
    "type": "CustomStrategy",
    "parameters": {}
  },
  "data": {
    "data_source": "binance",
    "symbol": "BTCUSDT",
    "interval": "1h",
    "lookback_bars": 500
  },
  "notifications": {
    "position_opened": true,
    "position_closed": true,
    "error_notifications": true,
    "email_enabled": true,
    "telegram_enabled": true,
    "notify_email": null,
    "notify_telegram_chat_id": null
  }
}
```

## Key sections

- `broker`
  - `type`: broker adapter type (`binance`, `ibkr`, `backtrader`, etc.)
  - `trading_mode`: `paper` or `live`
  - `cash`: starting balance for paper/backtest-style modes
- `strategy`
  - `type`: registered strategy class key
  - `parameters`: strategy-specific payload
- `data`
  - runtime feed parameters used by `DataFeedFactory`
- `notifications`
  - `position_opened` / `position_closed`: owner trade alerts
  - `error_notifications`: owner error alerts
  - `email_enabled` / `telegram_enabled`: channel gating
  - `notify_email` / `notify_telegram_chat_id`: direct target overrides

## Live trading settings

Only read when `broker.trading_mode` is `live` (paper bots simulate fills and never call the broker).

```json
{
  "broker": {
    "type": "ibkr",
    "trading_mode": "live",
    "live_trading_confirmed": true,
    "risk_management": {"max_position_size": 5000, "max_daily_loss": 500, "risk_per_trade": 0.01},
    "live_limits": {
      "kill_switch_file": "/home/pi/e-trading/KILL_SWITCH",
      "max_order_notional": 5000,
      "max_daily_notional": 20000
    }
  },
  "trading": {"order_type": "market", "order_timeout_s": 60, "order_poll_s": 0.5}
}
```

- `broker.live_limits` (checked by the broker right before a live order is sent):
  - `kill_switch_file`: while this file exists every live order is refused (`touch` to halt, delete to
    resume, no restart). `TRADING_KILL_SWITCH=1` in the environment does the same.
  - `max_order_notional` / `max_daily_notional`: caps per order and per UTC day. With a cap set and no
    price known for the order, the order is refused.
- `trading`:
  - `order_type`: `market` (default) or `limit` at the signal price.
  - `order_timeout_s`: how long the bot waits for a final order state; the unfilled rest is cancelled.
- `risk_management` is passed to `RiskController` (`risk_per_trade`, `max_position`, `max_portfolio_exposure`, ...).

Behaviour:

- The broker is connected at startup; the bot's open position is compared with the broker's and a
  mismatch raises an error alert (never auto-corrected).
- Positions and P&L use the broker's fill size and price, not the signal's. A rejected or unfilled
  order records nothing. A partly filled exit keeps the rest open and raises an error alert.
- A sell always closes the whole position. Exits are never blocked for being profitable; only
  malformed exits (size above the position, zero size/price) are refused.
- One order at a time per bot; a signal arriving while an order is in flight is skipped.
- IBKR: contracts are qualified (`qualifyContracts`) before ordering; the order's `orderRef` carries a
  unique client id, working orders are re-attached on connect, and an order whose `orderRef` is already
  working is not sent twice.

## Notification routing rules

- Trade alerts: owner only
- Lifecycle alerts: owner only
- Error alerts:
  - owner if `error_notifications=true`
  - admins always

Owner target resolution:

1. `notifications.notify_*`
2. `TRADING_NOTIFY_EMAIL` / `TRADING_NOTIFY_TELEGRAM_CHAT_ID`
3. DB lookup via `user_id`

## Notes

- `symbol` should align across top-level `symbol`, `data.symbol`, and strategy assumptions.
- In paper mode, no live broker order is placed, but trades are persisted and notifications are still emitted.
