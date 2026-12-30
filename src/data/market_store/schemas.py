"""Table layouts of the market data store."""

from __future__ import annotations

import pyarrow as pa

_UTC = pa.timestamp("us", tz="UTC")

BARS = pa.schema([
    ("security_id", pa.int64()), ("date", pa.date32()), ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()),
    ("close", pa.float64()), ("volume", pa.float64()), ("vwap", pa.float64()), ("trade_count", pa.float64()),
    ("source", pa.string()), ("flags", pa.int32()), ("ingested_at", _UTC),
])
#: Replaced bars: the old row plus when and by what it was replaced.
CORRECTIONS = pa.schema([*BARS, ("new_open", pa.float64()), ("new_high", pa.float64()), ("new_low", pa.float64()),
                         ("new_close", pa.float64()), ("new_volume", pa.float64()), ("replaced_at", _UTC)])
#: Closes taken from Yahoo on days when Alpaca lacks closing trades.
CLOSES = pa.schema([("security_id", pa.int64()), ("date", pa.date32()), ("close_alpaca", pa.float64()), ("close_yahoo", pa.float64()), ("decided_at", _UTC)])
#: One row per security and ticker period; the current ticker has no ``valid_to``.
SYMBOLS = pa.schema([
    ("security_id", pa.int64()), ("symbol", pa.string()), ("valid_from", pa.date32()), ("valid_to", pa.date32()),
    ("name", pa.string()), ("exchange", pa.string()), ("listed", pa.bool_()), ("origin", pa.string()), ("base_symbol", pa.string()),
])
EVENTS = pa.schema([
    ("event_id", pa.string()), ("security_id", pa.int64()), ("symbol", pa.string()), ("type", pa.string()), ("subtype", pa.string()),
    ("ex_date", pa.date32()), ("process_date", pa.date32()), ("numerator", pa.float64()), ("denominator", pa.float64()),
    ("amount", pa.float64()), ("currency", pa.string()), ("child_symbol", pa.string()), ("rate", pa.float64()),
    ("source", pa.string()), ("status", pa.string()), ("reason", pa.string()), ("decided_by", pa.string()), ("ingested_at", _UTC),
])
HOLDS = pa.schema([
    ("hold_id", pa.int64()), ("key", pa.string()), ("security_id", pa.int64()), ("symbol", pa.string()), ("kind", pa.string()),
    ("detail", pa.string()), ("event_id", pa.string()), ("event_date", pa.date32()), ("numerator", pa.float64()),
    ("denominator", pa.float64()), ("opened_session", pa.date32()), ("last_session", pa.date32()), ("nights", pa.int64()),
    ("status", pa.string()), ("alerted_at", _UTC), ("closed_at", _UTC), ("closed_by", pa.string()),
])
