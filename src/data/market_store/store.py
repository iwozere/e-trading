"""
``MarketStore``: the files of the central market data store.

Layout under the store root::

    writer.json                               the only machine that may write
    bars/1d/source=<source>/date=<day>.parquet   raw daily bars, one file per session
    corrections/<run>.parquet                 bars a later download replaced
    closes.parquet                            closes taken from Yahoo on faulty days of Alpaca
    events/events.parquet                     splits, dividends, spin-offs, ticker changes, ...
    reference/symbols.parquet                 security ids and their tickers over time
    reference/sessions.json                   per session: complete or not, and the counts
    holds.parquet                             doubtful securities
    runs/<run>.json                           one report per run

Every file is replaced atomically, so a reader sees the old or the new version, never a partial one.
"""

from __future__ import annotations

import io
import json
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.fmp_pipeline.fsutil import atomic_write_bytes, exclusive_lock
from src.data.market_store import config, schemas
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

PRICES = ["open", "high", "low", "close"]
_VALUES = [*PRICES, "volume"]


class NotTheWriter(RuntimeError):
    """This machine must not write to the store."""


def utc_now() -> datetime:
    """Current UTC time."""
    return datetime.now(timezone.utc)


def empty(schema: pa.Schema) -> pd.DataFrame:
    """Return an empty frame with the columns of ``schema``."""
    return schema.empty_table().to_pandas()


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return the rows as plain dictionaries; missing values are None."""
    plain = frame.astype(object)
    return [{str(k): v for k, v in row.items()} for row in plain.where(plain.notna(), None).to_dict("records")]


def count_values(column: pd.Series) -> dict[str, int]:
    """Return how often each value occurs."""
    return {str(value): int(count) for value, count in column.value_counts().items()}


def _to_table(frame: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    columns = []
    for field in schema:
        values = frame[field.name]
        if pa.types.is_date32(field.type):
            days = pd.to_datetime(values)
            columns.append(pa.array([None if pd.isna(v) else v.date() for v in days], type=field.type))
        else:
            columns.append(pa.Array.from_pandas(values, type=field.type))
    return pa.Table.from_arrays(columns, schema=schema)


class MarketStore:
    """Reads and, on the writer machine, writes the store."""

    def __init__(self, root: Path, hostname: Optional[str] = None) -> None:
        """
        Args:
            root: Store root.
            hostname: This machine's name (default ``socket.gethostname()``).
        """
        self.root = root
        self.hostname = hostname or socket.gethostname()

    # --- writer -----------------------------------------------------------------------------------------------

    @property
    def initialised(self) -> bool:
        """True once ``claim`` has run."""
        return (self.root / "writer.json").exists()

    def claim(self) -> None:
        """Make this machine the writer of a new store."""
        self._write_json("writer.json", {"host": self.hostname, "since": utc_now().isoformat()})

    @contextmanager
    def writing(self) -> Iterator[None]:
        """
        Hold the writer lock.

        Raises:
            NotTheWriter: The store belongs to another machine, for example because this is a copy.
            DumpLocked: Another run holds the lock.
        """
        host = self._read_json("writer.json").get("host")
        if host != self.hostname:
            raise NotTheWriter(f"{self.root} is written by {host!r}, this is {self.hostname!r}")
        with exclusive_lock(self.root / "locks" / "writer.lock"):
            yield

    # --- bars -------------------------------------------------------------------------------------------------

    def bar_path(self, source: str, day: date) -> Path:
        """Return the file of one source and session."""
        return self.root / "bars" / "1d" / f"source={source}" / f"date={day.isoformat()}.parquet"

    def bars_on(self, source: str, day: date) -> pd.DataFrame:
        """Return the raw bars of one session (empty if there are none)."""
        return self._read(self.bar_path(source, day), schemas.BARS)

    def days(self, source: str) -> list[date]:
        """Return the sessions stored for ``source``, ascending."""
        folder = self.bar_path(source, date.min).parent
        return sorted(date.fromisoformat(p.stem.removeprefix("date=")) for p in folder.glob("date=*.parquet"))

    def bars(self, source: str, start: date, end: date) -> pd.DataFrame:
        """Return the raw bars of ``start`` to ``end`` (inclusive), sorted by security and date."""
        parts = [self.bars_on(source, day) for day in self.days(source) if start <= day <= end]
        parts = [part for part in parts if not part.empty]
        frame = pd.concat(parts, ignore_index=True) if parts else empty(schemas.BARS)
        return frame.sort_values(["security_id", "date"], ignore_index=True)

    def prices(self, start: date, end: date) -> pd.DataFrame:
        """
        Return the raw bars readers should use: Alpaca's, with Yahoo's close where Alpaca lacks closing trades.

        Such rows carry ``FLAG_CLOSE_FROM_YAHOO``; high and low are widened to include the close. The files of both
        sources stay as delivered (``bars``).
        """
        frame = self.bars(config.SOURCE_ALPACA, start, end)
        frame = frame.merge(self.closes()[["security_id", "date", "close_yahoo"]], on=["security_id", "date"], how="left")
        replaced = frame["close_yahoo"].notna()
        frame.loc[replaced, "close"] = frame.loc[replaced, "close_yahoo"]
        frame.loc[replaced, "high"] = frame.loc[replaced, ["high", "close"]].max(axis=1)
        frame.loc[replaced, "low"] = frame.loc[replaced, ["low", "close"]].min(axis=1)
        frame.loc[replaced, "flags"] |= config.FLAG_CLOSE_FROM_YAHOO
        return frame[schemas.BARS.names]

    def add_bars(self, source: str, day: date, new: pd.DataFrame) -> tuple[int, pd.DataFrame]:
        """
        Merge downloaded bars into a session's file.

        Rows missing from ``new`` stay. A row whose prices or volume differ is replaced and returned as a correction.

        Args:
            source: ``alpaca`` or ``yahoo``.
            day: The session.
            new: Bars of that session, one row per security.

        Returns:
            ``(rows added, corrections)``; the caller stores the corrections with ``save_corrections``.
        """
        old = self.bars_on(source, day)
        if old.empty:
            if not new.empty:
                self._write(self.bar_path(source, day), new.sort_values("security_id"), schemas.BARS)
            return len(new), empty(schemas.CORRECTIONS)
        both = old.merge(new[["security_id", *_VALUES]].rename(columns={c: f"new_{c}" for c in _VALUES}), on="security_id")
        differs = np.zeros(len(both), dtype=bool)
        for column in _VALUES:
            differs |= ~np.isclose(both[column], both[f"new_{column}"], rtol=1e-9, atol=1e-9, equal_nan=True)
        corrections = both[differs].assign(replaced_at=utc_now())
        added = new[~new["security_id"].isin(old["security_id"])]
        if added.empty and corrections.empty:
            return 0, corrections
        changed = corrections["security_id"]
        merged = pd.concat([old[~old["security_id"].isin(changed)], new[new["security_id"].isin(changed)], added], ignore_index=True)
        self._write(self.bar_path(source, day), merged.sort_values("security_id"), schemas.BARS)
        return len(added), corrections

    def save_corrections(self, run_id: str, corrections: pd.DataFrame) -> None:
        """Keep the replaced bars of one run."""
        if not corrections.empty:
            self._write(self.root / "corrections" / f"{run_id}.parquet", corrections, schemas.CORRECTIONS)

    # --- tables -----------------------------------------------------------------------------------------------

    def symbols(self) -> pd.DataFrame:
        """Return the ticker periods of all securities."""
        return self._read(self.root / "reference" / "symbols.parquet", schemas.SYMBOLS)

    def save_symbols(self, frame: pd.DataFrame) -> None:
        """Replace the ticker table."""
        self._write(self.root / "reference" / "symbols.parquet", frame.sort_values(["security_id", "valid_from"]), schemas.SYMBOLS)

    def events(self) -> pd.DataFrame:
        """Return all events."""
        return self._read(self.root / "events" / "events.parquet", schemas.EVENTS)

    def save_events(self, frame: pd.DataFrame) -> None:
        """Replace the events table."""
        self._write(self.root / "events" / "events.parquet", frame.sort_values(["ex_date", "security_id", "event_id"]), schemas.EVENTS)

    def closes(self) -> pd.DataFrame:
        """Return the closes taken from Yahoo."""
        return self._read(self.root / "closes.parquet", schemas.CLOSES)

    def save_closes(self, frame: pd.DataFrame) -> None:
        """Replace the table of closes taken from Yahoo."""
        self._write(self.root / "closes.parquet", frame.sort_values(["date", "security_id"]), schemas.CLOSES)

    def holds(self) -> pd.DataFrame:
        """Return all holds, open and closed."""
        return self._read(self.root / "holds.parquet", schemas.HOLDS)

    def save_holds(self, frame: pd.DataFrame) -> None:
        """Replace the holds table."""
        self._write(self.root / "holds.parquet", frame.sort_values("hold_id"), schemas.HOLDS)

    def sessions(self) -> dict[str, dict[str, Any]]:
        """Return the state of every session: ``{day: {"complete": bool, ...}}``."""
        return self._read_json("reference/sessions.json")

    def save_sessions(self, sessions: dict[str, dict[str, Any]]) -> None:
        """Replace the session states."""
        self._write_json("reference/sessions.json", sessions)

    def is_complete(self, day: date) -> bool:
        """True if ``day`` was downloaded and passed the coverage check."""
        return bool(self.sessions().get(day.isoformat(), {}).get("complete"))

    def save_report(self, run_id: str, report: dict[str, Any]) -> None:
        """Write one run's report."""
        self._write_json(f"runs/{run_id}.json", report)

    # --- internals --------------------------------------------------------------------------------------------

    def _read(self, path: Path, schema: pa.Schema) -> pd.DataFrame:
        # ParquetFile, not read_table: the latter would add the ``source=`` folder as a second source column.
        if not path.exists():
            return empty(schema)
        with pq.ParquetFile(path) as file:
            return file.read().to_pandas()

    def _write(self, path: Path, frame: pd.DataFrame, schema: pa.Schema) -> None:
        buffer = io.BytesIO()
        pq.write_table(_to_table(frame, schema), buffer, compression="zstd")
        atomic_write_bytes(path, buffer.getvalue())

    def _read_json(self, name: str) -> dict[str, Any]:
        path = self.root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _write_json(self, name: str, content: dict[str, Any]) -> None:
        atomic_write_bytes(self.root / name, json.dumps(content, indent=1, sort_keys=True, default=str).encode("utf-8"))
