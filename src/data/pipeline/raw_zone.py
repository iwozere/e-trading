"""
Raw-zone writer — generalized single write path for landing external payloads.

Promoted from ``src/ml/pipeline/p22_biotech_ma/ingest/raw_zone.py`` (P22's
implementation, spec §1/§7.3) so any pipeline can reuse the same pattern
instead of each inventing its own on-disk layout:

- **Partitioned** by source and date: ``<root>/<source>/<YYYY-MM-DD>/<hash>.json.gz``
- **Immutable**: files are never overwritten; the content hash is part of the path.
- **Idempotent / content-addressed**: an identical payload for the same
  ``(source, entity, as_of_date)`` re-fetch hashes to the same path and is a
  no-op write.
- **known_from-stamped**: every write records when *we* learned the fact, in a
  companion manifest row, rather than relying on filesystem mtime (which a
  restore/rsync can silently change).

This module has no pipeline-specific default: callers pass their own `root`
(typically `DATA_CACHE_DIR/<pipeline>/raw`), falling back to
`DEFAULT_RAW_ZONE_ROOT` (`DATA_CACHE_DIR/raw`) when omitted, for pipelines
that don't need their own sub-namespace. P22 continues to use its own root
(`DATA_CACHE_DIR/p22/raw`) via the backward-compatible shim left at its old
import path — see `src/ml/pipeline/p22_biotech_ma/ingest/raw_zone.py`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

try:
    from config.donotshare.donotshare import DATA_CACHE_DIR
except ImportError:
    DATA_CACHE_DIR = "c:/data-cache"

DEFAULT_RAW_ZONE_ROOT = Path(DATA_CACHE_DIR) / "raw"


@dataclass(frozen=True)
class RawZoneWriteResult:
    """Outcome of a single raw-zone write."""

    path: Path
    content_hash: str
    known_from: datetime
    was_new: bool  # False if this content hash already existed (deduped, not re-written)


def _content_hash(payload: Any) -> str:
    """SHA-256 of the normalized (sorted-key) JSON payload."""
    normalized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def write(
    source: str,
    entity: str,
    as_of_date: date,
    payload: Any,
    *,
    root: Path | None = None,
) -> RawZoneWriteResult:
    """
    Land a payload in the raw zone, idempotently.

    Args:
        source: Data source name, e.g. "sec_submissions", "clinicaltrials", "openfda",
            "orange_book", "purple_book". Used as the top-level partition directory.
        entity: A stable identifier for the thing this payload describes (CIK, NCT ID,
            application number, ...). Recorded in the manifest for lookup; not part of
            the path (the content hash is what dedupes, not the entity).
        as_of_date: The date partition this write belongs to (typically "today", i.e.
            the date we fetched it — this is the ingest date, not `valid_from`).
        payload: JSON-serializable payload to land.
        root: Raw-zone root for this pipeline. Defaults to `DEFAULT_RAW_ZONE_ROOT`
            (`DATA_CACHE_DIR/raw`) — pass a pipeline-specific root (and used by tests).

    Returns:
        RawZoneWriteResult with the path, hash, known_from timestamp, and whether this
        was a new write or a dedup no-op.
    """
    zone_root = root if root is not None else DEFAULT_RAW_ZONE_ROOT
    content_hash = _content_hash(payload)
    partition_dir = zone_root / source / as_of_date.isoformat()
    file_path = partition_dir / f"{content_hash}.json.gz"
    manifest_path = partition_dir / f"{content_hash}.manifest.json"

    known_from = datetime.now(timezone.utc)

    if file_path.exists():
        _logger.debug(
            "Raw-zone dedup hit: source=%s entity=%s hash=%s — not re-written",
            source,
            entity,
            content_hash,
        )
        return RawZoneWriteResult(
            path=file_path,
            content_hash=content_hash,
            known_from=known_from,
            was_new=False,
        )

    partition_dir.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, default=str).encode("utf-8")
    with gzip.open(file_path, "wb") as f:
        f.write(body)

    manifest = {
        "source": source,
        "entity": entity,
        "as_of_date": as_of_date.isoformat(),
        "content_hash": content_hash,
        "known_from": known_from.isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _logger.info(
        "Raw-zone write: source=%s entity=%s date=%s hash=%s",
        source,
        entity,
        as_of_date.isoformat(),
        content_hash,
    )
    return RawZoneWriteResult(
        path=file_path,
        content_hash=content_hash,
        known_from=known_from,
        was_new=True,
    )


def has_any_landed(source: str, entity: str, *, root: Path | None = None) -> bool:
    """
    True if ANY partition (any ingest date) already has a landed payload for
    this `(source, entity)` pair — for a resumable bulk job to skip
    re-fetching something a prior, possibly-interrupted run already landed.

    O(files under `source`) per call — fine for a one-time/occasional bulk
    job checking a few hundred/thousand entities once each; not meant for a
    hot path called per-request in a high-frequency job.
    """
    zone_root = root if root is not None else DEFAULT_RAW_ZONE_ROOT
    source_dir = zone_root / source
    if not source_dir.is_dir():
        return False
    for date_dir in source_dir.iterdir():
        if not date_dir.is_dir():
            continue
        for manifest_path in date_dir.glob("*.manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("entity") == entity:
                return True
    return False


def read(path: Path) -> Any:
    """Read back a gzipped JSON payload previously written by `write()`."""
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _latest_partition_dir(source: str, root: Path | None) -> Path | None:
    zone_root = root if root is not None else DEFAULT_RAW_ZONE_ROOT
    source_dir = zone_root / source
    if not source_dir.is_dir():
        _logger.warning("No data landed yet for source=%s at %s", source, source_dir)
        return None
    date_dirs = sorted((d for d in source_dir.iterdir() if d.is_dir()), reverse=True)
    return date_dirs[0] if date_dirs else None


def read_latest_partition(source: str, *, root: Path | None = None) -> list[Any]:
    """
    Read every payload landed under `source`'s most recent date partition.

    Each file in that partition is one entity's landed payload — callers get
    back the list of payloads, not a flattened/deduped row set, since what
    "dedup" means is source-specific.

    Returns:
        List of payloads (whatever shape `write()` was called with),
        possibly empty if nothing has been landed yet for this source.
    """
    latest_dir = _latest_partition_dir(source, root)
    if latest_dir is None:
        return []

    payloads = [read(f) for f in latest_dir.glob("*.json.gz")]
    _logger.info("Loaded %d payloads from latest %s snapshot (%s)", len(payloads), source, latest_dir.name)
    return payloads


def read_partition_before(source: str, before_date: date, *, root: Path | None = None) -> list[Any]:
    """
    Read every payload landed under `source`'s most recent date partition
    strictly earlier than `before_date`.

    For a daily job comparing "what did we land last time" against "what did
    we just fetch" while it is still mid-run — `read_latest_partition` would
    incorrectly return the partition being written *this* run as soon as its
    first file lands, since `as_of_date` is normally today. Callers doing that
    comparison pass today's date as `before_date` to see only prior runs.

    Returns:
        List of payloads from that partition, possibly empty if none exists.
    """
    zone_root = root if root is not None else DEFAULT_RAW_ZONE_ROOT
    source_dir = zone_root / source
    if not source_dir.is_dir():
        return []
    date_dirs = sorted(
        (d for d in source_dir.iterdir() if d.is_dir() and d.name < before_date.isoformat()),
        reverse=True,
    )
    if not date_dirs:
        return []
    latest_dir = date_dirs[0]
    payloads = [read(f) for f in latest_dir.glob("*.json.gz")]
    _logger.info(
        "Loaded %d payloads from %s snapshot before %s (%s)", len(payloads), source, before_date.isoformat(), latest_dir.name
    )
    return payloads


def iter_partitions_before(source: str, before_date: date, *, lookback_days: int, root: Path | None = None) -> Iterator[Any]:
    """
    Yield every payload landed under `source` in the `lookback_days` days
    before `before_date`, oldest partition first.

    Unlike `read_partition_before`, this doesn't trust a single partition to
    be complete: an interrupted run leaves a partial one, and a caller that
    builds a "latest known" map from these payloads (later ones overwrite
    earlier ones) still sees what the older, complete partitions hold. Lazy,
    because many partitions together may not fit in memory.

    Args:
        source: Data source name.
        before_date: Only partitions strictly earlier than this date count.
        lookback_days: How many calendar days back to read.
        root: Raw-zone root (see `write`).

    Yields:
        Payloads, whatever shape `write()` was called with.
    """
    zone_root = root if root is not None else DEFAULT_RAW_ZONE_ROOT
    source_dir = zone_root / source
    if not source_dir.is_dir():
        return
    first = (before_date - timedelta(days=lookback_days)).isoformat()
    date_dirs = sorted(d for d in source_dir.iterdir() if d.is_dir() and first <= d.name < before_date.isoformat())
    _logger.info("Reading %d %s snapshots from %s up to %s", len(date_dirs), source, first, before_date.isoformat())
    for date_dir in date_dirs:
        for payload_file in date_dir.glob("*.json.gz"):
            yield read(payload_file)


def read_latest_partition_with_manifest(source: str, *, root: Path | None = None) -> "list[tuple[Any, dict[str, Any]]]":
    """
    Like `read_latest_partition`, but pairs each payload with its full
    manifest dict (`source`, `entity`, `as_of_date`, `content_hash`,
    `known_from`) instead of discarding it. `known_from` matters most to
    callers: when *we* learned that payload's contents, per the bitemporal
    requirement that any downstream write derived from a landed payload use
    that timestamp, never "now" (the read/review time).

    Returns:
        List of `(payload, manifest)` tuples, possibly empty. A manifest
        missing `known_from` (shouldn't happen for anything `write()`
        produced) is skipped rather than passed through with a `None`.
    """
    latest_dir = _latest_partition_dir(source, root)
    if latest_dir is None:
        return []

    results: "list[tuple[Any, dict[str, Any]]]" = []
    for manifest_path in latest_dir.glob("*.manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload_path = manifest_path.with_suffix("").with_suffix(".json.gz")
        if not payload_path.exists() or not manifest.get("known_from"):
            continue
        results.append((read(payload_path), manifest))

    _logger.info("Loaded %d (payload, manifest) pairs from latest %s snapshot (%s)", len(results), source, latest_dir.name)
    return results
