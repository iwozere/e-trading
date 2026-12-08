"""
Daily news sentiment of the universe's securities (EODHD ``/sentiments``), resumable like the price download.

EODHD scores the news articles that name a symbol: per day the article ``count`` and ``normalized`` (mean polarity,
-1 … 1). History starts 2012-2015. A request may name several symbols and costs ``SENTIMENT_CALLS`` per symbol,
known or not, so only securities that traded on or after ``SENTIMENT_SINCE`` are asked for. Codes of a reused
ticker (``ABC_old``) are skipped: EODHD returns nothing for them, and the plain ticker is the later company's.

Raw: ``raw/sentiment/<id % 100>/<id>.json.gz`` per security, ``raw/sentiment_progress.jsonl``.
Built: ``sentiment/daily.parquet`` (``security_id``, ``date``, ``count``, ``normalized``).
"""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.data.eodhd_pipeline import config
from src.data.eodhd_pipeline.client import EodhdClient, EodhdError, QuotaExhausted
from src.data.eodhd_pipeline.download import DownloadSummary, append_progress, finished_codes, load_progress
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

SENTIMENT_COLUMNS = ["security_id", "date", "count", "normalized"]
_REUSED = r"_old\d*$"


def sentiment_targets(universe: pd.DataFrame, securities: Optional[pd.DataFrame] = None,
                      since: date = date.fromisoformat(config.SENTIMENT_SINCE)) -> pd.DataFrame:
    """
    Securities to ask for: no reused-ticker codes; with a built store, only those with a bar on or after ``since``.

    Args:
        universe: ``universe.parquet`` rows.
        securities: The store's securities table (``security_id``, ``last_price_date``), or None to keep all.
        since: Earliest last trading day kept.

    Returns:
        ``security_id``, ``eodhd_code``, ``api_exchange``; delisted first, as the download orders them.
    """
    rows = universe[~universe["eodhd_code"].astype(str).str.contains(_REUSED, regex=True)]
    if securities is not None:
        last = pd.to_datetime(securities.set_index("security_id")["last_price_date"], errors="coerce")
        recent = set(last[last >= pd.Timestamp(since)].index.astype(int))
        rows = rows[rows["security_id"].astype(int).isin(recent)]
    exchanges = rows["api_exchange"] if "api_exchange" in rows.columns else pd.Series(config.EXCHANGE, index=rows.index)
    out = pd.DataFrame({"security_id": rows["security_id"].astype(int), "eodhd_code": rows["eodhd_code"].astype(str),
                        "api_exchange": exchanges, "listed": rows["listed"].astype(bool)})
    return out.sort_values(["listed", "eodhd_code"]).drop(columns="listed").reset_index(drop=True)


def sentiment_path(data_root: Path, security_id: int) -> Path:
    """Return the raw sentiment file of a security."""
    return data_root / config.SENTIMENT_RAW_DIR / f"{security_id % 100:02d}" / f"{security_id}.json.gz"


def _fetch_batch(client: EodhdClient, data_root: Path, batch: list[tuple[int, str, str]], start: Optional[date]) -> list[dict[str, Any]]:
    """Download one request's symbols and write one raw file per security; returns the progress records."""
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        data = client.sentiments([f"{code}.{exchange}" for _, code, exchange in batch], start)
    except QuotaExhausted:
        raise
    except EodhdError as exc:
        return [{"code": code, "status": "error", "error": str(exc)[:300], "at": at} for _, code, _ in batch]
    records = []
    for sid, code, exchange in batch:
        rows = data.get(f"{code}.{exchange}".upper(), [])
        path = sentiment_path(data_root, sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as handle:
            json.dump({"code": code, "exchange": exchange, "security_id": sid, "fetched_at": at, "rows": rows}, handle, separators=(",", ":"))
        tmp.replace(path)
        records.append({"code": code, "security_id": sid, "status": "ok", "days": len(rows), "at": at})
    return records


def download_sentiment(client: EodhdClient, data_root: Path, targets: pd.DataFrame, start: Optional[date] = None,
                       max_calls: Optional[int] = None, batch_size: int = config.SENTIMENT_BATCH, workers: int = 4,
                       force: bool = False, reserve: int = config.DAILY_RESERVE) -> DownloadSummary:
    """
    Download the sentiment of the targets not finished yet, until done or out of budget.

    Args:
        client: EODHD client (paced; shared by the worker threads).
        data_root: Data root.
        targets: ``sentiment_targets`` rows.
        start: First day asked for; None for the whole history.
        max_calls: Spend at most this many calls in this run.
        batch_size: Symbols per request.
        workers: Parallel requests.
        force: Download finished securities again.
        reserve: Calls of the daily quota left unused (at most a tenth of the calls left).

    Returns:
        The run summary (``done`` = securities written, with or without news).
    """
    done = set() if force else finished_codes(load_progress(data_root, config.SENTIMENT_PROGRESS_FILE))
    rows = targets[~targets["eodhd_code"].isin(done)]
    summary = DownloadSummary(planned=len(rows), skipped_done=len(targets) - len(rows))
    left = client.calls_left()
    budget = max_calls
    if left is not None:
        usable = max(left - min(reserve, left // 10), 0)
        budget = min(budget, usable) if budget is not None else usable
        _logger.info("EODHD quota: %d calls left today; this sentiment run may use %d", left, budget)
    records = list(zip(rows["security_id"].astype(int), rows["eodhd_code"], rows["api_exchange"]))
    batches = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]
    start_calls = client.calls
    round_size = max(workers, 1) * 10
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        for first in range(0, len(batches), round_size):
            chunk = batches[first:first + round_size]
            if budget is not None:
                room = budget - (client.calls - start_calls)
                fitting = []
                for batch in chunk:
                    cost = len(batch) * config.SENTIMENT_CALLS
                    if cost > room:
                        break
                    fitting.append(batch)
                    room -= cost
                if len(fitting) < len(chunk):
                    summary.stop_reason = "budget"
                chunk = fitting
            futures = [pool.submit(_fetch_batch, client, data_root, batch, start) for batch in chunk]
            finished: list[dict[str, Any]] = []
            for future in futures:
                try:
                    finished.extend(future.result())
                except QuotaExhausted as exc:
                    summary.stop_reason = "quota"
                    summary.errors.append(str(exc))
            append_progress(data_root, finished, config.SENTIMENT_PROGRESS_FILE)
            summary.done += sum(1 for r in finished if r["status"] == "ok")
            summary.failed += sum(1 for r in finished if r["status"] == "error")
            summary.errors.extend(f"{r['code']}: {r['error']}" for r in finished if r["status"] == "error")
            if summary.stop_reason:
                break
            if (first // round_size) % 10 == 9:
                _logger.info("Sentiment: %d of %d securities, %d calls", summary.done, summary.planned, client.calls - start_calls)
    summary.calls = client.calls - start_calls
    _logger.info("Sentiment run: %d ok, %d failed, %d not reached, %d calls; stop: %s", summary.done, summary.failed,
                 summary.pending - summary.failed, summary.calls, summary.stop_reason or "complete")
    return summary


def build_sentiment(data_root: Path) -> dict[str, Any]:
    """
    Combine the raw sentiment files into ``sentiment/daily.parquet``.

    Returns:
        Summary: securities read, securities with news, rows, first and last day.
    """
    frames = []
    files = 0
    for path in sorted((data_root / config.SENTIMENT_RAW_DIR).glob("*/*.json.gz")):
        files += 1
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        rows = payload.get("rows") or []
        if not rows:
            continue
        frame = pd.DataFrame(rows).reindex(columns=["date", "count", "normalized"])
        frame.insert(0, "security_id", int(payload["security_id"]))
        frames.append(frame)
    out = (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=SENTIMENT_COLUMNS))
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
    out = out.dropna(subset=["date"]).astype({"security_id": "int64", "count": "int64", "normalized": "float64"})
    out = out.drop_duplicates(["security_id", "date"], keep="last").sort_values(["security_id", "date"]).reset_index(drop=True)
    target = data_root / config.SENTIMENT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    out[SENTIMENT_COLUMNS].to_parquet(target, index=False)
    info = {"files": files, "securities_with_news": int(out["security_id"].nunique()), "rows": len(out),
            "first": str(out["date"].min()) if len(out) else None, "last": str(out["date"].max()) if len(out) else None}
    _logger.info("Sentiment table: %s", info)
    return info


def load_sentiment(data_root: Path) -> pd.DataFrame:
    """
    Read ``sentiment/daily.parquet``.

    Raises:
        FileNotFoundError: The sentiment command has not been run.
    """
    path = data_root / config.SENTIMENT_FILE
    if not path.exists():
        raise FileNotFoundError(f"no sentiment table under {data_root}; run the sentiment command first")
    return pd.read_parquet(path)
