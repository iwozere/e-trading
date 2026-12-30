#!/usr/bin/env python3
"""
Command line of the central market data store.

    init      create the store on this machine and fill it from the end of the FMP vintage to today
    run       nightly update (scheduled)
    status    sessions, holds and last run
    holds     list the doubtful tickers and what accept and reject mean
    accept N  settle hold N
    reject N  settle hold N
    validate  compare with EODHD
    test-alert  send a test message to Telegram and email
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.data.market_store import alerts, config, crosscheck, holds  # noqa: E402
from src.data.market_store.alpaca_client import AlpacaClient  # noqa: E402
from src.data.market_store.job import DailyJob, RunReport, finished_sessions  # noqa: E402
from src.data.market_store.store import MarketStore, records, utc_now  # noqa: E402
from src.notification.logger import setup_logger  # noqa: E402

_logger = setup_logger(__name__)

EXIT_INCOMPLETE = 3
OVERLAP_SESSIONS = 10


def _store(args: argparse.Namespace) -> MarketStore:
    return MarketStore(Path(args.data_root) if args.data_root else config.default_store_root())


def _job(args: argparse.Namespace) -> DailyJob:
    return DailyJob(_store(args), AlpacaClient.from_config(), None if args.no_yahoo else crosscheck.default_fetch())


def _result(content: dict[str, Any]) -> None:
    print(f"__SCHEDULER_RESULT__:{json.dumps(content, default=str)}")  # read by the scheduler from stdout


def _summary(report: RunReport) -> dict[str, Any]:
    last = max(report.sessions)
    return {"success": report.complete, "session": last, "sessions": len(report.sessions), **report.sessions[last], "bars_added": report.bars_added,
            "bars_corrected": report.bars_corrected, "renamed": len(report.renamed), "new_securities": report.new_securities,
            "holds_open": sum(report.holds_open.values()), "yahoo": report.yahoo, "doubtful_days": report.doubtful_days, "problems": len(report.problems)}


def _run(args: argparse.Namespace) -> int:
    try:
        report = _job(args).run()
    except Exception as exc:
        _logger.exception("The market data run failed")
        alerts.send("Market data: run FAILED", f"{type(exc).__name__}: {exc}\nThe store keeps its last complete session.")
        _result({"success": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    for problem in report.problems:
        _logger.warning("Event problem: %s", problem)
    _logger.info("Holds by kind: %s; events by status: %s; renamed: %s", report.holds_open, report.events, ", ".join(report.renamed) or "none")
    _result(_summary(report))
    return 0 if report.complete else EXIT_INCOMPLETE


def _init(args: argparse.Namespace) -> int:
    from src.data.fmp_pipeline.datamanager_adapter.fmp_store import AmbiguousSymbol, FmpStore

    fmp = FmpStore(Path(args.fmp_root) if args.fmp_root else config.default_fmp_root())
    base_day = max(info.last_price_date for info in fmp.securities() if info.last_price_date)
    overlap = finished_sessions(base_day - timedelta(days=30), utc_now())
    start = [day for day in overlap if day <= base_day][-OVERLAP_SESSIONS]

    def resolve(symbol: str) -> Optional[int]:
        try:
            info = fmp.resolve(symbol, base_day)
        except AmbiguousSymbol as exc:
            _logger.warning("%s: %s; it gets a new id", symbol, exc)
            return None
        recent = info is not None and info.last_price_date is not None and info.last_price_date >= start
        return info.security_id if info is not None and recent and symbol in (info.symbol, info.yf_symbol) else None

    job = _job(args)
    if job.store.initialised and not job.store.days(config.SOURCE_ALPACA):
        _logger.info("Continuing an interrupted init")
    else:
        count = job.initialise(start, base_day, resolve)
        _logger.info("%d securities registered; filling from %s (vintage ends %s)", count, start, base_day)
    report = job.run()
    symbols = job.store.symbols()
    ids = symbols.loc[symbols["origin"] == "fmp", "security_id"].unique().tolist()
    frames = [frame[["close", "volume"]].assign(security_id=i, date=pd.DatetimeIndex(frame.index).date) for i, frame in fmp.bulk_daily(ids, start, base_day).items()]
    compared = job.check_base(pd.concat(frames, ignore_index=True))
    _logger.info("%d securities compared with the vintage", compared)
    _result(_summary(report) | {"compared_with_base": compared})
    return 0 if report.complete else EXIT_INCOMPLETE


def _status(args: argparse.Namespace) -> int:
    store = _store(args)
    states = {day: state for day, state in store.sessions().items() if day != "start"}
    for day in sorted(states)[-10:]:
        _logger.info("%s: %s, %d securities traded, coverage %.2f%%", day, "complete" if states[day]["complete"] else "INCOMPLETE",
                     states[day]["traded"], 100 * states[day]["coverage"])
    reports = sorted((store.root / "runs").glob("*.json"))
    if reports:
        yahoo = json.loads(reports[-1].read_text(encoding="utf-8")).get("yahoo", {})
        _logger.info("Last run, Yahoo: %s of %s tickers answered%s", yahoo.get("with_bars", 0), yahoo.get("asked", 0),
                     f"; INCOMPLETE: {yahoo['stopped']}" if yahoo.get("stopped") else "")
    table = store.holds()
    _logger.info("%d session(s), %d open hold(s), %d event(s)", len(states), int((table["status"] == holds.OPEN).sum()), len(store.events()))
    return 0


def _holds(args: argparse.Namespace) -> int:
    table = _store(args).holds()
    for row in records(table[table["status"].isin([holds.OPEN, holds.EXCLUDED])]):
        _logger.info("[%d] %s %s, %s: %s", row["hold_id"], row["symbol"], row["status"], row["kind"], row["detail"])
    _logger.info("split or spin-off: accept = it is real, reject = ignore it | jump: accept = add the proposed split, reject = the price really "
                 "moved | price or base mismatch: accept = prices are fine, reject = keep the ticker out")
    return 0


def _decide(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        with store.writing():
            table, events, done = holds.decide(store.holds(), store.events(), args.hold_id, args.command == "accept", getpass.getuser())
            store.save_events(events)
            store.save_holds(table)
    except ValueError as exc:
        _logger.error("%s", exc)
        return 1
    _logger.info("%s", done)
    return 0


def _validate(args: argparse.Namespace) -> int:
    from src.data.eodhd_pipeline.store import EodhdStore
    from src.data.market_store.validate import compare_with_eodhd

    cache = config.default_store_root().parent
    others = [EodhdStore(cache / name) for name in ("eodhd-data", "eodhd-etf")]
    store = _store(args)
    start = date.fromisoformat(store.sessions()["start"]["first_session"])
    paired, summary = compare_with_eodhd(store, others, start, date.fromisoformat(args.end))
    for name, value in summary.items():
        _logger.info("%s: %s", name, value)
    if args.output:
        paired[paired["close_diff"] > 0.001].to_csv(args.output, index=False)
    return 0


def _test_alert(args: argparse.Namespace) -> int:
    ok = alerts.send("Market data: test message", "This is a test of the Telegram and email alerts. Nothing needs to be done.")
    _logger.info("Test message %s", "queued" if ok else "NOT accepted")
    return 0 if ok else 1


def main(argv: Optional[list[str]] = None) -> int:
    """Run one command and return its exit code."""
    parser = argparse.ArgumentParser(description="Central market data store")
    parser.add_argument("--data-root", help="Store root (default DATA_CACHE_DIR/market-store)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function in (("init", _init), ("run", _run)):
        command = sub.add_parser(name)
        command.add_argument("--no-yahoo", action="store_true", help="Skip the second source")
        command.set_defaults(func=function)
        if name == "init":
            command.add_argument("--fmp-root", help="FMP data root (default DATA_CACHE_DIR/fmp-data)")
    for name, function in (("status", _status), ("holds", _holds), ("test-alert", _test_alert)):
        sub.add_parser(name).set_defaults(func=function)
    for name in ("accept", "reject"):
        command = sub.add_parser(name)
        command.add_argument("hold_id", type=int)
        command.set_defaults(func=_decide)
    validate = sub.add_parser("validate")
    validate.add_argument("--end", default="2026-12-18", help="Last day EODHD covers")
    validate.add_argument("--output", help="CSV for the bars whose close differs")
    validate.set_defaults(func=_validate)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
