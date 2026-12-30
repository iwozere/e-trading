"""The nightly run: events, tickers, bars, checks, second source, holds, alerts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from src.data.market_store import alerts, checks, config, crosscheck, holds, schemas
from src.data.market_store import events as ev
from src.data.market_store.alpaca_client import AlpacaClient
from src.data.market_store.checks import Finding
from src.data.market_store.identity import SymbolTable, build_symbols, is_common, renames, yahoo_symbol
from src.data.market_store.store import MarketStore, count_values, records, utc_now
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

#: Calendar days of bars loaded before the first downloaded session, for the checks.
LOOKBACK_DAYS = 45
#: Median difference between Alpaca and the vintage that means "not the same security or not the same price basis".
BASE_TOLERANCE = 0.01


class RunFailed(RuntimeError):
    """The run cannot produce trustworthy data."""


@dataclass
class RunReport:
    """What one run did."""

    run_id: str
    sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    bars_added: int = 0
    bars_corrected: int = 0
    renamed: list[str] = field(default_factory=list)
    new_securities: int = 0
    events: dict[str, int] = field(default_factory=dict)
    yahoo: dict[str, Any] = field(default_factory=dict)
    holds_open: dict[str, int] = field(default_factory=dict)
    #: Sessions of the run with unusually many closes that differ from Yahoo.
    doubtful_days: dict[str, dict[str, int]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    requests: int = 0

    @property
    def complete(self) -> bool:
        """True if every session of the run is complete."""
        return bool(self.sessions) and all(s["complete"] for s in self.sessions.values())


def finished_sessions(start: date, now: datetime) -> list[date]:
    """Return the NYSE sessions from ``start`` whose data is final at ``now`` (half days included)."""
    if start > now.date():
        return []
    schedule = mcal.get_calendar("XNYS").schedule(start_date=start, end_date=now.date())
    limit = pd.Timestamp(now) - pd.Timedelta(minutes=config.CLOSE_DELAY_MINUTES)
    return [pd.Timestamp(str(day)).date() for day, close in schedule["market_close"].items() if close <= limit]


class DailyJob:
    """Updates a store by one or more sessions."""

    def __init__(self, store: MarketStore, client: AlpacaClient, yahoo: Optional[crosscheck.Fetch] = None,
                 send: alerts.Send = alerts.send, positions: Callable[[], set[str]] = alerts.open_position_tickers,
                 now: Callable[[], datetime] = utc_now) -> None:
        """
        Args:
            store: The store.
            client: Alpaca access.
            yahoo: Yahoo access; None skips the cross-check.
            send: Delivers alerts.
            positions: Tickers (Yahoo form) with an open position.
            now: Clock.
        """
        self.store = store
        self.client = client
        self.yahoo = yahoo
        self.send = send
        self.positions = positions
        self.now = now

    # --- a new store --------------------------------------------------------------------------------------------

    def initialise(self, start: date, base_day: date, resolve: Callable[[str], Optional[int]]) -> int:
        """
        Create the ticker table and make this machine the writer.

        Args:
            start: First session to store. It should lie some sessions before ``base_day``, so that both overlap.
            base_day: Last day of the FMP vintage.
            resolve: FMP security id of a ticker on ``base_day``.

        Returns:
            Number of securities.

        Raises:
            RunFailed: The store exists already.
        """
        if self.store.initialised:
            raise RunFailed(f"{self.store.root} is already initialised")
        window = self._event_window(base_day)
        events, _ = ev.normalise(self.client.corporate_actions(*window))
        today = self.now().date()
        changes = [change for change in renames(events) if change.day <= today]
        symbols = build_symbols(self.client.assets(), changes, base_day, start, resolve)
        self.store.save_symbols(symbols)
        self.store.save_sessions({"start": {"first_session": start.isoformat(), "base_day": base_day.isoformat()}})
        self.store.claim()
        return int(symbols["security_id"].nunique())

    def check_base(self, base: pd.DataFrame) -> int:
        """
        Compare the overlap with the FMP vintage and hold back the securities that differ.

        Args:
            base: Raw vintage bars of the overlap: ``security_id``, ``date``, ``close``, ``volume``.

        Returns:
            Number of securities compared.
        """
        with self.store.writing():
            ours = self.store.bars(config.SOURCE_ALPACA, base["date"].min(), base["date"].max())
            both = ours[ours["volume"] > 0].merge(base[base["volume"] > 0], on=["security_id", "date"], suffixes=("", "_base"))
            both["difference"] = (both["close_base"] / both["close"] - 1).abs()
            medians = both.groupby("security_id")["difference"].median()
            table = SymbolTable(self.store.symbols())
            findings = [Finding(f"base:{security_id}", int(str(security_id)), "base_mismatch",
                                f"closes differ by {difference:.1%} from the FMP history before {base['date'].max()}")
                        for security_id, difference in medians[medians > BASE_TOLERANCE].items()]
            session = max(self.store.days(config.SOURCE_ALPACA))
            fine = {f"base:{i}" for i in medians[medians <= BASE_TOLERANCE].index}
            self.store.save_holds(holds.update(self.store.holds(), findings, fine, session, _tickers(table)))
        return len(medians)

    # --- every night ----------------------------------------------------------------------------------------------

    def run(self) -> RunReport:
        """
        Bring the store up to the newest finished session.

        Returns:
            The report, also saved under ``runs/``.

        Raises:
            RunFailed: No finished session, or Alpaca returned no bars.
        """
        now = self.now()
        positions = self.positions()
        report = RunReport(now.strftime("%Y-%m-%dT%H%M%SZ"))
        with self.store.writing():
            sessions = self._sessions_to_read(now)
            if not sessions:
                raise RunFailed("there is no finished session to download")
            first, last = sessions[0], sessions[-1]
            table = SymbolTable(self.store.symbols())
            window = self._event_window(first)
            fresh, report.problems = ev.normalise(self.client.corporate_actions(*window))
            report.renamed = [f"{c.old}->{c.new}" for c in table.apply_renames(renames(fresh), now.date())]
            stored = self.store.bars(config.SOURCE_ALPACA, first - timedelta(days=LOOKBACK_DAYS), last)
            self._download_bars(table, stored, sessions, report)
            self.store.save_symbols(table.frame())

            bars = self.store.bars(config.SOURCE_ALPACA, first - timedelta(days=LOOKBACK_DAYS), last)
            # Earlier events belong to the vintage, whose history ends after the first stored session.
            start = date.fromisoformat(self.store.sessions()["start"]["first_session"])
            events = ev.merge(self.store.events(), ev.attach_ids(fresh[fresh["ex_date"] >= start], table.resolver()), *window)
            events, findings = checks.check_splits(events, bars)
            children = {symbol: row["security_id"] for symbol, row in table.current().items()}
            events, spinoffs = checks.check_spinoffs(events, bars, children, last)
            common = {row["security_id"] for row in table.rows if is_common(row["symbol"], row["name"])}
            doubts = findings + checks.find_jumps(events, bars, first, common)
            settled: set[str] = set()
            if self.yahoo is not None:
                events, doubts, settled = self._second_source(table, bars, events, doubts, common, sessions, positions, report)
            findings = doubts + spinoffs
            self.store.save_events(events)

            table_of_holds = self.store.holds()
            settled |= self._no_longer_doubtful(table_of_holds, events, {f.key for f in doubts}, first)
            table_of_holds = holds.update(table_of_holds, findings, settled, last, _tickers(table))
            self.store.save_holds(table_of_holds)

            states = self.store.sessions()
            for day in sessions:
                report.sessions[day.isoformat()] = checks.coverage(bars, day)
            # Every session is read again for some nights, but reported once.
            new_doubts = {day: found for day, found in report.doubtful_days.items() if "different" not in states.get(day, {})}
            for name, state in report.sessions.items():
                kept = {k: v for k, v in states.get(name, {}).items() if k in ("compared", "different")}
                states[name] = kept | state | report.doubtful_days.get(name, {})
            self.store.save_sessions(states)
            report.events = count_values(events["status"])
            report.holds_open = count_values(table_of_holds.loc[table_of_holds["status"] == holds.OPEN, "kind"])
            report.requests = self.client.requests
            self.store.save_report(report.run_id, vars(report) | {"complete": report.complete})
            self._alert(table_of_holds, positions, report)
            if new_doubts:
                self.send("Market data: closes differ from Yahoo", "Alpaca seems to lack closing trades. Nothing to do: Yahoo's close is used for the shares that differ.\n" + "\n".join(
                    f"{day}: {found['different']} of {found['compared']} closes differ" for day, found in new_doubts.items()))
        return report

    def _sessions_to_read(self, now: datetime) -> list[date]:
        states = self.store.sessions()
        all_days = finished_sessions(date.fromisoformat(states["start"]["first_session"]), now)
        open_days = [i for i, day in enumerate(all_days) if not states.get(day.isoformat(), {}).get("complete")]
        begin = min([len(all_days) - config.REREAD_SESSIONS, *open_days])
        return all_days[max(begin, 0):]

    def _event_window(self, first: date) -> tuple[date, date]:
        return first - timedelta(days=config.EVENT_DAYS_BACK), self.now().date() + timedelta(days=config.EVENT_DAYS_AHEAD)

    def _download_bars(self, table: SymbolTable, stored: pd.DataFrame, sessions: list[date], report: RunReport) -> None:
        assets = self.client.assets()
        newcomers = table.update_listings(assets)
        recent = set(stored.loc[stored["date"] >= sessions[0] - timedelta(days=10), "security_id"])
        first_fill = stored.empty
        wanted = [symbol for symbol, row in table.current().items() if row["listed"] or first_fill or row["security_id"] in recent]
        raw = self.client.daily_bars([*wanted, *newcomers], sessions[0], sessions[-1])
        if raw.empty:
            raise RunFailed("Alpaca returned no bars")
        before = len({row["security_id"] for row in table.rows})
        report.renamed += [f"{c.old}->{c.new} (found by its prices)" for c in table.add_new(newcomers, assets, raw, stored, sessions[-1])]
        report.new_securities = len({row["security_id"] for row in table.rows}) - before
        if first_fill:  # listings that ended before the store begins
            table.drop_unseen(set(raw["symbol"]))
        ids = {symbol: row["security_id"] for symbol, row in table.current().items()}
        raw["security_id"] = raw["symbol"].map(ids)
        raw = raw[raw["security_id"].notna()].drop_duplicates(["security_id", "date"], keep="last")
        raw = raw.assign(security_id=raw["security_id"].astype("int64"), source=config.SOURCE_ALPACA, ingested_at=utc_now(),
                         flags=np.where(raw["volume"] > 0, 0, config.FLAG_NO_TRADES))
        report.bars_added, report.bars_corrected = self._save_bars(config.SOURCE_ALPACA, raw, sessions, report.run_id)

    def _save_bars(self, source: str, frame: pd.DataFrame, sessions: list[date], run_id: str) -> tuple[int, int]:
        added, corrected = 0, []
        groups = {day: group for day, group in frame.groupby("date")}
        for day in sessions:
            if day in groups:
                count, corrections = self.store.add_bars(source, day, groups[day][schemas.BARS.names])
                added += count
                corrected.append(corrections)
        corrected = [c for c in corrected if not c.empty]
        if corrected:
            self.store.save_corrections(f"{run_id}-{source}", pd.concat(corrected, ignore_index=True))
        return added, sum(len(c) for c in corrected)

    def _second_source(self, table: SymbolTable, bars: pd.DataFrame, events: pd.DataFrame, doubts: list[Finding], common: set[int],
                       sessions: list[date], positions: set[str], report: RunReport) -> tuple[pd.DataFrame, list[Finding], set[str]]:
        """Store and compare Yahoo's bars; return the events, the doubts that remain and the keys that are settled."""
        assert self.yahoo is not None
        last = sessions[-1]
        ids = set(bars.loc[(bars["date"] == last) & (bars["volume"] > 0), "security_id"])
        urgent = {doubt.security_id for doubt in doubts}
        current = {row["security_id"]: symbol for symbol, row in table.current().items()}
        open_holds = self.store.holds()
        urgent |= {int(i) for i in open_holds.loc[open_holds["status"] == holds.OPEN, "security_id"]}
        urgent |= {i for i, symbol in current.items() if yahoo_symbol(symbol) in positions}
        stored = self.store.bars(config.SOURCE_YAHOO, sessions[0] - timedelta(days=LOOKBACK_DAYS), last)
        checked: dict[Any, date] = {} if stored.empty else stored.groupby("security_id")["date"].max().to_dict()
        # Doubts and open positions first, then those checked longest ago: a limit never skips the same tickers twice. The last
        # key mixes the alphabet, because a gap at Alpaca covers neighbouring tickers and every night should see a part of it.
        order = sorted(ids | urgent, key=lambda i: (i not in urgent, checked.get(i, date.min), i * 2_654_435_761 % 2**32))
        symbols = {i: current[i] for i in order if i in current and (i in urgent or i in common)}
        if not stored.empty:
            symbols = dict(list(symbols.items())[:max(config.YAHOO_TICKERS_PER_NIGHT, len(urgent))])
        budget = config.YAHOO_FIRST_FILL_BUDGET_S if stored.empty else config.YAHOO_TIME_BUDGET_S
        data = crosscheck.download(symbols, sessions[0] - timedelta(days=7), last, self.yahoo, budget)
        # Settled on what Yahoo says itself; aligning first would hide that Yahoo knows a split.
        result = crosscheck.settle(doubts, bars, data, events)
        splits = events[(events["type"] == "split") & (events["status"] != ev.REJECTED)]
        data.bars = crosscheck.align(data.bars, bars, splits)
        added, corrected = self._save_bars(config.SOURCE_YAHOO, data.bars, sessions, report.run_id)
        mismatches, fine = crosscheck.compare(bars, data, last)
        report.yahoo = {"asked": data.asked, "with_bars": int(data.bars["security_id"].nunique()), "compared": len(mismatches) + len(fine),
                        "different": len(mismatches), "splits_added": len(result.new_splits), "splits_dropped": len(result.not_happened), "bars_added": added, "bars_corrected": corrected, "stopped": data.stopped}
        # Everything stored counts, not only tonight's part, so a day found faulty tonight also settles tickers compared earlier.
        theirs = self.store.bars(config.SOURCE_YAHOO, sessions[0], last)
        report.doubtful_days = {day.isoformat(): found for day, found in crosscheck.days_in_doubt(bars, theirs).items()}
        reported = {day for day, state in self.store.sessions().items() if "different" in state}
        closes = crosscheck.replace_closes(self.store.closes(), bars, theirs, {day for day in sessions if day.isoformat() in reported | set(report.doubtful_days)})
        self.store.save_closes(closes)
        report.yahoo["closes_replaced"] = int(closes["date"].isin(sessions).sum())
        for event_id, reason in result.not_happened.items():
            events.loc[events["event_id"] == event_id, ["status", "reason"]] = [ev.REJECTED, reason]
        for split in result.new_splits:
            assert split.event_date is not None and split.numerator is not None and split.denominator is not None
            row = ev.yahoo_split(split.key, split.security_id, current.get(split.security_id, "?"), split.event_date, split.numerator,
                                 split.denominator, f"fits the prices: {split.detail}")
            events = pd.concat([events, row], ignore_index=True)
        return events, result.still_open + mismatches, fine | result.settled

    @staticmethod
    def _no_longer_doubtful(table: pd.DataFrame, events: pd.DataFrame, jumps: set[str], first: date) -> set[str]:
        """Return the open cases whose event is settled, and jumps of the window that are explained by now."""
        settled = set(events.loc[events["status"].isin([ev.CONFIRMED, ev.REJECTED, ev.DUPLICATE]), "event_id"])
        rows = table[table["status"] == holds.OPEN]
        out = set(rows.loc[rows["event_id"].isin(settled), "key"])
        return out | {row["key"] for row in records(rows)
                      if row["kind"] == "unexplained_jump" and row["event_date"] >= first and row["key"] not in jumps}

    def _alert(self, table: pd.DataFrame, positions: set[str], report: RunReport) -> None:
        held = {symbol for symbol in table["symbol"] if yahoo_symbol(symbol) in positions}
        due = holds.due_for_alert(table, held, self.now())
        if not due.empty and self.send("Market data: tickers need a decision", alerts.holds_message(due, held, self.store.root)):
            table.loc[due.index, "alerted_at"] = pd.Timestamp(self.now())
            self.store.save_holds(table)
        incomplete = [f"{day}: {s['coverage']:.1%} of the expected securities" for day, s in report.sessions.items() if not s["complete"]]
        if incomplete:
            self.send("Market data: download incomplete", "Not complete:\n" + "\n".join(incomplete))


def _tickers(table: SymbolTable) -> dict[int, str]:
    out: dict[int, str] = {}
    for row in sorted(table.rows, key=lambda r: (r["valid_to"] is None, r["valid_from"])):
        out[int(row["security_id"])] = row["symbol"]
    return out
