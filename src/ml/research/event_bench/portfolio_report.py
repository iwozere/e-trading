"""
Event bench — Markdown report of the calendar-time portfolio check.

One section per signal period (portfolios built only from that period's lots) comparing the setup with its control
setup and with ETFs over the same days, a calendar-year table, and the slot book (signal-ledger convention) by date
window.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

from src.ml.research.event_bench.portfolio import relative, summarize, yearly

DATE_WINDOWS: Tuple[Tuple[str, str, str], ...] = (("2012–2021", "2012-01-01", "2021-12-31"),
                                                  ("2022–2023", "2022-01-01", "2023-12-31"),
                                                  ("2024+", "2024-01-01", "2100-01-01"))


def _pct(value: float, digits: int = 1) -> str:
    return "—" if not np.isfinite(value) else f"{value * 100:+.{digits}f}%"


def _num(value: float) -> str:
    return "—" if not np.isfinite(value) else f"{value:.2f}"


def summary_table(series: Mapping[str, pd.Series]) -> str:
    """
    Headline statistics, one line per series.

    Args:
        series: ``{name: daily returns}`` already cut to a common window.

    Returns:
        Markdown table.
    """
    lines = ["| series | days | total | CAGR | vol | Sharpe | max DD | worst month |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, ret in series.items():
        s = summarize(ret)
        lines.append(f"| {name} | {int(s['days'])} | {_pct(s['total'])} | {_pct(s['cagr'])} | {_pct(s['vol'])} | "
                     f"{_num(s['sharpe'])} | {_pct(s['max_dd'])} | {_pct(s['worst_month'])} |")
    return "\n".join(lines)


def relative_table(name: str, ret: pd.Series, benches: Mapping[str, pd.Series]) -> str:
    """
    One series against several benchmarks.

    Args:
        name: Series name.
        ret: Its daily returns.
        benches: ``{benchmark name: daily returns}``.

    Returns:
        Markdown table.
    """
    lines = [f"| {name} vs | active / yr | t (months) | months ahead | beta | alpha / yr |",
             "|---|---:|---:|---:|---:|---:|"]
    for bench_name, bench in benches.items():
        r = relative(ret, bench)
        hit = r["hit_months"]
        hit_text = "—" if not np.isfinite(hit) else f"{hit:.0%}"
        lines.append(f"| {bench_name} | {_pct(r['active'])} | {_num(r['active_t'])} | {hit_text} | "
                     f"{_num(r['beta'])} | {_pct(r['alpha'])} |")
    return "\n".join(lines)


def yearly_table(series: Mapping[str, pd.Series]) -> str:
    """
    Calendar-year returns.

    Args:
        series: ``{name: daily returns}``.

    Returns:
        Markdown table.
    """
    table = yearly(dict(series))
    lines = ["| year | " + " | ".join(table.columns) + " |", "|---" + "|---:" * len(table.columns) + "|"]
    for year, row in table.iterrows():
        lines.append(f"| {year} | " + " | ".join(_pct(float(v)) for v in row.to_numpy()) + " |")
    return "\n".join(lines)


def _cut(series: Mapping[str, pd.Series], index: pd.DatetimeIndex) -> Dict[str, pd.Series]:
    return {name: s.reindex(index) for name, s in series.items()}


def build_portfolio_report(title: str, setup: str, control: str, periods: Mapping[str, Tuple[pd.DataFrame, pd.DataFrame]],
                           benches: Mapping[str, pd.Series], book: pd.DataFrame, book_note: str) -> str:
    """
    Full Markdown report.

    Args:
        title: Heading.
        setup: Setup name.
        control: Control setup name.
        periods: ``{period: (setup portfolio, control portfolio)}`` (``OpenLots.frame`` output).
        benches: ``{ETF: daily total returns}``.
        book: ``slot_book`` output.
        book_note: One line describing the book parameters.

    Returns:
        Markdown text.
    """
    parts: List[str] = [f"# {title}", "",
                        f"Calendar-time portfolios: every `{setup}` / `{control}` event is a lot bought at its entry "
                        "open and held 126 sessions (delisted: to the last close); the portfolio is the equal-weight "
                        "mean of the lots open each day. Total-return prices, P24 cost tiers on entry and exit. "
                        "ETFs over the same days. Period = signal period of the lots.", ""]
    for period, (main, ctrl) in periods.items():
        index = pd.DatetimeIndex(main.index)
        series = {f"{setup} (EW lots)": main["ret"], f"{control} (EW lots)": ctrl["ret"].reindex(index)}
        series.update(_cut(benches, index))
        parts += [f"## Signal period `{period}`", "",
                  f"{index[0].date()} … {index[-1].date()}; open lots: mean {main['n_open'].mean():.0f}, "
                  f"median {main['n_open'].median():.0f}, max {main['n_open'].max():.0f} "
                  f"(control mean {ctrl['n_open'].mean():.0f}).", "",
                  summary_table(series), "",
                  relative_table(setup, main["ret"], {control: ctrl["ret"], **_cut(benches, index)}), "",
                  yearly_table(series), ""]
    parts += ["## Slot book", "", book_note, ""]
    for label, start, end in DATE_WINDOWS:
        part = book[(book.index >= pd.Timestamp(start)) & (book.index <= pd.Timestamp(end))]
        if part.empty:
            continue
        index = pd.DatetimeIndex(part.index)
        series = {"book": part["ret"], **_cut(benches, index)}
        parts += [f"### {label}", "",
                  f"Held: mean {part['n_held'].mean():.0f}, max {part['n_held'].max():.0f}; signals taken "
                  f"{int(part['taken'].sum())}, extended {int(part['extended'].sum())}, skipped (book full) "
                  f"{int(part['skipped'].sum())}.", "",
                  summary_table(series), "",
                  relative_table("book", part["ret"], _cut(benches, index)), ""]
    parts += ["### Calendar years", "", yearly_table({"book": book["ret"], **_cut(benches, pd.DatetimeIndex(book.index))}), ""]
    return "\n".join(parts)
