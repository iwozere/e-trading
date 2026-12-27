"""
Event bench — setups as filters on the event rows, and the comparison report.

Every setup is compared on ``xs_<h>`` (net return minus the equal-weight universe entered the same day) with a
month-block bootstrap CI (P24 ``validation``), and against a control setup with a paired month-block CI of the
difference. The question each line answers: does the setup beat the universe, and does it beat the bare event it is
built from?
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.ml.pipeline.p24_falling_knife.validation import bootstrap_ci, paired_difference_ci
from src.ml.research.event_bench.config import HOLDOUT, KIND_POST, KIND_T3, EarningsParams

Mask = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class Setup:
    """A named filter on event rows and the setup it is compared with."""

    name: str
    kind: str
    mask: Mask
    control: Optional[str]
    note: str


def _all(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=frame.index)


def earnings_setups(params: EarningsParams = EarningsParams()) -> List[Setup]:
    """
    Book ch. 12 setups and their controls.

    Args:
        params: Thresholds (type-1 reaction).

    Returns:
        Setups in report order.
    """
    up = params.t1_min_reaction
    gap = params.t3_min_gap
    vol = params.t3_min_volume_ratio
    base: List[Setup] = [
        Setup("E0_all", KIND_POST, _all, None, "every report, entry d0+2"),
        Setup("R_up", KIND_POST, lambda f: f["reaction"] >= up, "E0_all", f"2-day reaction >= +{up:.0%}"),
        Setup("R_up_brk", KIND_POST, lambda f: (f["reaction"] >= up) & f["breakout"], "R_up", "R_up + close above 126-bar high"),
        Setup("T1", KIND_POST, lambda f: f["t1"], "R_up_brk", "type 1: R_up_brk out of a <=35% 63-bar range"),
        Setup("R_dn", KIND_POST, lambda f: f["reaction"] <= -up, "E0_all", f"2-day reaction <= -{up:.0%} (drift reference)"),
        Setup("T2", KIND_POST, lambda f: f["t2"], "E0_all", "type 2: pre-report shakeout, close above shakeout high"),
        Setup("GAPDN", KIND_POST, lambda f: (f["gap"] <= -gap) & (f["vol_ratio"] >= vol), "E0_all",
              f"gap <= -{gap:.0%} on >= {vol:g}x volume, entry d0+2 (type-3 control)"),
        Setup("T3", KIND_T3, _all, "GAPDN", "type 3: gap-down reclaimed gap-bar high within 3 bars"),
    ]
    out = list(base)
    for setup in base:
        out.append(Setup(f"{setup.name}+RESHE", setup.kind, _with_reshe(setup.mask), setup.name, f"{setup.name} and RESHE passed"))
    out.append(Setup("E0_all+REG", KIND_POST, lambda f: (f["re_yoy"] >= 0.20) & (f["re_qoq"] >= 0.08), "E0_all",
                     "RE growth only: latest year >= 20% and latest quarter >= 8% (no equity test)"))
    return out


def transcript_setups() -> List[Setup]:
    """
    Earnings-call text-change setups (``transcripts.py`` features, point-in-time quintiles; 1 = lowest).

    Returns:
        Setups in report order; every quintile setup is compared with all reports that have a matched call.
    """
    def quintile(column: str, value: int) -> Mask:
        return lambda f: f[column] == value

    out = [
        Setup("E0_all", KIND_POST, _all, None, "every report, entry d0+2"),
        Setup("TX_all", KIND_POST, lambda f: f["sim_prev"].notna(), "E0_all", "report with a matched call and a previous call"),
    ]
    labels = {"sim_prev": "similarity to the previous call", "sim_yoy": "similarity to the call a year earlier",
              "dsim": "similarity change vs the company's last 4 calls"}
    for column, label in labels.items():
        out.append(Setup(f"TX_{column}_q1", KIND_POST, quintile(f"q_{column}", 1), "TX_all", f"lowest quintile of {label} (changers)"))
        out.append(Setup(f"TX_{column}_q5", KIND_POST, quintile(f"q_{column}", 5), "TX_all", f"highest quintile of {label} (non-changers)"))
    return out


# Frozen on the train period 2026-11-10 (run 20261110-ch12) before the holdout was produced. Holdout tables show only
# these setups and their controls; the decision horizon is 126 sessions.
FROZEN_HOLDOUT = ("R_up_brk", "E0_all+RESHE", "R_up+RESHE", "E0_all+REG")


def holdout_setups(setups: Sequence[Setup], frozen: Sequence[str] = FROZEN_HOLDOUT) -> List[Setup]:
    """
    The frozen setups plus every control they are compared with, in report order.

    Args:
        setups: All setups.
        frozen: Names frozen for the holdout.

    Returns:
        Setups to show for the holdout period.
    """
    by_name = {s.name: s for s in setups}
    keep = set(frozen)
    for name in frozen:
        control = by_name[name].control
        while control:
            keep.add(control)
            control = by_name[control].control
    return [s for s in setups if s.name in keep]


def _with_reshe(mask: Mask) -> Mask:
    return lambda f: mask(f) & f["reshe"].astype(bool)


def select(events: pd.DataFrame, setup: Setup) -> pd.DataFrame:
    """
    Rows of one setup.

    Args:
        events: Bench event rows.
        setup: Setup.

    Returns:
        Matching rows, unflagged (no suspect corporate-action jump) only.
    """
    part = events[(events["kind"] == setup.kind) & ~events["suspect"].astype(bool)]
    return part[setup.mask(part).fillna(False).astype(bool)]


def setup_table(events: pd.DataFrame, setups: Sequence[Setup], horizon: int, period: str) -> pd.DataFrame:
    """
    One line per setup for one horizon and period.

    Args:
        events: Bench event rows (with ``xs_<h>``).
        setups: Setups.
        horizon: Holding sessions.
        period: Signal period.

    Returns:
        Frame with counts, mean excess and CIs, win rate, and the paired difference to the control.
    """
    column = f"xs_{horizon}"
    scoped = events[events["period"] == period]
    by_name: Dict[str, pd.DataFrame] = {}
    rows = []
    for setup in setups:
        part = select(scoped, setup).dropna(subset=[column])
        by_name[setup.name] = part
        ci = bootstrap_ci(part, column=column)
        row = {
            "setup": setup.name,
            "n": len(part),
            "months": int(ci["months"]),
            "mean_xs": ci["estimate"],
            "xs_lo": ci["lo"],
            "xs_hi": ci["hi"],
            "median_xs": float(part[column].median()) if len(part) else np.nan,
            "win_xs": float((part[column] > 0).mean()) if len(part) else np.nan,
            "mean_net": float(part[f"net_{horizon}"].mean()) if len(part) else np.nan,
            "control": setup.control or "",
            "diff": np.nan, "diff_lo": np.nan, "diff_hi": np.nan,
        }
        control = by_name.get(setup.control) if setup.control else None
        if control is not None and len(part) and len(control):
            diff = paired_difference_ci(part, control, column=column)
            row.update(diff=diff["estimate"], diff_lo=diff["lo"], diff_hi=diff["hi"])
        rows.append(row)
    return pd.DataFrame(rows)


def _pct(value: float) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value * 100:+.1f}%"


def _ci(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "—"
    mark = " *" if lo > 0 or hi < 0 else ""
    return f"{lo * 100:+.1f} … {hi * 100:+.1f}{mark}"


def markdown_table(table: pd.DataFrame) -> str:
    """
    Render a ``setup_table`` as Markdown (``*`` marks a CI excluding zero).

    Args:
        table: ``setup_table`` output.

    Returns:
        Markdown text.
    """
    lines = ["| setup | n | months | mean xs | 95% CI | median xs | win | vs control | diff | 95% CI |",
             "|---|---:|---:|---:|---|---:|---:|---|---:|---|"]
    for r in table.to_dict("records"):
        win = float(r["win_xs"])
        lines.append(f"| {r['setup']} | {r['n']} | {r['months']} | {_pct(float(r['mean_xs']))} | "
                     f"{_ci(float(r['xs_lo']), float(r['xs_hi']))} | {_pct(float(r['median_xs']))} | "
                     f"{'—' if not np.isfinite(win) else f'{win:.0%}'} | {r['control']} | {_pct(float(r['diff']))} | "
                     f"{_ci(float(r['diff_lo']), float(r['diff_hi']))} |")
    return "\n".join(lines)


def build_report(events: pd.DataFrame, setups: Sequence[Setup], horizons: Sequence[int], periods: Sequence[str],
                 title: str) -> str:
    """
    Full Markdown report.

    Args:
        events: Bench event rows.
        setups: Setups.
        horizons: Horizons to show.
        periods: Periods to show (in order).
        title: Heading.

    Returns:
        Markdown text.
    """
    parts = [f"# {title}", "",
             "`xs` = net return (P24 cost tiers) minus the equal-weight eligible universe entered the same open. "
             "CIs: month-block bootstrap; `*` = excludes zero. `diff` = setup minus its control, same months resampled.",
             "", "Setups:", ""]
    parts += [f"- **{s.name}** — {s.note}" for s in setups if "+RESHE" not in s.name]
    if any("+RESHE" in s.name for s in setups):
        parts += ["- **X+RESHE** — X restricted to RESHE passes (point-in-time filings), compared with X"]
    parts += [""]
    for period in periods:
        scoped = events[events["period"] == period]
        shown = holdout_setups(setups) if period == HOLDOUT else list(setups)
        parts += [f"## Period `{period}` ({len(scoped)} rows)", ""]
        if period == HOLDOUT:
            parts += [f"Frozen setups only: {', '.join(FROZEN_HOLDOUT)} (plus their controls). Decision horizon: 126 sessions.", ""]
        for h in horizons:
            parts += [f"### {h} sessions", "", markdown_table(setup_table(events, shown, h, period)), ""]
    return "\n".join(parts)


def write_report(run_dir: Path, events: pd.DataFrame, setups: Sequence[Setup], horizons: Sequence[int],
                 periods: Sequence[str], title: str) -> Path:
    """
    Write ``report.md`` into the run directory.

    Args:
        run_dir: Output directory.
        events: Bench event rows.
        setups: Setups.
        horizons: Horizons.
        periods: Periods.
        title: Heading.

    Returns:
        The report path.
    """
    path = run_dir / "report.md"
    path.write_text(build_report(events, setups, horizons, periods, title), encoding="utf-8")
    return path
