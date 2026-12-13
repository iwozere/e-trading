"""Tests for the P20 Kestrel run-script helpers."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.ml.pipeline.p20_kestrel.jobs.run_common import exit_if_all_failed


def test_exit_if_all_failed_exits_when_nothing_succeeded() -> None:
    """Five failed dossiers and no good one is a failed run (2026-12-07..11 went unnoticed)."""
    with pytest.raises(SystemExit) as info:
        exit_if_all_failed({"dossiers_ok": 0, "errors": 5}, "dossiers_ok")
    assert info.value.code == 1


@pytest.mark.parametrize("result", [{"dossiers_ok": 1, "errors": 4}, {"dossiers_ok": 0, "errors": 0}])
def test_exit_if_all_failed_passes_partial_success_and_empty_runs(result: dict[str, int]) -> None:
    exit_if_all_failed(result, "dossiers_ok")
