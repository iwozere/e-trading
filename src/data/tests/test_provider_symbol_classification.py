"""Dash-form share classes are stocks (BRK-B had no provider in P18 until 2026-12)."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.provider_selector import ProviderSelector


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [("BRK-B", "stock"), ("BF-B", "stock"), ("BAC-PL", "stock"), ("AAPL", "stock"), ("BTCUSDT", "crypto"), ("BTC-USD", "crypto")],
)
def test_symbol_type(symbol, expected):
    """Share classes route to the stock providers; crypto is unchanged."""
    assert ProviderSelector()._classify_symbol(symbol) == expected
