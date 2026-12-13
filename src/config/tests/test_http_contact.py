"""Tests for the contact in User-Agent strings."""

import sys
from collections.abc import Iterator
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.config import http_contact


@pytest.fixture(autouse=True)
def fresh_contact() -> Iterator[None]:
    """Drop the cached contact around each test."""
    http_contact._contact.cache_clear()
    yield
    http_contact._contact.cache_clear()


def test_contact_user_agent_uses_configured_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http_contact, "get_api_key", {http_contact.CONTACT_KEY: " ops@example.com "}.get)
    assert http_contact.contact_user_agent("KestrelBot") == "KestrelBot ops@example.com"


@pytest.mark.parametrize("value", [None, "", "  "])
def test_contact_user_agent_falls_back_to_repository_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    monkeypatch.setattr(http_contact, "get_api_key", {http_contact.CONTACT_KEY: value}.get)
    assert http_contact.contact_user_agent() == f"e-trading-research {http_contact.FALLBACK_CONTACT}"
