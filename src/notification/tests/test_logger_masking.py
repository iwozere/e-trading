"""Unit tests for the secret masking in log records."""

import logging
import sys

import pytest

from src.notification.logger import SensitiveDataFilter

_SECRET = "123456789012345678"


@pytest.mark.parametrize("url", [f"/GetStatement?q=1&t={_SECRET}&v=3", f"/SendRequest?t={_SECRET}&q=1", f"/v1?key={_SECRET}"])
def test_url_secrets_are_masked_in_messages_and_tracebacks(url: str) -> None:
    try:
        raise ConnectionError(f"Max retries exceeded with url: {url}")
    except ConnectionError:
        record = logging.LogRecord("x", logging.ERROR, "f.py", 1, "failed: %s", (url,), sys.exc_info())
    assert SensitiveDataFilter().filter(record)
    assert _SECRET not in logging.Formatter().format(record)
    assert "[MASKED]" in record.getMessage()


def test_short_names_are_left_alone_outside_a_url() -> None:
    text = "t=123456 key=value for start=20261230"
    record = logging.LogRecord("x", logging.INFO, "f.py", 1, text, None, None)
    SensitiveDataFilter().filter(record)
    assert record.getMessage() == text
