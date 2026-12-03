"""
Unit tests for AsyncTrendsAdapter (unofficial Google Trends explore/widgetdata endpoints).

No network: the aiohttp session is a mock whose ``get`` returns one scripted response per
call, in order. Covers the request helper, the post-429 cooldown and the per-ticker token
cache (both added after the 2026-12-03 P19 timeouts), message parsing and the summary.
"""

import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.sentiments.adapters.async_trends import AsyncTrendsAdapter


def _response(status: int, body: dict | None = None, raw: str | None = None) -> MagicMock:
    """An aiohttp-like response usable as ``async with session.get(...) as resp``."""
    resp = MagicMock()
    resp.status = status
    resp.text = AsyncMock(return_value=raw if raw is not None else ")]}'\n" + json.dumps(body or {}))
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=resp)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx


def _adapter(responses: list, cookies_fetched: bool = True) -> tuple[AsyncTrendsAdapter, MagicMock]:
    session = MagicMock()
    session.closed = False
    session.close = AsyncMock()
    session.get = MagicMock(side_effect=responses)
    adapter = AsyncTrendsAdapter(session=session, max_retries=2)
    adapter._cookies_fetched = cookies_fetched
    return adapter, session


def _explore(keyword: str) -> dict:
    return {"widgets": [{"id": "TIMESERIES", "token": f"tok-{keyword}", "request": {"keyword": keyword}}]}


def _timeline(*values: int) -> dict:
    return {"default": {"timelineData": [{"time": str(1764720000 + i * 3600), "value": [v]} for i, v in enumerate(values)]}}


def _tokens_sent(session: MagicMock) -> list:
    return [c.kwargs["params"].get("token") for c in session.get.call_args_list]


# ── Construction / cookies ─────────────────────────────────────────────────────


def test_initialization_defaults():
    adapter = AsyncTrendsAdapter(concurrency=2, rate_limit_delay=1.5)
    assert adapter.name == "trends"
    assert adapter.concurrency == 2
    assert adapter.rate_limit_delay == 1.5
    assert adapter.is_rate_limited() is False


@pytest.mark.asyncio
async def test_cookie_warm_up_runs_once_before_the_first_request():
    adapter, session = _adapter([_response(200), _response(200, _explore("AAA"))], cookies_fetched=False)

    await adapter._get_data("https://trends.google.com/trends/api/explore", {}, "ref")

    assert adapter._cookies_fetched is True
    assert session.get.call_args_list[0].args[0] == "https://trends.google.com/?geo=US"


@pytest.mark.asyncio
async def test_cookie_warm_up_network_error_is_not_fatal():
    adapter, _session = _adapter([aiohttp.ClientError("down")], cookies_fetched=False)

    assert await adapter._ensure_cookies() is False
    assert adapter._cookies_fetched is False


# ── Request helper ─────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_data_strips_the_jsonp_prefix():
    adapter, _session = _adapter([_response(200, {"ok": 1})])
    assert await adapter._get_data("u", {}, "ref") == {"ok": 1}


@pytest.mark.asyncio
async def test_get_data_returns_none_on_400():
    adapter, session = _adapter([_response(400)])
    assert await adapter._get_data("u", {}, "ref") is None
    assert session.get.call_count == 1


@pytest.mark.asyncio
async def test_get_data_retries_network_errors_then_gives_up():
    adapter, session = _adapter([aiohttp.ClientError("x")] * 3)
    with patch("src.common.sentiments.adapters.async_trends.asyncio.sleep", new=AsyncMock()):
        assert await adapter._get_data("u", {}, "ref") is None
    assert session.get.call_count == 3  # max_retries=2 -> 3 attempts


@pytest.mark.asyncio
async def test_get_data_returns_none_on_invalid_json():
    adapter, _session = _adapter([_response(200, raw="not json")] * 3)
    with patch("src.common.sentiments.adapters.async_trends.asyncio.sleep", new=AsyncMock()):
        assert await adapter._get_data("u", {}, "ref") is None


# ── 429 cooldown ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_429_starts_a_cooldown_without_sleeping_or_retrying():
    adapter, session = _adapter([_response(429)])

    assert await adapter.fetch_messages("AAA") == []
    assert adapter.is_rate_limited()
    assert session.get.call_count == 1


@pytest.mark.asyncio
async def test_requests_are_skipped_during_the_cooldown():
    adapter, session = _adapter([_response(429)])
    await adapter.fetch_messages("AAA")

    summary = await adapter.fetch_summary("BBB")

    assert session.get.call_count == 1  # BBB never hit the network
    assert summary["error"] == "rate_limited"
    assert summary["mentions"] == 0


@pytest.mark.asyncio
async def test_requests_resume_after_the_cooldown():
    adapter, session = _adapter([_response(200, _explore("AAA")), _response(200, _timeline(5))])
    adapter._rate_limited_until = time.time() - 1

    assert [m["search_volume"] for m in await adapter.fetch_messages("AAA")] == [5]
    assert session.get.call_count == 2


# ── Tokens ─────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_tokens_are_cached_per_ticker():
    adapter, session = _adapter(
        [
            _response(200, _explore("AAA")),
            _response(200, _timeline(10)),
            _response(200, _explore("BBB")),
            _response(200, _timeline(20)),
            _response(200, _timeline(11)),  # AAA again: reuses its token, no explore call
        ]
    )

    aaa = await adapter.fetch_messages("AAA")
    bbb = await adapter.fetch_messages("BBB")
    aaa_again = await adapter.fetch_messages("aaa")

    assert [m["search_volume"] for m in aaa] == [10]
    assert [m["search_volume"] for m in bbb] == [20]
    assert [m["search_volume"] for m in aaa_again] == [11]
    assert _tokens_sent(session) == [None, "tok-AAA", None, "tok-BBB", "tok-AAA"]


@pytest.mark.asyncio
async def test_expired_tokens_are_fetched_again():
    adapter, session = _adapter(
        [_response(200, _explore("AAA")), _response(200, _timeline(1)), _response(200, _explore("AAA")), _response(200, _timeline(2))]
    )
    await adapter.fetch_messages("AAA")
    tokens, _expiry = adapter._tokens["AAA"]
    adapter._tokens["AAA"] = (tokens, time.time() - 1)

    await adapter.fetch_messages("AAA")

    assert _tokens_sent(session) == [None, "tok-AAA", None, "tok-AAA"]


# ── Messages / summary ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_fetch_messages_parses_the_timeline():
    adapter, _session = _adapter([_response(200, _explore("AAA")), _response(200, _timeline(75, 82))])

    msgs = await adapter.fetch_messages("AAA")

    assert [m["search_volume"] for m in msgs] == [75, 82]
    assert all(m["provider"] == "trends" for m in msgs)
    assert msgs[0]["id"] == "trends_1764720000"


@pytest.mark.asyncio
async def test_fetch_messages_without_a_timeseries_widget_is_empty():
    adapter, session = _adapter([_response(200, {"widgets": [{"id": "GEO_MAP", "token": "t"}]})])
    assert await adapter.fetch_messages("AAA") == []
    assert session.get.call_count == 1


@pytest.mark.asyncio
async def test_fetch_messages_when_explore_fails_is_empty():
    adapter, _session = _adapter([_response(400)])
    assert await adapter.fetch_messages("AAA") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("values", "direction"),
    [
        ([10] * 6 + [50] * 5, 1),  # last 5 above the 5 before them
        ([50] * 6 + [10] * 5, -1),
        ([30] * 11, 0),
        ([10, 90], 0),  # too few points to call a direction
    ],
)
async def test_fetch_summary_trend_direction(values, direction):
    adapter, _session = _adapter([_response(200, _explore("AAA")), _response(200, _timeline(*values))])

    summary = await adapter.fetch_summary("AAA")

    assert summary["trend_direction"] == direction
    assert summary["sentiment_score"] == pytest.approx(direction * 0.2)
    assert summary["mentions"] == len(values)
    assert summary["total_search_volume"] == sum(values)
    assert "error" not in summary


@pytest.mark.asyncio
async def test_close_closes_the_session():
    adapter, session = _adapter([])
    await adapter.close()
    session.close.assert_awaited_once()
