"""Tests for P20 Kestrel LLM client — cost calculation, JSON parsing and backend costs."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

from unittest.mock import MagicMock

from src.common.llm.claude_cli_runner import LLMError
from src.common.llm.claude_client import ClaudeClient, ClaudeResult
from src.ml.pipeline.p20_kestrel.llm.client import _PRICING, KestrelLLMClient, _compute_cost, parse_json_text


def test_compute_cost_haiku():
    """Cost computation for haiku model."""
    cost = _compute_cost("claude-haiku-4-5-20251001", tokens_in=1000, tokens_out=500)
    assert cost > 0
    pricing = _PRICING["claude-haiku-4-5-20251001"]
    expected = 1000 * pricing["in"] + 500 * pricing["out"]
    assert abs(cost - expected) < 1e-9


def test_compute_cost_sonnet():
    """Cost computation for sonnet model."""
    cost = _compute_cost("claude-sonnet-4-6", tokens_in=2000, tokens_out=1000)
    assert cost > 0


def test_compute_cost_zero_tokens():
    """Zero-token call returns zero cost."""
    cost = _compute_cost("claude-haiku-4-5-20251001", tokens_in=0, tokens_out=0)
    assert cost == 0.0


def test_compute_cost_unknown_model():
    """Unknown model falls back to sonnet pricing."""
    cost_known = _compute_cost("claude-sonnet-4-6", tokens_in=100, tokens_out=100)
    cost_unknown = _compute_cost("claude-unknown-9000", tokens_in=100, tokens_out=100)
    assert cost_unknown == cost_known


def test_pricing_dict_has_required_keys():
    """Pricing dict has entries for haiku and sonnet."""
    assert "claude-haiku-4-5-20251001" in _PRICING
    assert "claude-sonnet-4-6" in _PRICING
    for prices in _PRICING.values():
        assert "in" in prices
        assert "out" in prices
        assert prices["in"] > 0
        assert prices["out"] > 0


def test_parse_json_text_plain_and_fenced():
    """Plain JSON and ```json fenced JSON both parse; other text gives None."""
    assert parse_json_text('{"verdict": "advance"}') == {"verdict": "advance"}
    assert parse_json_text('```json\n{"verdict": "pass"}\n```') == {"verdict": "pass"}
    assert parse_json_text("not json") is None
    assert parse_json_text("[1, 2]") is None


def _kestrel(backend: str, text: str = '{"verdict": "advance"}') -> KestrelLLMClient:
    fake = MagicMock(spec=ClaudeClient)
    fake.complete.return_value = ClaudeResult(output={}, text=text, model="claude-sonnet-4-6", backend=backend, tokens_in=2000, tokens_out=1000)
    return KestrelLLMClient(client=fake)


def test_cli_calls_cost_nothing():
    """Subscription CLI calls are recorded at $0 so they don't use the API budget."""
    result = _kestrel("cli")._call_llm("s", "u", "claude-sonnet-4-6", 512)
    assert result is not None
    output, tokens_in, tokens_out, cost = result
    assert output == {"verdict": "advance"}
    assert (tokens_in, tokens_out) == (2000, 1000)
    assert cost == 0.0


def test_api_calls_are_priced():
    """API fallback calls are priced from the token counts."""
    result = _kestrel("api")._call_llm("s", "u", "claude-sonnet-4-6", 512)
    assert result is not None
    cost = result[3]
    assert cost == _compute_cost("claude-sonnet-4-6", 2000, 1000)


def test_failed_call_returns_none():
    """When both backends fail the client returns None instead of raising."""
    fake = MagicMock(spec=ClaudeClient)
    fake.complete.side_effect = LLMError("down")
    assert KestrelLLMClient(client=fake)._call_llm("s", "u", "m", 512) is None
