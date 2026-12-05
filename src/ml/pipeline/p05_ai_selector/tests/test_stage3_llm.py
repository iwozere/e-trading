"""Tests for Stage3LLMSynthesizer — fakes the Claude backends."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

from src.common.llm.claude_cli_runner import LLMError
from src.common.llm.claude_client import ClaudeClient, ClaudeResult
from src.ml.pipeline.p05_ai_selector.stages.stage3_llm_synthesizer import _PICKS_SCHEMA, Stage3LLMSynthesizer


def _make_stage2_df(n: int = 5) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "ticker": f"TICK{i}",
                "asset_type": "equity",
                "last_price": 100.0 + i,
                "market_cap_b": 5.0,
                "total_score": 100.0 - i * 5,
                "momentum_score": 30.0,
                "fundamental_score": 20.0,
                "p18_score": 0.0,
                "volume_surge_ratio": 1.2,
                "earnings_flag": False,
                "earnings_date": "",
                "fundamentals_available": True,
                "signal_breakdown": "{}",
            }
        )
    return pd.DataFrame(rows)


def _make_mock_pick(rank: int = 1, confidence: int = 7) -> dict:
    return {
        "rank": rank,
        "ticker": f"TICK{rank - 1}",
        "confidence": confidence,
        "bias": "long",
        "thesis": "A compelling thesis.",
        "risk_factors": ["Macro headwinds"],
        "time_horizon": "3-6 months",
        "exit_strategy": {
            "add_conditions": ["Dip to $90 on volume"],
            "hold_conditions": ["Revenue growth > 10%"],
            "thesis_breakers": ["Revenue misses by >5%", "CEO departure"],
            "profit_targets": [{"price_level": 120, "action": "Trim 25%", "note": "lock gains"}],
            "time_horizon_note": "Patience is the edge here.",
        },
    }


def _make_mock_claude_response(
    picks: list, notification_override: bool = False, stop_reason: str = "tool_use"
) -> MagicMock:
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.input = {
        "picks": picks,
        "market_context": "Markets are showing resilience.",
        "notification_override": notification_override,
    }
    usage = MagicMock()
    usage.input_tokens = 8000
    usage.output_tokens = 3000
    response = MagicMock()
    response.content = [tool_block]
    response.usage = usage
    response.stop_reason = stop_reason
    return response


@pytest.fixture()
def synthesizer():
    return Stage3LLMSynthesizer(model="claude-sonnet-4-6", client=MagicMock(spec=ClaudeClient))


class TestBuildDataPackets:
    def test_build_data_packets_structure(self, synthesizer):
        """Each packet has the required top-level keys from spec §7.1."""
        df = _make_stage2_df(3)
        packets = synthesizer._build_data_packets(df)

        assert len(packets) == 3
        required_keys = {
            "ticker",
            "asset_type",
            "price",
            "technicals",
            "fundamentals",
            "institutional_flow",
            "contextual",
            "deterministic_score",
        }
        for packet in packets:
            assert required_keys.issubset(packet.keys())


class TestParseResponse:
    def test_parse_response_valid(self, synthesizer):
        """Valid tool response is parsed correctly."""
        picks = [_make_mock_pick(i + 1) for i in range(5)]
        raw = {
            "tool_input": {
                "picks": picks,
                "market_context": "Positive backdrop.",
                "notification_override": False,
            },
            "tokens_used": 11000,
        }

        result = synthesizer._parse_response(raw)
        assert len(result["picks"]) == 5
        assert result["market_context"] == "Positive backdrop."
        assert result["tokens_used"] == 11000

    def test_parse_response_missing_picks_raises(self, synthesizer):
        """Missing 'picks' key raises ValueError."""
        raw = {"tool_input": {"market_context": "ok"}, "tokens_used": 0}
        with pytest.raises(ValueError, match="missing 'picks'"):
            synthesizer._parse_response(raw)

    def test_notification_override_extracted(self, synthesizer):
        """notification_override=True is passed through."""
        picks = [_make_mock_pick(i + 1) for i in range(5)]
        raw = {
            "tool_input": {
                "picks": picks,
                "market_context": "",
                "notification_override": True,
            },
            "tokens_used": 5000,
        }
        result = synthesizer._parse_response(raw)
        assert result["notification_override"] is True

    def test_high_confidence_sets_override(self, synthesizer):
        """A pick with confidence >= 9 auto-sets notification_override even if LLM returned False."""
        picks = [_make_mock_pick(i + 1, confidence=9 if i == 0 else 7) for i in range(5)]
        raw = {
            "tool_input": {
                "picks": picks,
                "market_context": "",
                "notification_override": False,
            },
            "tokens_used": 5000,
        }
        result = synthesizer._parse_response(raw)
        assert result["notification_override"] is True


def _api_synthesizer(response: MagicMock) -> Stage3LLMSynthesizer:
    """A synthesizer whose client goes straight to a fake Anthropic API returning `response`."""
    api = MagicMock()
    api.messages.create.return_value = response
    client = ClaudeClient("api", api_key="fake-key", api_client_factory=lambda key: api)
    return Stage3LLMSynthesizer(model="claude-sonnet-4-6", client=client)


class TestCallClaude:
    def test_call_passes_schema_and_returns_output(self, synthesizer):
        """The schema goes to the client and its output comes back as tool_input."""
        picks = [_make_mock_pick(i + 1) for i in range(5)]
        output = {"picks": picks, "market_context": "ok", "notification_override": False}
        synthesizer._client.complete.return_value = ClaudeResult(output=output, text="", model="claude-sonnet-4-6", backend="cli", tokens_in=900, tokens_out=100)
        raw = synthesizer._call_claude([{"ticker": "X"}])
        assert raw["tool_input"] == output
        assert raw["tokens_used"] == 1000
        assert raw["backend"] == "cli"
        kwargs = synthesizer._client.complete.call_args.kwargs
        assert kwargs["schema"] is _PICKS_SCHEMA
        assert kwargs["model"] == "claude-sonnet-4-6"

    def test_max_tokens_truncation_raises(self):
        """An API response truncated at max_tokens raises a clear error, not empty picks."""
        picks = [_make_mock_pick(i + 1) for i in range(5)]
        synthesizer = _api_synthesizer(_make_mock_claude_response(picks, stop_reason="max_tokens"))
        with pytest.raises(LLMError, match="truncated at max_tokens"):
            synthesizer._call_claude([{"ticker": "X"}])

    def test_tool_use_block_not_first(self):
        """The tool_use block is selected by type even when a text block comes first."""
        picks = [_make_mock_pick(i + 1) for i in range(5)]
        response = _make_mock_claude_response(picks)
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "preamble"
        response.content = [text_block, response.content[0]]
        raw = _api_synthesizer(response)._call_claude([{"ticker": "X"}])
        assert raw["tool_input"]["picks"] == picks
        assert raw["tokens_used"] == 11000

    def test_no_tool_use_block_raises(self):
        """An API response with no tool_use block raises a clear error."""
        response = _make_mock_claude_response([])
        text_block = MagicMock()
        text_block.type = "text"
        text_block.text = "no tool"
        response.content = [text_block]
        with pytest.raises(LLMError, match="no tool_use block"):
            _api_synthesizer(response)._call_claude([{"ticker": "X"}])
