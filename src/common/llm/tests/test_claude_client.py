"""Tests for ClaudeClient: CLI first, API fallback."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.common.llm import claude_client
from src.common.llm.claude_cli_runner import CliResponse, LLMAuthError, LLMError, LLMQuotaExhausted, LLMTimeout, LLMUnavailable
from src.common.llm.claude_client import ClaudeClient, reset_cli_block


@pytest.fixture(autouse=True)
def _clear_block() -> Any:
    reset_cli_block()
    yield
    reset_cli_block()


class FakeCli:
    """Returns a canned response or raises the given errors in order."""

    def __init__(self, errors: Optional[List[LLMError]] = None, output: Optional[Dict[str, Any]] = None) -> None:
        self.errors = list(errors or [])
        self.output = output or {}
        self.calls = 0

    def run(self, *, model: str, system_prompt: str, input_text: str, schema: Any = None) -> CliResponse:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return CliResponse(output=self.output, text='{"ok": true}', model=model, duration_ms=900, cost_usd=0.02, input_tokens=100, output_tokens=20)


def _api_response(blocks: List[Any], stop_reason: str = "end_turn") -> Any:
    return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=50, output_tokens=10), stop_reason=stop_reason)


def _api_factory(response: Any) -> MagicMock:
    api = MagicMock()
    api.messages.create.return_value = response
    return api


def _client(cli: FakeCli, api: Optional[MagicMock] = None, backend: str = "auto", api_key: str = "sk-test") -> ClaudeClient:
    api = api or _api_factory(_api_response([SimpleNamespace(type="text", text="from api")]))
    return ClaudeClient(backend, cli_runner=cli, api_key=api_key, api_client_factory=lambda key: api)  # type: ignore[arg-type]


def test_cli_success_does_not_touch_api() -> None:
    api = _api_factory(_api_response([]))
    result = _client(FakeCli(), api).complete(model="m", system_prompt="s", user_prompt="u")
    assert result.backend == "cli"
    assert result.text == '{"ok": true}'
    assert (result.tokens_in, result.tokens_out) == (100, 20)
    api.messages.create.assert_not_called()


def test_cli_failure_falls_back_to_api() -> None:
    cli = FakeCli(errors=[LLMTimeout("slow")])
    result = _client(cli).complete(model="m", system_prompt="s", user_prompt="u")
    assert result.backend == "api"
    assert result.text == "from api"
    assert result.notional_cost_usd is None


def test_timeout_does_not_block_cli() -> None:
    cli = FakeCli(errors=[LLMTimeout("slow")])
    client = _client(cli)
    client.complete(model="m", system_prompt="s", user_prompt="u")
    assert client.complete(model="m", system_prompt="s", user_prompt="u").backend == "cli"
    assert cli.calls == 2


@pytest.mark.parametrize("error", [LLMQuotaExhausted("limit"), LLMAuthError("logged out"), LLMUnavailable("no home")])
def test_quota_auth_or_unavailable_blocks_cli_for_later_calls(error: LLMError) -> None:
    cli = FakeCli(errors=[error])
    client = _client(cli)
    assert client.complete(model="m", system_prompt="s", user_prompt="u").backend == "api"
    assert client.complete(model="m", system_prompt="s", user_prompt="u").backend == "api"
    assert cli.calls == 1
    # The block is process-wide, so a new client skips the CLI too.
    assert _client(cli).complete(model="m", system_prompt="s", user_prompt="u").backend == "api"
    assert cli.calls == 1


def test_cli_failure_without_api_key_raises() -> None:
    with pytest.raises(LLMQuotaExhausted):
        _client(FakeCli(errors=[LLMQuotaExhausted("limit")]), api_key="").complete(model="m", system_prompt="s", user_prompt="u")


def test_cli_only_backend_does_not_fall_back() -> None:
    api = _api_factory(_api_response([]))
    with pytest.raises(LLMError):
        _client(FakeCli(errors=[LLMError("boom")]), api, backend="cli").complete(model="m", system_prompt="s", user_prompt="u")
    api.messages.create.assert_not_called()


def test_api_only_backend_skips_cli() -> None:
    cli = FakeCli()
    assert _client(cli, backend="api").complete(model="m", system_prompt="s", user_prompt="u").backend == "api"
    assert cli.calls == 0


def test_backend_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(claude_client.BACKEND_ENV, "API")
    assert ClaudeClient(api_key="k").backend == "api"
    monkeypatch.setenv(claude_client.BACKEND_ENV, "bogus")
    with pytest.raises(ValueError):
        ClaudeClient(api_key="k")


def test_api_structured_uses_forced_tool() -> None:
    api = _api_factory(_api_response([SimpleNamespace(type="text", text="thinking"), SimpleNamespace(type="tool_use", input={"picks": [1]})], "tool_use"))
    schema = {"$schema": "x", "type": "object"}
    result = _client(FakeCli(), api, backend="api").complete(model="m", system_prompt="s", user_prompt="u", schema=schema, max_tokens=99)
    assert result.output == {"picks": [1]}
    kwargs = api.messages.create.call_args.kwargs
    assert kwargs["tools"][0]["input_schema"] == {"type": "object"}
    assert kwargs["tool_choice"] == {"type": "tool", "name": kwargs["tools"][0]["name"]}
    assert kwargs["max_tokens"] == 99


def test_api_truncation_raises() -> None:
    api = _api_factory(_api_response([SimpleNamespace(type="tool_use", input={})], "max_tokens"))
    with pytest.raises(LLMError, match="truncated at max_tokens"):
        _client(FakeCli(), api, backend="api").complete(model="m", system_prompt="s", user_prompt="u", schema={"type": "object"})


def test_api_structured_without_tool_block_raises() -> None:
    api = _api_factory(_api_response([SimpleNamespace(type="text", text="no tool")]))
    with pytest.raises(LLMError, match="no tool_use block"):
        _client(FakeCli(), api, backend="api").complete(model="m", system_prompt="s", user_prompt="u", schema={"type": "object"})
