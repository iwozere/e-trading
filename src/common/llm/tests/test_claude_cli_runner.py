"""Tests for ClaudeCliRunner with a fake subprocess runner."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from src.common.llm.claude_cli_runner import (
    ClaudeCliRunner,
    LLMAuthError,
    LLMError,
    LLMQuotaExhausted,
    LLMTimeout,
    LLMUnavailable,
    parse_envelope,
)


class FakeRun:
    """Records the call and returns a canned CompletedProcess."""

    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0, exc: Optional[BaseException] = None) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.exc = exc
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, cmd: List[str], **kwargs: Any) -> "subprocess.CompletedProcess[str]":
        self.calls.append({"cmd": cmd, **kwargs})
        if self.exc is not None:
            raise self.exc
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


def _envelope(**overrides: Any) -> str:
    env: Dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "hello",
        "total_cost_usd": 0.0123,
        "duration_ms": 1500,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7},
    }
    env.update(overrides)
    return json.dumps(env)


def _runner(tmp_path: Path, fake: FakeRun) -> ClaudeCliRunner:
    return ClaudeCliRunner("claude", cwd=tmp_path / "cwd", runner=fake, env={"ANTHROPIC_API_KEY": "sk-secret", "PATH": "/bin"})


def test_text_call_returns_result_and_usage(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope())
    response = _runner(tmp_path, fake).run(model="claude-haiku-4-5", system_prompt="sys", input_text="hi")
    assert response.text == "hello"
    assert response.output == {}
    assert response.input_tokens == 15
    assert response.output_tokens == 7
    assert response.cost_usd == pytest.approx(0.0123)
    call = fake.calls[0]
    assert call["input"] == "hi"
    assert "--json-schema" not in call["cmd"]
    assert call["cmd"][call["cmd"].index("--model") + 1] == "claude-haiku-4-5"


def test_api_key_is_stripped_from_env(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope())
    _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")
    env = fake.calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env
    assert env["DISABLE_AUTOUPDATER"] == "1"
    assert (tmp_path / "cwd").is_dir()


def test_structured_output_and_schema_without_meta_key(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope(structured_output={"verdict": "advance"}))
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"}
    response = _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i", schema=schema)
    assert response.output == {"verdict": "advance"}
    cmd = fake.calls[0]["cmd"]
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == {"type": "object"}


def test_structured_output_falls_back_to_result_json(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope(result='{"a": 1}'))
    response = _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i", schema={"type": "object"})
    assert response.output == {"a": 1}


def test_missing_structured_output_raises(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope(result="not json"))
    with pytest.raises(LLMError, match="no structured output"):
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i", schema={"type": "object"})


def test_quota_error_by_status(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope(is_error=True, api_error_status=429, result="x"), stderr="[claude-code:api_error] {}", returncode=1)
    with pytest.raises(LLMQuotaExhausted) as info:
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")
    assert info.value.code == "api_error"


def test_quota_error_by_text(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope(is_error=True, result="Claude usage limit reached. Your limit will reset at 5pm"), returncode=1)
    with pytest.raises(LLMQuotaExhausted):
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")


def test_auth_error(tmp_path: Path) -> None:
    fake = FakeRun(stdout="", stderr="Invalid API key · Please run /login", returncode=1)
    with pytest.raises(LLMAuthError):
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")


def test_other_error(tmp_path: Path) -> None:
    fake = FakeRun(stdout=_envelope(is_error=True, result="model not found"), stderr="[claude-code:unrecognized_model] {}", returncode=1)
    with pytest.raises(LLMError) as info:
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")
    assert type(info.value) is LLMError
    assert info.value.code == "unrecognized_model"


def test_timeout(tmp_path: Path) -> None:
    fake = FakeRun(exc=subprocess.TimeoutExpired(cmd="claude", timeout=1))
    with pytest.raises(LLMTimeout):
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")


def test_missing_binary_is_auth_error(tmp_path: Path) -> None:
    fake = FakeRun(exc=FileNotFoundError("claude"))
    with pytest.raises(LLMAuthError) as info:
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")
    assert info.value.code == "not_installed"


def test_uncreatable_cwd_is_unavailable(tmp_path: Path) -> None:
    """A sandbox that hides the home folder must give an LLMError, so the API fallback runs (2026-12-07)."""
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")
    fake = FakeRun(stdout=_envelope())
    runner = ClaudeCliRunner("claude", cwd=blocker / "cwd", runner=fake, env={})
    with pytest.raises(LLMUnavailable) as info:
        runner.run(model="m", system_prompt="s", input_text="i")
    assert info.value.code == "cwd_unavailable"
    assert fake.calls == []


def test_unstartable_binary_is_unavailable(tmp_path: Path) -> None:
    fake = FakeRun(exc=PermissionError(13, "Permission denied"))
    with pytest.raises(LLMUnavailable) as info:
        _runner(tmp_path, fake).run(model="m", system_prompt="s", input_text="i")
    assert info.value.code == "start_failed"


def test_parse_envelope_skips_log_lines() -> None:
    assert parse_envelope('some log line\n{"type": "result"}\n') == {"type": "result"}
    assert parse_envelope("") is None
    assert parse_envelope("[1, 2]") is None
