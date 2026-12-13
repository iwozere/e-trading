"""
Claude Code CLI (``claude -p``) as an LLM backend, billed to the Claude subscription the CLI is logged in with.

Ported from ``_ideas`` (``nightly_core/llm/cli_runner.py``), which was checked on the Pi with Claude Code 2.1.330:
- ``--output-format json`` prints one envelope: ``type: result``, ``subtype: success``, ``is_error``, ``result`` (text),
  ``structured_output`` (the parsed object when ``--json-schema`` is given), ``api_error_status``, ``total_cost_usd``,
  ``usage``, ``duration_ms``, ``num_turns``, ``credential_expires_at``.
- Structured output uses an internal tool call, so ``num_turns`` is 2; ``--max-turns 2`` leaves room for it.
- On errors the CLI exits 1, prints ``[claude-code:<code>] {…}`` on stderr and still an envelope on stdout.
- ``--restricted`` removes the command-running tools and WebFetch and ignores user/project settings.
- ``DISABLE_AUTOUPDATER=1`` keeps the CLI from updating itself in the middle of a scheduled run.

The usage-limit error text could not be produced on purpose. It is detected by ``api_error_status == 429`` and
`QUOTA_PATTERNS`; every error envelope is logged in full, so the patterns can be tightened when it first happens.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_TURNS = 2
DEFAULT_CWD = Path.home() / ".cache" / "e-trading" / "claude-cli"

QUOTA_PATTERNS = re.compile(
    r"usage limit|rate[ _-]?limit|limit (?:reached|exceeded)|(?:5-hour|five-hour|weekly|daily) limit|limit will reset|resets? at|too many requests|quota",
    re.IGNORECASE,
)
AUTH_PATTERNS = re.compile(
    r"not logged in|/login|log ?in again|authenticat|unauthori[sz]ed|oauth|credential|subscription|invalid api key",
    re.IGNORECASE,
)
_STDERR_CODE = re.compile(r"\[claude-code:([a-z0-9_]+)\]")
# Never let the CLI switch to API billing because a key is in the environment.
_STRIPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class LLMError(Exception):
    """A Claude call failed; `code` is the CLI error code when known (e.g. ``unrecognized_model``)."""

    def __init__(self, message: str, *, code: Optional[str] = None, envelope: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(message)
        self.code = code
        self.envelope: Dict[str, Any] = dict(envelope or {})


class LLMQuotaExhausted(LLMError):
    """The subscription's usage or rate limit is reached."""


class LLMAuthError(LLMError):
    """The CLI is not logged in, the login expired or the subscription ended."""


class LLMTimeout(LLMError):
    """The CLI didn't answer in time."""


class LLMUnavailable(LLMError):
    """The OS refused to run the CLI here (e.g. a systemd sandbox hides the home folder); retrying won't help."""


@dataclass(frozen=True)
class CliResponse:
    """A successful CLI call."""

    output: Dict[str, Any]
    text: str
    model: str
    duration_ms: int
    cost_usd: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    credential_expires_at: Any = None
    envelope: Dict[str, Any] = field(default_factory=dict, repr=False)


def find_claude_binary() -> str:
    """
    Locate the ``claude`` command.

    Order: ``CLAUDE_CLI_BIN``, the PATH, then ``~/.local/bin/claude`` (the native installer's location, which systemd
    services usually don't have on their PATH).

    Returns:
        The command to run; ``"claude"`` when nothing was found, so the call fails with a clear "not installed" error.
    """
    configured = os.environ.get("CLAUDE_CLI_BIN", "").strip()
    if configured:
        return configured
    found = shutil.which("claude")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "claude"
    return str(local) if local.exists() else "claude"


def parse_envelope(stdout: str) -> Optional[Dict[str, Any]]:
    """
    Parse the JSON envelope the CLI prints, tolerating log lines before it.

    Returns:
        The envelope dict, or None when stdout holds no JSON object.
    """
    text = stdout.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        value = None
        for line in reversed(text.splitlines()):
            if line.lstrip().startswith("{"):
                try:
                    value = json.loads(line)
                    break
                except ValueError:
                    continue
    return value if isinstance(value, dict) else None


def _error_texts(envelope: Optional[Mapping[str, Any]], stderr: str) -> List[str]:
    texts = [stderr]
    if envelope:
        texts += [str(envelope.get(k) or "") for k in ("result", "subtype", "terminal_reason", "errors")]
    return texts


def is_quota_error(envelope: Optional[Mapping[str, Any]], stderr: str) -> bool:
    """True when the failure looks like a usage or rate limit."""
    if envelope and envelope.get("api_error_status") == 429:
        return True
    return any(QUOTA_PATTERNS.search(t) for t in _error_texts(envelope, stderr))


def is_auth_error(envelope: Optional[Mapping[str, Any]], stderr: str) -> bool:
    """True when the failure looks like a missing or expired login or an ended subscription."""
    if envelope and envelope.get("api_error_status") in (401, 403):
        return True
    return any(AUTH_PATTERNS.search(t) for t in _error_texts(envelope, stderr))


class ClaudeCliRunner:
    """
    Run one prompt through ``claude -p`` with tools, MCP servers, settings and session storage switched off.

    Args:
        binary: The CLI command (default: `find_claude_binary`; tests pass ``[python, stub.py]``).
        cwd: Empty working directory without ``CLAUDE.md`` (created if missing).
        timeout_s: Per call.
        max_turns: See the module docstring.
        runner: ``subprocess.run`` replacement for tests.
        env: Environment for the CLI (default: this process's, without API keys).
    """

    def __init__(
        self,
        binary: Optional[Union[str, Sequence[str]]] = None,
        *,
        cwd: Path = DEFAULT_CWD,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_turns: int = DEFAULT_MAX_TURNS,
        runner: Optional[Runner] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        if binary is None:
            binary = find_claude_binary()
        self.binary = [binary] if isinstance(binary, str) else list(binary)
        self.cwd = cwd
        self.timeout_s = timeout_s
        self.max_turns = max_turns
        self._run: Runner = runner or subprocess.run
        base = dict(os.environ if env is None else env)
        self.env = {k: v for k, v in base.items() if k not in _STRIPPED_ENV}
        self.env["DISABLE_AUTOUPDATER"] = "1"

    def command(self, *, model: str, system_prompt: str, schema: Optional[Mapping[str, Any]]) -> List[str]:
        """
        Build the command line; the prompt itself goes in on stdin.

        Args:
            model: Model id or alias (``claude-sonnet-4-6``, ``sonnet``).
            system_prompt: Replaces Claude Code's own system prompt.
            schema: JSON schema for structured output, or None for plain text.

        Returns:
            The argument list.
        """
        cmd = [
            *self.binary,
            "-p",
            "--model",
            model,
            "--output-format",
            "json",
            "--tools",
            "",
            "--restricted",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--max-turns",
            str(self.max_turns),
            "--system-prompt",
            system_prompt,
        ]
        if schema is not None:
            # The CLI's validator knows no meta-schema by URI: a "$schema" key fails the call.
            cli_schema = {k: v for k, v in schema.items() if k != "$schema"}
            cmd += ["--json-schema", json.dumps(cli_schema, separators=(",", ":"))]
        return cmd

    def run(self, *, model: str, system_prompt: str, input_text: str, schema: Optional[Mapping[str, Any]] = None) -> CliResponse:
        """
        Make one call.

        Args:
            model: Model id or alias.
            system_prompt: System prompt.
            input_text: The user message.
            schema: JSON schema for structured output, or None for plain text.

        Returns:
            The response; `output` is ``structured_output`` when a schema is given, else ``{}``.

        Raises:
            LLMQuotaExhausted: Usage or rate limit.
            LLMAuthError: Not logged in, login expired or subscription ended.
            LLMTimeout: No answer within `timeout_s`.
            LLMUnavailable: The working folder can't be created or the CLI can't be started.
            LLMError: Any other failure, including a missing or non-object structured output.
        """
        try:
            self.cwd.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise LLMUnavailable(f"can't create the claude working folder {self.cwd}: {exc}", code="cwd_unavailable") from exc
        cmd = self.command(model=model, system_prompt=system_prompt, schema=schema)
        started = time.monotonic()
        try:
            proc = self._run(cmd, input=input_text, capture_output=True, text=True, encoding="utf-8", cwd=self.cwd, env=self.env, timeout=self.timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            raise LLMTimeout(f"claude didn't answer within {self.timeout_s:.0f} s", code="timeout") from exc
        except FileNotFoundError as exc:
            raise LLMAuthError(f"claude CLI not found: {self.binary[0]} (install it, log in once, or set CLAUDE_CLI_BIN)", code="not_installed") from exc
        except OSError as exc:
            raise LLMUnavailable(f"can't start the claude CLI {self.binary[0]}: {exc}", code="start_failed") from exc
        duration_ms = int((time.monotonic() - started) * 1000)
        envelope = parse_envelope(proc.stdout or "")
        stderr = proc.stderr or ""
        failed = proc.returncode != 0 or envelope is None or envelope.get("is_error") is True or envelope.get("subtype", "success") != "success"
        if failed or envelope is None:
            self._raise(proc.returncode, envelope, stderr)
            raise AssertionError("unreachable")  # _raise always raises; this narrows the type
        usage = envelope.get("usage") or {}
        return CliResponse(
            output=self._output(envelope, schema),
            text=str(envelope.get("result") or ""),
            model=model,
            duration_ms=int(envelope.get("duration_ms") or duration_ms),
            cost_usd=envelope.get("total_cost_usd"),
            input_tokens=_tokens_in(usage),
            output_tokens=usage.get("output_tokens"),
            credential_expires_at=envelope.get("credential_expires_at"),
            envelope=envelope,
        )

    @staticmethod
    def _output(envelope: Mapping[str, Any], schema: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        if schema is None:
            return {}
        value = envelope.get("structured_output")
        if value is None and isinstance(envelope.get("result"), str):
            try:  # older CLIs only put the JSON into `result`
                value = json.loads(envelope["result"])
            except ValueError:
                value = None
        if not isinstance(value, dict):
            raise LLMError(f"no structured output object in the answer (got {type(value).__name__})", code="no_structured_output", envelope=envelope)
        return value

    @staticmethod
    def _raise(returncode: int, envelope: Optional[Dict[str, Any]], stderr: str) -> None:
        match = _STDERR_CODE.search(stderr)
        code = match.group(1) if match else (envelope or {}).get("subtype")
        detail = (envelope or {}).get("result") or stderr.strip() or f"exit {returncode}"
        _logger.warning(
            "claude failed (exit %s, code %s, api status %s): %s | envelope: %s", returncode, code, (envelope or {}).get("api_error_status"), stderr.strip()[:500], envelope
        )
        message = f"claude failed ({code or 'unknown'}): {str(detail)[:500]}"
        if is_quota_error(envelope, stderr):
            raise LLMQuotaExhausted(message, code=code, envelope=envelope)
        if is_auth_error(envelope, stderr):
            raise LLMAuthError(message, code=code, envelope=envelope)
        raise LLMError(message, code=code, envelope=envelope)


def _tokens_in(usage: Mapping[str, Any]) -> Optional[int]:
    parts = [usage.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
    numbers = [p for p in parts if isinstance(p, int)]
    return sum(numbers) if numbers else None
