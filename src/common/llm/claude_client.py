"""
Claude client: the subscription CLI (``claude -p``) first, the Anthropic API as the fallback.

The backend is chosen with ``CLAUDE_BACKEND``:
- ``auto`` (default): CLI; when it fails, the same request goes to the API (if ``ANTHROPIC_API_KEY`` is set).
- ``cli``: CLI only.
- ``api``: API only (the old behaviour).

After a usage-limit, login, "not installed" or "can't start" failure the CLI is skipped for `CLI_COOLDOWN_S` in this process, so
a batch of calls doesn't wait on a CLI that will fail again.
"""

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.llm.claude_cli_runner import ClaudeCliRunner, LLMAuthError, LLMError, LLMQuotaExhausted, LLMUnavailable
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

BACKEND_ENV = "CLAUDE_BACKEND"
BACKENDS = ("auto", "cli", "api")
CLI_COOLDOWN_S = 3600.0
_TOOL_NAME = "submit_result"

_cli_lock = threading.Lock()
_cli_blocked_until = 0.0
_cli_block_reason = ""


@dataclass(frozen=True)
class ClaudeResult:
    """
    One answer.

    Attributes:
        output: The structured object when a schema was given, else ``{}``.
        text: The plain-text answer (empty for API structured calls).
        model: Model requested.
        backend: ``cli`` (subscription, no API charge) or ``api`` (billed to the API key).
        tokens_in: Input tokens (0 when unknown).
        tokens_out: Output tokens (0 when unknown).
        notional_cost_usd: What the CLI says the call would have cost on the API (None for API calls).
    """

    output: Dict[str, Any]
    text: str
    model: str
    backend: str
    tokens_in: int
    tokens_out: int
    notional_cost_usd: Optional[float] = None


def _cli_blocked() -> Optional[str]:
    with _cli_lock:
        if time.monotonic() < _cli_blocked_until:
            return _cli_block_reason
        return None


def _block_cli(reason: str, seconds: float = CLI_COOLDOWN_S) -> None:
    global _cli_blocked_until, _cli_block_reason
    with _cli_lock:
        _cli_blocked_until = time.monotonic() + seconds
        _cli_block_reason = reason


def reset_cli_block() -> None:
    """Forget an earlier CLI failure (for tests and manual retries)."""
    _block_cli("", 0.0)


def _default_api_key() -> str:
    from src.config.provider_config import get_api_key

    return get_api_key("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY", "")


class ClaudeClient:
    """
    Make Claude calls through the subscription CLI with the API as fallback.

    Args:
        backend: ``auto``, ``cli`` or ``api`` (default: ``CLAUDE_BACKEND`` or ``auto``).
        cli_runner: The CLI backend (default: a `ClaudeCliRunner` with `cli_timeout_s`).
        cli_timeout_s: Per-call CLI timeout when `cli_runner` is not given.
        api_key: Anthropic API key (default: provider config / environment); empty disables the API fallback.
        api_client_factory: Builds the Anthropic client from the key (tests pass a fake).
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        *,
        cli_runner: Optional[ClaudeCliRunner] = None,
        cli_timeout_s: float = 300.0,
        api_key: Optional[str] = None,
        api_client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        chosen = (backend or os.environ.get(BACKEND_ENV) or "auto").strip().lower()
        if chosen not in BACKENDS:
            raise ValueError(f"{BACKEND_ENV} must be one of {BACKENDS}, got {chosen!r}")
        self.backend = chosen
        self._cli = cli_runner
        self._cli_timeout_s = cli_timeout_s
        self._api_key = api_key
        self._api_client_factory = api_client_factory
        self._api_client: Any = None

    @property
    def api_key(self) -> str:
        """The API key used for the fallback (resolved on first use)."""
        if self._api_key is None:
            self._api_key = _default_api_key()
        return self._api_key

    def complete(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema: Optional[Mapping[str, Any]] = None,
        max_tokens: int = 4096,
    ) -> ClaudeResult:
        """
        Make one call.

        Args:
            model: Model id (e.g. ``claude-sonnet-4-6``); the CLI accepts the same ids.
            system_prompt: System prompt.
            user_prompt: User message.
            schema: JSON schema (an object schema) for structured output, or None for plain text.
            max_tokens: Output cap for the API (the CLI has no such option).

        Returns:
            The answer and which backend produced it.

        Raises:
            LLMError: Every allowed backend failed (the last error is raised).
        """
        errors: List[LLMError] = []
        if self.backend in ("auto", "cli"):
            blocked = _cli_blocked()
            if blocked and self.backend == "auto" and self.api_key:
                _logger.info("Claude CLI skipped (%s); using the API", blocked)
            else:
                try:
                    return self._complete_cli(model, system_prompt, user_prompt, schema)
                except LLMError as exc:
                    errors.append(exc)
                    if isinstance(exc, (LLMQuotaExhausted, LLMAuthError, LLMUnavailable)):
                        _block_cli(f"{type(exc).__name__}: {exc}")
                    if self.backend == "cli":
                        raise
                    if not self.api_key:
                        _logger.error("Claude CLI failed and no ANTHROPIC_API_KEY is set for the fallback: %s", exc)
                        raise
                    _logger.warning("Claude CLI failed (%s: %s); falling back to the API", type(exc).__name__, exc)
        try:
            return self._complete_api(model, system_prompt, user_prompt, schema, max_tokens)
        except LLMError as exc:
            if errors:
                _logger.error("Claude API fallback failed too: %s", exc)
            raise

    def _complete_cli(self, model: str, system_prompt: str, user_prompt: str, schema: Optional[Mapping[str, Any]]) -> ClaudeResult:
        if self._cli is None:
            self._cli = ClaudeCliRunner(timeout_s=self._cli_timeout_s)
        response = self._cli.run(model=model, system_prompt=system_prompt, input_text=user_prompt, schema=schema)
        _logger.info(
            "Claude CLI %s answered in %.1f s (tokens in %s, out %s, API-equivalent $%s)",
            model,
            response.duration_ms / 1000,
            response.input_tokens,
            response.output_tokens,
            response.cost_usd,
        )
        return ClaudeResult(
            output=response.output,
            text=response.text,
            model=model,
            backend="cli",
            tokens_in=response.input_tokens or 0,
            tokens_out=response.output_tokens or 0,
            notional_cost_usd=response.cost_usd,
        )

    def _client(self) -> Any:
        if self._api_client is None:
            if not self.api_key:
                raise LLMError("ANTHROPIC_API_KEY is not set", code="no_api_key")
            if self._api_client_factory is not None:
                self._api_client = self._api_client_factory(self.api_key)
            else:
                import anthropic

                self._api_client = anthropic.Anthropic(api_key=self.api_key)
        return self._api_client

    def _complete_api(
        self, model: str, system_prompt: str, user_prompt: str, schema: Optional[Mapping[str, Any]], max_tokens: int
    ) -> ClaudeResult:
        import anthropic

        kwargs: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if schema is not None:
            input_schema = {k: v for k, v in schema.items() if k != "$schema"}
            kwargs["tools"] = [{"name": _TOOL_NAME, "description": "Submit the result.", "input_schema": input_schema}]
            kwargs["tool_choice"] = {"type": "tool", "name": _TOOL_NAME}
        try:
            response = self._client().messages.create(**kwargs)
        except anthropic.APIError as exc:
            raise LLMError(f"Anthropic API error: {exc}", code="api_error") from exc

        tokens_in = int(getattr(response.usage, "input_tokens", 0) or 0)
        tokens_out = int(getattr(response.usage, "output_tokens", 0) or 0)
        stop_reason = getattr(response, "stop_reason", None)
        _logger.info("Claude API %s answered (tokens in %d, out %d, stop %s)", model, tokens_in, tokens_out, stop_reason)
        if stop_reason == "max_tokens":
            raise LLMError(f"Claude response truncated at max_tokens ({max_tokens}); increase max_tokens", code="max_tokens")

        output: Dict[str, Any] = {}
        texts: List[str] = []
        for block in response.content or []:
            block_type = getattr(block, "type", None)
            if block_type == "tool_use":
                value = getattr(block, "input", None)
                output = value if isinstance(value, dict) else {}
            elif block_type == "text":
                texts.append(str(getattr(block, "text", "")))
        if schema is not None and not output:
            raise LLMError(f"no tool_use block in the API answer (stop_reason={stop_reason})", code="no_structured_output")
        return ClaudeResult(output=output, text="".join(texts), model=model, backend="api", tokens_in=tokens_in, tokens_out=tokens_out)
