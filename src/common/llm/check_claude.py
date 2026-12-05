"""
Check that Claude answers through the subscription CLI and/or the API fallback.

Usage (on the Pi, as the user the scheduler runs as):
    cd /opt/apps/e-trading && .venv/bin/python src/common/llm/check_claude.py
    .venv/bin/python src/common/llm/check_claude.py --backend api
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.llm.claude_cli_runner import LLMError, find_claude_binary
from src.common.llm.claude_client import BACKENDS, ClaudeClient
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def check(backend: str, model: str) -> bool:
    """
    Make one tiny structured call.

    Args:
        backend: ``cli``, ``api`` or ``auto``.
        model: Model id.

    Returns:
        True when Claude answered.
    """
    client = ClaudeClient(backend, cli_timeout_s=120)
    try:
        result = client.complete(model=model, system_prompt="Answer in one word.", user_prompt="Say OK.", schema=_SCHEMA, max_tokens=200)
    except LLMError as exc:
        _logger.error("%s: FAILED (%s: %s)", backend, type(exc).__name__, exc)
        return False
    _logger.info("%s: OK via %s, answer %s, tokens %d/%d", backend, result.backend, result.output, result.tokens_in, result.tokens_out)
    return True


def main() -> int:
    """CLI entry point; exit code 0 when every requested backend answered."""
    parser = argparse.ArgumentParser(description="Check the Claude CLI and API backends")
    parser.add_argument("--backend", choices=[*BACKENDS, "both"], default="both", help="both = cli and api separately (default)")
    parser.add_argument("--model", default="claude-haiku-4-5-20251001")
    args = parser.parse_args()
    _logger.info("claude binary: %s", find_claude_binary())
    backends = ["cli", "api"] if args.backend == "both" else [args.backend]
    results = [check(backend, args.model) for backend in backends]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
