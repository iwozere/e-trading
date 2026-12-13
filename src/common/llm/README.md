# Claude LLM client (`src.common.llm`)

## Overview
One way for pipelines to call Claude: through the **Claude subscription** (the `claude -p` CLI the Pi is logged in
with) first, and through the **Anthropic API** (`ANTHROPIC_API_KEY`, billed per token) when the CLI can't answer.
Same approach as `_ideas` (`nightly_core/llm/cli_runner.py`).

## Features
- `ClaudeCliRunner`: runs `claude -p --output-format json` with tools, MCP, settings and session storage off;
  structured output via `--json-schema`; strips `ANTHROPIC_API_KEY` so the CLI never bills the API.
- `ClaudeClient`: picks the backend, falls back to the API on any CLI failure, and skips the CLI for an hour
  after a usage-limit, login or "not installed" failure.
- Structured output on both backends (CLI `--json-schema`, API forced tool use).

## Quick Start
```python
from src.common.llm.claude_client import ClaudeClient

result = ClaudeClient().complete(
    model="claude-sonnet-4-6",
    system_prompt="You are ...",
    user_prompt="...",
    schema={"type": "object", "properties": {"verdict": {"type": "string"}}, "required": ["verdict"]},
)
print(result.backend, result.output)   # "cli" or "api"
```

## Integration
Used by:
- `src.ml.pipeline.p05_ai_selector.stages.stage3_llm_synthesizer` (one Sonnet call per run)
- `src.ml.pipeline.p20_kestrel.llm.client` (8-K classification, dossiers, risk-factor diffs)

## Configuration
| Variable | Default | Meaning |
| --- | --- | --- |
| `CLAUDE_BACKEND` | `auto` | `auto` = CLI then API; `cli` = CLI only; `api` = API only (old behaviour) |
| `CLAUDE_CLI_BIN` | PATH, then `~/.local/bin/claude` | Path to the `claude` command |
| `ANTHROPIC_API_KEY` | provider config / env | Needed only for the API fallback |

The CLI must be installed and logged in (`claude` → `/login`) **as the user the scheduler runs as**. Check with:
```bash
cd /opt/apps/e-trading && .venv/bin/python src/common/llm/check_claude.py
```
A check from a login shell doesn't prove the scheduler can use the CLI: its systemd sandbox must allow it too (see
[Requirements](docs/Requirements.md)).

## Related Documentation
- [Requirements](docs/Requirements.md)
- [Design](docs/Design.md)
- [Tasks](docs/Tasks.md)
