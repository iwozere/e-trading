# Design

## Purpose
Move the e-trading Claude calls from pay-per-token API billing to the Claude subscription, keeping the API as a
fallback for when the subscription limit is reached or the subscription ends.

## Architecture
```
pipeline ──> ClaudeClient.complete(model, system, user, schema?)
                 │ backend auto|cli
                 ├──> ClaudeCliRunner ──> claude -p --output-format json [--json-schema]
                 │        └─ error ──> (quota/auth/not installed/can't start: skip CLI for 1 h)
                 │ backend auto (fallback) | api
                 └──> anthropic.Anthropic().messages.create (forced tool use when schema)
```

### Components
- `claude_cli_runner.py`: one CLI call; parses the JSON envelope; maps failures to `LLMQuotaExhausted`,
  `LLMAuthError` (not logged in, expired, subscription ended, binary missing), `LLMTimeout`, `LLMUnavailable` (the OS
  refused: working folder or binary not accessible) or `LLMError`.
- `claude_client.py`: backend choice and fallback; returns `ClaudeResult` with `backend` so callers can account
  for cost (CLI calls cost nothing extra).
- `check_claude.py`: manual check of both backends on the Pi.

## Data Flow
- Input: model id, system prompt, user prompt, optional JSON object schema, API `max_tokens`.
- Output: `ClaudeResult(output, text, model, backend, tokens_in, tokens_out, notional_cost_usd)`.

## Design Decisions
- **Fallback on every CLI failure**, not only on limits: the jobs are scheduled and unattended, so getting an answer
  matters more than the cost of an occasional API call.
- **Process-wide CLI cooldown** after quota/auth failures, so a Kestrel batch of many calls doesn't start a CLI that
  will fail for each of them.
- **API key stripped from the CLI environment**: with `ANTHROPIC_API_KEY` set, the CLI would bill the API instead of
  the subscription.
- **Full model ids** are passed to the CLI too (it accepts them), so both backends use the same model.
- Ported from `_ideas` instead of shared as a package: the two projects deploy separately.
