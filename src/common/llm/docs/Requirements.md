# Requirements

## Python Dependencies
- `anthropic` >= 0.25.0 (API fallback only; already in `requirements.txt`)

## External Dependencies
- `src.config.provider_config` - `ANTHROPIC_API_KEY` lookup
- `src.notification.logger` - logging

## External Services
- Claude Code CLI (`claude`), installed and logged in with the owner's Claude subscription on the machine that runs
  the pipelines (the Pi). Subscription use is personal: only for the owner's own pipelines, never for a service
  other people use.
- Anthropic API (fallback), billed per token to the Console account behind `ANTHROPIC_API_KEY`.

## System Requirements
- A writable `~/.cache/e-trading/claude-cli` (empty working directory for the CLI, so no `CLAUDE.md` is picked up).
- Under systemd the service must see the home folder: `ProtectHome=read-only` plus `ReadWritePaths` for `~/.claude`,
  `~/.claude.json` and `~/.cache/e-trading` (see `bin/scheduler/scheduler.service`). With `ProtectHome=true` the CLI
  can't start and every call goes to the API.

## Security Requirements
- The CLI runs with `--tools ""`, `--restricted` and `--strict-mcp-config`: it can't run commands, read files or
  fetch URLs.
- `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` are removed from the CLI's environment.

## Performance Requirements
- CLI calls take a few seconds more than API calls (process start). Default timeout 300 s, P05 900 s.
- Subscription usage limits are shared with the owner's interactive Claude use and with `_ideas` (nightly
  01:00–05:30 UTC). After a usage-limit error the client uses the API for an hour.
