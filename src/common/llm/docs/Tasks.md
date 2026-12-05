# Tasks

## Implementation Status

### ✅ COMPLETED FEATURES
- [x] `ClaudeCliRunner` (port of `_ideas`) with quota / auth / timeout errors
- [x] `ClaudeClient` with `CLAUDE_BACKEND` and API fallback
- [x] P05 Stage 3 and P20 Kestrel switched to `ClaudeClient`
- [x] `check_claude.py` for the Pi

### 🔄 IN PROGRESS
- [ ] Install + log in the CLI on the Pi as the scheduler's user; run `check_claude.py`

### 🚀 PLANNED ENHANCEMENTS
- [ ] Tighten `QUOTA_PATTERNS` / `AUTH_PATTERNS` from the first real error envelopes in the logs
- [ ] Record the backend per call in `k20_llm_runs` (today CLI calls show as $0 cost)

## Known Issues
- The usage-limit error text was never seen; detection relies on HTTP 429 and text patterns.
