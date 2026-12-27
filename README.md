# hermes-junie-acp

Run **JetBrains Junie CLI** as a [Hermes Agent](https://github.com/NousResearch/hermes-agent) model provider over the Agent Client Protocol (ACP) using the **Parked-MCP** engine: Hermes retains tool execution ownership through a per-session loopback HTTP MCP endpoint while keeping Junie's native session alive.

No Hermes Core patch is required. The provider ID is `junie-acp-parked` (aliases: `junie-parked`, `junie-mcp`), so it can coexist alongside JetBrains' built-in `junie-acp` plugin.

## Key Features

- **Hermes-owned tool execution (Parked-MCP)**: Junie's native file/shell tools are hidden via `--allowed-tools=mcp_<server>_<tool>,...` (plus empty `--allowed-tools=` when no tools are provided) and defense-in-depth `brave_mode: off` with a fail-closed permission gate (`allow_once` only for our session's MCP server + declared tool).
- **Session continuity & prompt cache**: Reuses the live ACP session across turns (`continue` and mid-turn `resume_held`) instead of re-sending the entire transcript on every turn.
- **Disk-backed session resume**: Persists `0600` atomic checkpoints (hashed keys, fingerprints, tool digest, `model`, `effort`, and opaque `sessionId` — zero prompt/reply text) under `<hermes_home>/cache/junie-acp-parked-sessions.json` and resumes via `session/resume` with a fresh loopback MCP port/path/token.
- **Tool-set change safety**: Because `--allowed-tools` is a process-level flag without wildcard support, changing the declared tool set recycles the Junie child process with the updated allowlist.
- **Grouped model discovery & effort clamping**: Reads Junie's nested `configOptions` model groups and clamps requested `effort` (`none`–`max`) to the active model's advertised options.
- **Real context occupancy & cost observability**: Uses validated `usage_update.used` as `prompt_tokens` and `result.usage.outputTokens` as `completion_tokens` (falling back to a CJK-aware estimate when absent), attaching raw readings on `completion.junie_usage` (`is_billing_usage: false`).
- **Hang recovery & process-tree teardown**: Activity-resetting `step_deadline_seconds` recycles silent/hung children; teardown uses bounded process-group / tree reaping.

## Requirements

- Hermes Agent `>=0.21.6`
- JetBrains Junie CLI installed and authenticated (`junie --version`)

## Install

Copy or symlink `hermes-plugin/junie-acp-parked` into `<hermes_home>/plugins/junie-acp-parked`, then reload Hermes and choose `junie-acp-parked` in `/model` or `--provider junie-acp-parked`.

## Configuration

Settings live under `plugins.entries.junie-acp-parked.settings` in `<hermes_home>/config.yaml` (or `Settings > Plugins`). Non-empty `HERMES_JUNIE_ACP_PARKED_*` environment variables take precedence:

| Setting | Default | Environment Override |
|---|---|---|
| `command` | `"junie"` | `HERMES_JUNIE_ACP_PARKED_COMMAND` / `JUNIE_CLI_PATH` |
| `thinking_level` | `"auto"` | `HERMES_JUNIE_ACP_PARKED_EFFORT` |
| `brave_mode` | `"off"` | `HERMES_JUNIE_ACP_PARKED_BRAVE_MODE` |
| `max_idle_warm` | `4` | `HERMES_JUNIE_ACP_PARKED_MAX_IDLE_WARM` |
| `idle_ttl_seconds` | `1800.0` | `HERMES_JUNIE_ACP_PARKED_IDLE_TTL_SECONDS` |
| `disk_resume` | `true` | `HERMES_JUNIE_ACP_PARKED_DISK_RESUME` |
| `resume_ttl_seconds` | `604800.0` | `HERMES_JUNIE_ACP_PARKED_RESUME_TTL_SECONDS` |
| `step_deadline_seconds` | `300.0` | `HERMES_JUNIE_ACP_PARKED_STEP_DEADLINE_SECONDS` |
| `call_deadline_seconds` | `300.0` | `HERMES_JUNIE_ACP_PARKED_CALL_DEADLINE_SECONDS` |
| `collect_window_seconds` | `0.05` | `HERMES_JUNIE_ACP_PARKED_COLLECT_WINDOW_SECONDS` |
| `initialize_timeout_seconds` | `90.0` | `HERMES_JUNIE_ACP_PARKED_INITIALIZE_TIMEOUT_SECONDS` |
| `discovery_ttl_seconds` | `600.0` | `HERMES_JUNIE_ACP_PARKED_DISCOVERY_TTL_SECONDS` |

## Measured Behavior (Junie CLI 26.12.2)

- **Parked MCP wait window**: Measured live against `gpt-6-luna` (`brave_mode: off`, `effort: low`, no `timeout` field on `mcpServers`): both **55.0s** and **310.0s** parked `tools/call` waits returned cleanly (`end_turn`, exact answer, zero disconnects or retries). Accordingly, `call_deadline_seconds` defaults to `300.0`.
- **Clean model IDs**: Junie's ACP `configOptions` values carry verbose prefixes (`v1:12:jetbrains-ai:gpt-6-luna`). Exposed picker IDs are normalized to their trailing slug (`gpt-6-luna`, `claude-haiku-5-5`, `gemini-helium`, `mix.normal`, etc.; colliding slugs disambiguate to `<vendor>-<slug>`). Both clean and full wire IDs are accepted on requests and mapped back to Junie's wire ID.
- **Synchronous teardown**: `Conversation.close()` closes the ACP child connection synchronously outside the conversation lock (and joins any prior async teardown threads) before removing temporary `cwd`, ensuring the subprocess is reaped before `close()` returns.
- **Context occupancy & cost**: Verified live that `usage_update.used` tracks request context occupancy (e.g. `8287 → 8523` after a tool result), while `usage_update.cost` accumulates across internal LLM hops.

## Development

```bash
pytest tests -v
ruff check hermes-plugin tests
```

## Attribution & License

MIT License. The vendored `_hermes_seam.py`, `process_teardown.py`, `parked_mcp.py`, and `matcher.py` modules originate from the MIT-licensed [`hermes-antigravity-acp`](https://github.com/rhgo1749/hermes-antigravity-acp) project.
