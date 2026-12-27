# hermes-junie-acp

Standalone Hermes Agent model-provider plugin (`junie-acp-parked`) for JetBrains Junie CLI over ACP using the Parked-MCP engine. Keep authentication inside the official Junie CLI; do not extract or reimplement tokens. No Hermes Core patch is required. Tests must run without live credentials using `tests/fake_junie_acp_agent.py`.

## Engineering principles

- Prefer the smallest correct change. Do not add abstractions, settings, or fallbacks for hypothetical requirements.
- Keep one authoritative implementation per responsibility and remove superseded code, tests, and docs when replacing behavior.
- Test observable behavior and real failure boundaries rather than implementation details.
- Keep docs focused on current contracts, configuration, and reproducible evidence. Keep development history in git commits and GitHub issues/PRs.
- Keep personal or host-specific operational details out of the public repository.
- Add retries, fallbacks, or error handling only for identified failure modes; never mask the underlying error or weaken permission, credential, or process-ownership boundaries.

## Core invariants

| Invariant | Owner / verification |
|---|---|
| Process-level tool isolation: pass `--allowed-tools=mcp_<server>_<tool>,...` (and empty `--allowed-tools=` when no tools are declared), keep `brave_mode` defaulted to `"off"`, and recycle the child when the declared tool set changes. | `allowed_tools.py`, `conversation.py`, `tests/test_unit.py`, `tests/test_end_to_end.py` |
| Fail-closed permission gate: grant `allow_once` only for this session's MCP server and declared tools; deny native, foreign-server, and untagged calls. | `permission.py`, `tests/test_unit.py`, `tests/test_end_to_end.py` |
| Filtered subprocess env: never pass ambient host env blindly; preserve/derive `JUNIE_DATA` when Hermes isolates profile `HOME`. | `acp_connection.py`, `tests/test_unit.py` |
| Zero prompt/reply text persisted or logged: disk-resume checkpoints (`0600` atomic JSON) store only hashes, fingerprints, tool digest, `model`, `effort`, and opaque `sessionId`; replay diagnostic logs emit metadata only. | `resume_store.py`, `conversation.py`, `tests/test_unit.py` |
| UTF-8 byte-accurate, message-aware replay compaction: stay `<= _MAX_REPLAY_BYTES` in UTF-8 bytes; shrink older `[TOOL RESULT]` bodies first, then omit older non-protected messages on message boundaries with an explicit `[CONTEXT OMITTED: ...]` marker, and in Stage 3 trim other protected entries (e.g. `[SYSTEM]`) before the latest `[USER]` turn whenever they can absorb the overage. | `conversation.py`, `tests/test_unit.py`, `tests/test_end_to_end.py` |
| Clean model IDs: strip verbose `v1:12:<vendor>:` prefixes for picker display, disambiguate colliding slugs as `<vendor>-<slug>`, and map both clean and full wire IDs back on requests. | `session.py`, `tests/test_unit.py`, `tests/test_end_to_end.py` |
| Synchronous teardown: close the ACP child outside the conversation lock and reap the subprocess tree before removing temporary `cwd`. | `conversation.py`, `process_teardown.py`, `tests/test_end_to_end.py` |

## Testing and CI contracts

- **Wire-first for new ACP behavior:** before updating `tests/fake_junie_acp_agent.py` for new Junie CLI behavior or defaults, verify the real CLI frames over `junie --acp=true`.
- **Auto-discovery in CI:** keep `tests/` discovered automatically by `pytest tests -v` in `.github/workflows/ci.yml`; do not maintain a hardcoded test file list.
- **No live credentials in tests:** standard unit and fake-ACP end-to-end tests must run cleanly offline.
- **Local validation commands:**

```bash
pytest tests -v
ruff check hermes-plugin tests
hermes plugins validate hermes-plugin/junie-acp-parked
```

If `pytest` is unavailable in the active Python environment, `python3 -m unittest discover -s tests -q` exercises the same `unittest` suites.
