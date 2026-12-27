"""Deterministic MCP server-name and Junie ``--allowed-tools`` flag helpers.

Measured on Junie CLI 26.12.2:
  * ``--allowed-tools=mcp_<server>_<tool1>,mcp_<server>_<tool2>`` restricts the
    model to ONLY those MCP tools and hides Junie's native file/shell tools.
  * Wildcards (``mcp_<server>_*``) do NOT work.
  * Empty ``--allowed-tools=`` hides all tools (both MCP and native).
  * Hyphenated server names (e.g. ``hermes-j-a1b2c3d4``) work as-is.
  * ``session/resume`` on a fresh process accepts a new loopback port/path/token
    when the same ``server_name`` and ``--allowed-tools`` are supplied.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SERVER_NAME_PREFIX = "hermes-j-"


def normalize_mcp_schema(node: Any) -> Any:
    """Normalize OpenAI/JSON-schema fragments into MCP-safe object schemas."""
    if isinstance(node, list):
        return [normalize_mcp_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, list):
            non_null = [t for t in v if t != "null"]
            out[k] = non_null[0] if len(non_null) == 1 else (v[0] if v else "string")
        else:
            out[k] = normalize_mcp_schema(v)
    return out


def mcp_tools(tools: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Convert OpenAI ``tools`` declarations into sorted MCP tool specs."""
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in tools or []:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function") if entry.get("type") == "function" else entry
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name or name in seen:
            continue
        if not _SAFE_TOKEN_RE.match(name):
            continue
        seen.add(name)
        raw_schema = fn.get("parameters") if "parameters" in fn else fn.get("inputSchema")
        schema = normalize_mcp_schema(raw_schema) if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        specs.append({
            "name": name,
            "description": str(fn.get("description") or ""),
            "inputSchema": schema,
        })
    specs.sort(key=lambda item: item["name"])
    return specs


def tools_fingerprint(specs: Sequence[dict[str, Any]]) -> str:
    """Canonical order-independent JSON fingerprint of MCP tool specs."""
    ordered = sorted(specs, key=lambda item: str(item.get("name") or ""))
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def tools_digest(specs: Sequence[dict[str, Any]]) -> str:
    """SHA-256 hex digest of the canonical MCP tool list."""
    return hashlib.sha256(tools_fingerprint(specs).encode("utf-8")).hexdigest()


def server_name_for_tools(specs: Sequence[dict[str, Any]]) -> str:
    """Deterministic per-tool-set MCP server name.

    Security note: the server name is only a tool-namespace label for Junie's
    ``--allowed-tools`` flag. Actual access control is enforced by each
    ``ParkedMcpServer`` instance's ephemeral loopback port, random URL path,
    constant-time Bearer token check, and Origin/Host validation.
    """
    return SERVER_NAME_PREFIX + tools_digest(specs)[:8]


def allowed_tool_names(server_name: str, specs: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """Exact Junie ``--allowed-tools`` entries for ``server_name`` + ``specs``."""
    if not _SAFE_TOKEN_RE.match(server_name):
        raise ValueError(f"unsafe MCP server name: {server_name!r}")
    out: list[str] = []
    for spec in specs:
        name = str(spec.get("name") or "").strip()
        if not name or not _SAFE_TOKEN_RE.match(name):
            raise ValueError(f"unsafe MCP tool name: {name!r}")
        out.append(f"mcp_{server_name}_{name}")
    return tuple(out)


def allowed_tools_arg(server_name: str, specs: Sequence[dict[str, Any]]) -> str:
    """CLI flag ``--allowed-tools=...`` (empty value hides native and MCP tools)."""
    entries = allowed_tool_names(server_name, specs)
    return "--allowed-tools=" + ",".join(entries)


def with_allowed_tools_args(
    base_args: Sequence[str],
    server_name: str,
    specs: Sequence[dict[str, Any]],
) -> list[str]:
    """Return ``base_args`` with any prior ``--allowed-tools`` stripped and ours appended."""
    cleaned: list[str] = []
    skip_next = False
    for arg in base_args:
        if skip_next:
            skip_next = False
            continue
        if arg == "--allowed-tools":
            skip_next = True
            continue
        if arg.startswith("--allowed-tools="):
            continue
        cleaned.append(arg)
    if "--skip-update-check" not in cleaned:
        cleaned.append("--skip-update-check")
    cleaned.append(allowed_tools_arg(server_name, specs))
    return cleaned
