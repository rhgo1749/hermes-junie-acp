"""Fail-closed permission gate and foreign-tool tripwire for Junie ACP.

Measured on Junie CLI 26.12.2:
  * A permission request for our loopback HTTP MCP server arrives with:
      ``toolCall._meta = {"is_mcp_tool_call": true}``
      ``toolCall.title = "<server_name>/<tool_name>"``
      ``options = [{"optionId": "Yes", "kind": "allow_once"},
                   {"optionId": "No", "kind": "reject_once"},
                   {"optionId": "Always allow (...)", "kind": "allow_always"}, ...]``
  * We ALSO accept structured ``_meta.mcp = {"server": ..., "tool": ...}`` if a
    future Junie release adds it.

Rules:
  * Allow ONLY our session's MCP server + a declared tool name, using ONLY
    ``kind == "allow_once"`` (never ``allow_always``).
  * Deny everything else with ``reject_once`` (so Junie receives an explicit
    refusal instead of tearing down the whole prompt), falling back to
    ``CANCELLED_OUTCOME`` only if no reject option exists.
  * Track non-MCP / foreign tool executions observed in ``session/update`` so
    the conversation layer can suppress unsafe replays.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Collection
from typing import Any

from .acp_connection import CANCELLED_OUTCOME

log = logging.getLogger(__name__)


class PermissionGate:
    def __init__(
        self,
        server_name: str,
        tool_names: Collection[str],
        *,
        on_tool_completed: Callable[[str], None] | None = None,
    ) -> None:
        self.server_name = str(server_name)
        self.tool_names = frozenset(str(t) for t in tool_names)
        self._on_tool_completed = on_tool_completed
        self._lock = threading.Lock()
        self._our_call_ids: dict[str, str] = {}
        self._completed_call_ids: set[str] = set()
        self.saw_foreign_tool = False
        self.foreign_titles: list[str] = []

    def _match_our_tool(self, obj: dict[str, Any]) -> str | None:
        """Return our declared tool name if ``obj`` is strictly ours, else None."""
        meta = obj.get("_meta")
        if not isinstance(meta, dict) or meta.get("is_mcp_tool_call") is not True:
            return None
        mcp = meta.get("mcp")
        if isinstance(mcp, dict):
            server = mcp.get("server")
            tool = mcp.get("tool")
            if server == self.server_name and isinstance(tool, str) and tool in self.tool_names:
                return tool
            return None
        # Junie 26.12.2 shape: title == "<server_name>/<tool_name>"
        title = obj.get("title")
        if not isinstance(title, str) or "/" not in title:
            return None
        server, tool = title.split("/", 1)
        if server == self.server_name and tool in self.tool_names:
            return tool
        return None

    @staticmethod
    def _pick_option(options: Any, *, allow: bool) -> str | None:
        if not isinstance(options, list):
            return None
        want = ("allow_once",) if allow else ("reject_once", "deny_once", "deny")
        for kind in want:
            for opt in options:
                if isinstance(opt, dict) and str(opt.get("kind") or "") == kind:
                    oid = opt.get("optionId")
                    if isinstance(oid, str) and oid:
                        return oid
        return None

    def decide(self, params: dict[str, Any]) -> dict[str, Any]:
        tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
        options = params.get("options")
        tool_name = self._match_our_tool(tool_call)
        call_id = str(tool_call.get("toolCallId") or "")
        if tool_name is not None:
            oid = self._pick_option(options, allow=True)
            if oid is not None:
                if call_id:
                    with self._lock:
                        self._our_call_ids[call_id] = tool_name
                return {"outcome": {"outcome": "selected", "optionId": oid}}
            log.warning("junie-acp-parked: no allow_once option for declared MCP tool %s", tool_name)
            return CANCELLED_OUTCOME

        # Deny everything that is not our declared MCP server + tool.
        title = str(tool_call.get("title") or "unknown")[:80]
        log.warning("junie-acp-parked: denied non-bridge permission request: %s", title)
        reject_id = self._pick_option(options, allow=False)
        if reject_id is not None:
            return {"outcome": {"outcome": "selected", "optionId": reject_id}}
        return CANCELLED_OUTCOME

    def observe_update(self, update: dict[str, Any]) -> None:
        kind = update.get("sessionUpdate")
        if kind not in ("tool_call", "tool_call_update"):
            return
        call_id = str(update.get("toolCallId") or "")
        status = str(update.get("status") or "")
        matched = self._match_our_tool(update)
        completed_tool: str | None = None
        with self._lock:
            if matched is not None:
                if call_id:
                    self._our_call_ids[call_id] = matched
                    if status == "completed" and call_id not in self._completed_call_ids:
                        self._completed_call_ids.add(call_id)
                        completed_tool = matched
            elif call_id and call_id in self._our_call_ids:
                if status == "completed" and call_id not in self._completed_call_ids:
                    self._completed_call_ids.add(call_id)
                    completed_tool = self._our_call_ids[call_id]
            elif status in ("in_progress", "completed"):
                title = str(update.get("title") or update.get("kind") or "foreign")[:80]
                self.saw_foreign_tool = True
                if len(self.foreign_titles) < 16 and title not in self.foreign_titles:
                    self.foreign_titles.append(title)
                log.warning("junie-acp-parked: foreign/native tool activity observed: %s (%s)", title, status)
        if completed_tool is not None and self._on_tool_completed is not None:
            try:
                self._on_tool_completed(completed_tool)
            except Exception:
                log.exception("junie-acp-parked: on_tool_completed callback failed")
