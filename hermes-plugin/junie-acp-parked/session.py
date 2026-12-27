"""Junie ACP session layer: grouped model discovery, effort clamping, brave_mode, resume."""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .acp_connection import AcpConnection, AcpError, AcpRpcError
from .permission import PermissionGate
from .usage import parse_usage_update

logger = logging.getLogger(__name__)

EFFORT_LEVELS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
MODEL_PASSTHROUGH_SENTINELS = frozenset({
    "", "junie-acp-parked", "junie-parked", "junie-mcp", "junie", "junie-acp",
})

STOP_REASON_FINISH: dict[str, str] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "refusal": "content_filter",
    "cancelled": "cancelled",
}


@dataclass(frozen=True)
class PromptResult:
    stop_reason: str
    finish_reason: str
    result: dict[str, Any]


def _flatten_model_entries(config_options: Any) -> list[dict[str, Any]]:
    """Flatten Junie's grouped ``model`` configOption entries preserving metadata."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for opt in config_options or []:
        if not isinstance(opt, dict):
            continue
        if opt.get("id") != "model" and opt.get("category") != "model":
            continue

        def _walk(entries: Any) -> None:
            for item in entries or []:
                if not isinstance(item, dict):
                    continue
                nested = item.get("options")
                if isinstance(nested, list):
                    _walk(nested)
                    continue
                raw_id = item.get("value") or item.get("valueId") or item.get("optionId")
                model_id = str(raw_id).strip() if raw_id else ""
                if not model_id or model_id in seen:
                    continue
                seen.add(model_id)
                out.append(item)

        _walk(opt.get("options"))
        break
    return out


def _normalize_model_entries(config_options: Any) -> list[tuple[str, str, dict[str, Any]]]:
    """Return ``[(clean_id, wire_id, entry), ...]`` stripping Junie's ``vN:M:vendor:`` prefix."""
    raw_items: list[tuple[str, dict[str, Any]]] = []
    for entry in _flatten_model_entries(config_options):
        raw_id = entry.get("value") or entry.get("valueId") or entry.get("optionId")
        wire_id = str(raw_id).strip()
        if wire_id:
            raw_items.append((wire_id, entry))

    def _short_slug(wire_id: str) -> str:
        return wire_id.rsplit(":", 1)[-1].strip() if ":" in wire_id else wire_id

    def _vendor_slug(wire_id: str) -> str:
        parts = [p.strip() for p in wire_id.split(":") if p.strip()]
        if len(parts) >= 2:
            return f"{parts[-2]}-{parts[-1]}"
        return wire_id.replace(":", "-")

    slug_counts: dict[str, int] = {}
    for wire_id, _ in raw_items:
        slug = _short_slug(wire_id)
        slug_counts[slug] = slug_counts.get(slug, 0) + 1

    prelim = [
        (_vendor_slug(wire_id) if slug_counts[_short_slug(wire_id)] > 1 else _short_slug(wire_id), wire_id, entry)
        for wire_id, entry in raw_items
    ]
    clean_counts: dict[str, int] = {}
    for clean_id, _, _ in prelim:
        clean_counts[clean_id] = clean_counts.get(clean_id, 0) + 1

    return [
        (wire_id.replace(":", "-") if clean_counts[clean_id] > 1 else clean_id, wire_id, entry)
        for clean_id, wire_id, entry in prelim
    ]


def resolve_wire_model_id(config_options: Any, requested: str) -> str | None:
    """Resolve a clean display ID (e.g. ``gpt-6-luna``) or full wire ID to Junie's wire ID."""
    req = str(requested or "").strip()
    if not req:
        return None
    norm = _normalize_model_entries(config_options)
    for clean_id, wire_id, _ in norm:
        if req in (wire_id, clean_id):
            return wire_id
    req_low = req.lower()
    for clean_id, wire_id, _ in norm:
        if req_low in (wire_id.lower(), clean_id.lower()):
            return wire_id
    return None


def extract_model_rows(config_options: Any) -> list[dict[str, Any]]:
    """Return Hermes picker rows ``[{"id": ..., "label": ...}]`` from ``configOptions``."""
    rows: list[dict[str, Any]] = []
    for clean_id, _wire_id, entry in _normalize_model_entries(config_options):
        raw_name = str(entry.get("name") or "").strip()
        meta_air = (
            ((entry.get("_meta") or {}).get("jetbrains") or {}).get("air")
            if isinstance(entry.get("_meta"), dict)
            else None
        )
        display = ""
        if isinstance(meta_air, dict):
            display = str(meta_air.get("modelDisplayName") or "").strip()
        label = raw_name
        if display and raw_name and display not in raw_name:
            label = f"{raw_name} ({display})"
        row: dict[str, Any] = {"id": clean_id}
        if label and label != clean_id:
            row["label"] = label
        rows.append(row)
    return rows


def extract_model_efforts(config_options: Any, model_id: str) -> tuple[str, ...]:
    """Return allowed effort values advertised for ``model_id`` if present."""
    target = resolve_wire_model_id(config_options, model_id) or str(model_id or "").strip()
    for entry in _flatten_model_entries(config_options):
        raw_id = str(entry.get("value") or entry.get("valueId") or entry.get("optionId") or "").strip()
        if raw_id != target:
            continue
        meta = entry.get("_meta")
        air = (meta.get("jetbrains") or {}).get("air") if isinstance(meta, dict) else None
        re_block = air.get("reasoningEfforts") if isinstance(air, dict) else None
        values = re_block.get("values") if isinstance(re_block, dict) else None
        if isinstance(values, list):
            return tuple(str(v).strip().lower() for v in values if isinstance(v, str) and v.strip())
    return ()


def nearest_effort(requested: str, offered: list[str] | tuple[str, ...]) -> str | None:
    """Return the offered effort closest to ``requested`` (ties pick lower effort)."""
    req = str(requested or "").strip().lower()
    if not req or req == "auto":
        return None
    norm_offered = [str(o).strip().lower() for o in offered if str(o).strip()]
    if not norm_offered:
        return None
    if req in norm_offered:
        return req
    if req not in EFFORT_LEVELS:
        return None
    want = EFFORT_LEVELS.index(req)
    ranked = sorted(
        (abs(EFFORT_LEVELS.index(o) - want), EFFORT_LEVELS.index(o), o)
        for o in norm_offered
        if o in EFFORT_LEVELS
    )
    return ranked[0][2] if ranked else None


def _current_option_value(config_options: Any, option_id: str) -> str:
    for opt in config_options or []:
        if isinstance(opt, dict) and opt.get("id") == option_id:
            return str(opt.get("currentValue") or "").strip()
    return ""


def _option_values(config_options: Any, option_id: str, category: str = "") -> list[str]:
    for opt in config_options or []:
        if not isinstance(opt, dict):
            continue
        if opt.get("id") == option_id or (category and opt.get("category") == category):
            vals: list[str] = []
            for entry in opt.get("options") or []:
                if isinstance(entry, dict) and entry.get("value"):
                    vals.append(str(entry["value"]).strip())
            return vals
    return []


class AcpSession:
    def __init__(
        self,
        conn: AcpConnection,
        session_id: str,
        gate: PermissionGate,
        *,
        on_activity: Callable[[], None] | None = None,
    ) -> None:
        self.conn = conn
        self.session_id = session_id
        self.gate = gate
        self._on_activity = on_activity
        self.updates: queue.Queue[dict[str, Any]] = queue.Queue()
        self.surface: list[dict[str, Any]] = []
        self.effective_model = ""
        self.effective_effort = ""
        self.effective_brave_mode = ""
        self.last_activity = time.monotonic()
        self._usage_lock = threading.Lock()
        self._usage_history: collections.deque[dict[str, Any]] = collections.deque(maxlen=64)
        # Session-level last valid frame: the carry-forward source for sub-turns
        # that receive no fresh ``usage_update``. Never cleared by
        # ``reset_turn_usage`` (see below).
        self._last_usage_update: dict[str, Any] | None = None
        # Per-logical-turn high-water mark of validated ``used``. Later internal
        # hops can report a smaller ``used``; the reported occupancy must not
        # regress within a turn. Cleared only at logical-turn boundaries via
        # ``reset_turn_usage`` -- never on a ``size`` change, since auxiliary
        # hops in the same turn may legitimately report a different window.
        # ``_turn_peak_size`` is the ``size`` of the frame that set the peak,
        # so the reported (used, size) pair always comes from one frame.
        self._turn_peak_used: int | None = None
        self._turn_peak_size: int | None = None

    def mark_activity(self) -> None:
        self.last_activity = time.monotonic()
        if self._on_activity is not None:
            self._on_activity()

    def record_usage_update(self, update: dict[str, Any]) -> None:
        parsed = parse_usage_update(update)
        if parsed is None:
            return
        with self._usage_lock:
            self._last_usage_update = parsed
            self._usage_history.append(parsed)
            # The peak is only ever cleared by reset_turn_usage() at
            # logical-turn boundaries. A different ``size`` here means a
            # different (e.g. auxiliary) model hop, not a new turn, so it
            # must not discard the main model's peak.
            if self._turn_peak_used is None or parsed["used"] > self._turn_peak_used:
                self._turn_peak_used = parsed["used"]
                self._turn_peak_size = parsed["size"]

    def last_usage_update(self) -> dict[str, Any] | None:
        """Merged turn snapshot: peak (``used``, ``size``) + latest ``cost``.

        ``used``/``size`` come from the frame that set the per-logical-turn
        high-water mark, so a later internal hop with a smaller context or a
        different window cannot regress the reported occupancy; ``cost``
        (which accumulates across hops) always comes from the most recent
        validated frame. Returns the session-level last valid frame
        unchanged when no new frame arrived in the current turn
        (carry-forward), or ``None`` before any valid frame.
        """
        with self._usage_lock:
            if self._last_usage_update is None:
                return None
            snap = dict(self._last_usage_update)
            if self._turn_peak_used is not None:
                snap["used"] = self._turn_peak_used
                if self._turn_peak_size is not None:
                    snap["size"] = self._turn_peak_size
            return snap

    def reset_turn_usage(self) -> None:
        """Begin a new logical turn: clear only the turn high-water mark.

        The session-level last valid frame is retained so sub-turns without
        a fresh ``usage_update`` carry forward the last known occupancy
        instead of falling back to a delta-only local estimate.
        """
        with self._usage_lock:
            self._turn_peak_used = None
            self._turn_peak_size = None

    def prompt(self, blocks: str | list[dict[str, Any]], timeout: float | None = None) -> PromptResult:
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        if not self.conn.supports_images and any(b.get("type") == "image" for b in blocks):
            logger.warning("junie-acp-parked: agent did not declare image support; dropping images")
            blocks = [b for b in blocks if b.get("type") != "image"]
        self.mark_activity()
        result = self.conn.request(
            "session/prompt",
            {"sessionId": self.session_id, "prompt": blocks},
            timeout=timeout,
        )
        res = result if isinstance(result, dict) else {}
        stop = res.get("stopReason")
        if stop not in STOP_REASON_FINISH:
            raise AcpError(f"unknown Junie ACP stopReason {stop!r}")
        return PromptResult(stop, STOP_REASON_FINISH[stop], res)

    def cancel(self) -> None:
        self.conn.cancel_session(self.session_id)

    def close(self) -> None:
        self.conn.close_session(self.session_id)


def _apply_config_options(
    conn: AcpConnection,
    session: AcpSession,
    *,
    model: str | None = None,
    effort: str | None = None,
    brave_mode: str = "off",
    timeout: float = 30.0,
) -> None:
    """Apply ``model``, ``effort``, and ``brave_mode`` via ``session/set_config_option``."""
    options = list(session.surface)
    req_model = str(model or "").strip()
    if req_model and req_model.lower() not in MODEL_PASSTHROUGH_SENTINELS:
        wire_model = resolve_wire_model_id(options, req_model)
        if options and wire_model is None:
            logger.warning("junie-acp-parked: model %r not advertised by session; keeping server default", req_model)
        else:
            chosen = wire_model or req_model
            res = conn.request(
                "session/set_config_option",
                {"sessionId": session.session_id, "configId": "model", "value": chosen},
                timeout=timeout,
            )
            if isinstance(res, dict) and isinstance(res.get("configOptions"), list):
                options = res["configOptions"]
                session.surface = options
            session.effective_model = chosen
    if not session.effective_model:
        session.effective_model = _current_option_value(options, "model")

    req_effort = str(effort or "").strip().lower()
    if req_effort and req_effort != "auto":
        offered = _option_values(options, "effort", category="thought_level")
        if not offered and session.effective_model:
            offered = list(extract_model_efforts(options, session.effective_model))
        picked_effort = nearest_effort(req_effort, offered)
        if picked_effort:
            try:
                res = conn.request(
                    "session/set_config_option",
                    {"sessionId": session.session_id, "configId": "effort", "value": picked_effort},
                    timeout=timeout,
                )
                if isinstance(res, dict) and isinstance(res.get("configOptions"), list):
                    options = res["configOptions"]
                    session.surface = options
                session.effective_effort = picked_effort
            except AcpRpcError as exc:
                if exc.code == -32602 or str(exc.code) == "-32602":
                    logger.warning(
                        "junie-acp-parked: effort %r refused for model %r (%s); keeping default",
                        picked_effort,
                        session.effective_model,
                        str(exc)[:120],
                    )
                else:
                    raise
    if not session.effective_effort:
        session.effective_effort = _current_option_value(options, "effort")

    brave_offered = _option_values(options, "brave_mode")
    if brave_mode and (not brave_offered or brave_mode in brave_offered):
        try:
            conn.request(
                "session/set_config_option",
                {"sessionId": session.session_id, "configId": "brave_mode", "value": brave_mode},
                timeout=timeout,
            )
            session.effective_brave_mode = brave_mode
        except AcpRpcError as exc:
            logger.warning("junie-acp-parked: brave_mode=%r rejected (%s)", brave_mode, str(exc)[:120])


def _attach_handlers(conn: AcpConnection, session: AcpSession, gate: PermissionGate) -> None:
    def on_update(update: dict[str, Any]) -> None:
        session.mark_activity()
        gate.observe_update(update)
        utype = update.get("sessionUpdate")
        if utype == "config_option_update":
            new_opts = update.get("configOptions")
            if isinstance(new_opts, list):
                session.surface = new_opts
            return
        if utype == "usage_update":
            session.record_usage_update(update)
            return
        session.updates.put(update)

    conn.attach_session(session.session_id, on_update, gate.decide)


def new_session(
    conn: AcpConnection,
    *,
    mcp_server: dict[str, Any] | None,
    gate: PermissionGate,
    model: str | None = None,
    effort: str | None = None,
    brave_mode: str = "off",
    on_activity: Callable[[], None] | None = None,
    timeout: float = 60.0,
) -> AcpSession:
    """Open a fresh Junie ACP session with our loopback HTTP MCP server attached."""
    # Never log these params: mcp_server carries the Bearer token.
    mcp_list = [mcp_server] if mcp_server is not None else []
    result = conn.request(
        "session/new",
        {"cwd": conn.cwd, "mcpServers": mcp_list},
        timeout=timeout,
    )
    res = result if isinstance(result, dict) else {}
    sid = str(res.get("sessionId") or "").strip()
    if not sid:
        raise AcpError("Junie session/new returned no sessionId")
    session = AcpSession(conn, sid, gate, on_activity=on_activity)
    session.surface = res.get("configOptions") if isinstance(res.get("configOptions"), list) else []
    _attach_handlers(conn, session, gate)
    _apply_config_options(conn, session, model=model, effort=effort, brave_mode=brave_mode)
    # Drop creation-time notifications before the first prompt.
    while True:
        try:
            session.updates.get_nowait()
        except queue.Empty:
            break
    return session


def resume_session(
    conn: AcpConnection,
    *,
    session_id: str,
    mcp_server: dict[str, Any] | None,
    gate: PermissionGate,
    model: str | None = None,
    effort: str | None = None,
    brave_mode: str = "off",
    on_activity: Callable[[], None] | None = None,
    timeout: float = 60.0,
) -> AcpSession:
    """Resume an existing Junie ACP session attached to a fresh ParkedMcpServer."""
    target = str(session_id or "").strip()
    if not target:
        raise AcpError("session/resume requires a non-empty sessionId")
    if not conn.supports_session_resume:
        raise AcpError("Junie ACP server does not advertise sessionCapabilities.resume")
    mcp_list = [mcp_server] if mcp_server is not None else []
    # Never log these params: mcp_server carries the Bearer token.
    result = conn.request(
        "session/resume",
        {"sessionId": target, "cwd": conn.cwd, "mcpServers": mcp_list},
        timeout=timeout,
    )
    res = result if isinstance(result, dict) else {}
    reported_sid = str(res.get("sessionId") or "").strip()
    if reported_sid and reported_sid != target:
        raise AcpError(f"session/resume returned mismatched sessionId ({reported_sid[:12]!r} != {target[:12]!r})")
    session = AcpSession(conn, target, gate, on_activity=on_activity)
    session.surface = res.get("configOptions") if isinstance(res.get("configOptions"), list) else []
    _attach_handlers(conn, session, gate)
    _apply_config_options(conn, session, model=model, effort=effort, brave_mode=brave_mode)
    while True:
        try:
            session.updates.get_nowait()
        except queue.Empty:
            break
    return session


def switch_model_and_effort(
    conn: AcpConnection,
    session: AcpSession,
    *,
    model: str | None,
    effort: str | None,
    brave_mode: str = "off",
) -> None:
    """Switch model and/or effort in place on a live Junie session."""
    _apply_config_options(conn, session, model=model, effort=effort, brave_mode=brave_mode)
