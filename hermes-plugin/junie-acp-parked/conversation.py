"""Conversation & warm-pool manager for Junie Parked-MCP sessions.

Key invariants:
  * Junie's ``--allowed-tools`` is a process-level flag without wildcard
    support, so each conversation keeps a deterministic ``server_name`` derived
    from the canonical tool digest. When the declared tool list changes, the
    session is retired AND the Junie child process is recycled with the updated
    ``--allowed-tools=...`` flag.
  * When ``tools`` is empty, ``--allowed-tools=`` is still passed so Junie's
    native file/shell tools stay hidden.
  * ``brave_mode`` defaults to ``"off"`` (Safe) as defense-in-depth alongside
    ``--allowed-tools`` and the fail-closed ``PermissionGate``.
  * ``step_deadline_seconds`` resets on every ACP ``session/update`` or parked
    MCP arrival so long active coding turns finish while silent hangs fail fast
    and recycle the subprocess.
  * Idle checkpoints store hashed affinity keys, fingerprints, tool digest,
    ``server_name``, ``model``, ``effort``, and raw ``session_id`` — zero
    prompt or reply text.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import plugin_config as _plugin_config
from . import resume_store as _resume_store
from ._hermes_seam import get_auxiliary_call_task, get_runtime_session_env
from .acp_connection import AcpConnection, AcpError
from .allowed_tools import (
    mcp_tools,
    server_name_for_tools,
    tools_digest,
    with_allowed_tools_args,
)
from .matcher import (
    TurnView,
    audios,
    canonical_args,
    classify,
    explain_mismatch,
    fingerprint,
    images,
    trailing_tool_round,
    view_after,
)
from .parked_mcp import ParkedCall, ParkedMcpServer
from .permission import PermissionGate
from .session import (
    AcpSession,
    PromptResult,
    new_session,
    resume_session,
    switch_model_and_effort,
)
from .usage import build_completion_usage, parse_result_usage

logger = logging.getLogger(__name__)

_SETTLE_DRAIN_SECONDS = 0.05
_DEFAULT_CALL_DEADLINE_SECONDS = 300.0  # Junie CLI 26.12.2 waited 310.0s live without disconnect
_MAX_REPLAY_BYTES = 200_000
_MAX_TOOL_RESULT_CHARS = 32_000


class ProviderError(RuntimeError):
    """Base error surfaced to Hermes."""


class CancelledByUser(ProviderError):
    """Caller cancelled the in-flight request."""


class StepTimeout(ProviderError):
    """No ACP activity within ``step_deadline_seconds``."""


def _make_isolated_cwd() -> str:
    return tempfile.mkdtemp(prefix="hermes-junie-acp-")


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("image", "image_url", "input_image"):
                    parts.append("[image]")
                elif ptype == "input_audio":
                    parts.append("[audio]")
                else:
                    text = part.get("text")
                    if text is not None:
                        parts.append(str(text))
            elif part is not None:
                parts.append(str(part))
        return "\n".join(parts)
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "")
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _trim_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = max(64, (limit - 64) // 2)
    omitted = len(text) - half * 2
    return f"{text[:half]}\n...[truncated {omitted} chars]...\n{text[-half:]}"


def _messages_to_blocks(
    messages: Sequence[dict[str, Any]],
    *,
    header: str | None = None,
    include_roles: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Render OpenAI messages into ACP content blocks (preserving inline images)."""
    text_parts: list[str] = []
    image_blocks: list[dict[str, Any]] = []
    if header:
        text_parts.append(header)
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        body = _content_text(content).strip()
        if role == "tool":
            body = _trim_middle(body, _MAX_TOOL_RESULT_CHARS)
            call_id = str(msg.get("tool_call_id") or "")
            label = f"[TOOL RESULT {call_id}]" if call_id else "[TOOL RESULT]"
            text_parts.append(f"{label}\n{body}" if body else label)
        elif role == "assistant" and msg.get("tool_calls"):
            calls_desc: list[str] = []
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                calls_desc.append(f"{fn.get('name', '?')}({fn.get('arguments', '{}')})")
            line = "[ASSISTANT TOOL CALLS] " + "; ".join(calls_desc)
            if body:
                line = f"[ASSISTANT]\n{body}\n{line}"
            text_parts.append(line)
        else:
            if include_roles:
                tag = role.upper()
                text_parts.append(f"[{tag}]\n{body}" if body else f"[{tag}]")
            elif body:
                text_parts.append(body)
        if audios(content):
            text_parts.append("[Note: audio input is not supported by Junie ACP and was omitted.]")
        for mime, b64 in images(content):
            image_blocks.append({"type": "image", "mimeType": mime, "data": b64})
    full_text = "\n\n".join(part for part in text_parts if part)
    if len(full_text.encode("utf-8")) > _MAX_REPLAY_BYTES:
        full_text = _trim_middle(full_text, _MAX_REPLAY_BYTES // 2)
    blocks: list[dict[str, Any]] = [{"type": "text", "text": full_text}]
    blocks.extend(image_blocks)
    return blocks, full_text


def render_replay_blocks(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    header = (
        "You are serving as the model backend for Hermes Agent.\n"
        "Respond directly to the user's latest message using the attached MCP tools when tools are needed. "
        "Do not run shell or filesystem tools outside the attached MCP tools.\n"
        "Conversation transcript follows:"
    )
    return _messages_to_blocks(messages, header=header, include_roles=True)


def render_delta_blocks(delta: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    return _messages_to_blocks(delta, header=None, include_roles=len(delta) > 1 or any(m.get("role") != "user" for m in delta if isinstance(m, dict)))


def _tool_answer(content: Any, steer_note: str = "") -> tuple[str, list[tuple[str, str]]]:
    text = _content_text(content)
    if steer_note:
        text = f"{text}\n\n[USER STEER]\n{steer_note}" if text else f"[USER STEER]\n{steer_note}"
    return text, images(content)


def _capture_session_id() -> str:
    try:
        sid, _ = get_runtime_session_env()
        return sid
    except Exception:
        return ""


class Conversation:
    """Owns one logical Hermes conversation's warm Junie ACP child and parked MCP bridge."""

    def __init__(
        self,
        key: str,
        command: str,
        base_args: Sequence[str],
        *,
        base_env: Mapping[str, str] | None = None,
        source_env: Mapping[str, str] | None = None,
        stateless: bool = False,
        cwd: str | None = None,
        owns_cwd: bool = False,
        resume_store_path: Path | None = None,
        resume_scope: str = "",
        step_deadline: float | None = None,
        call_deadline: float | None = None,
        collect_window: float | None = None,
        brave_mode: str | None = None,
        initialize_timeout: float | None = None,
    ) -> None:
        self.key = key
        self._command = command
        self._base_args = tuple(base_args)
        self._base_env = dict(base_env) if base_env is not None else None
        self._source_env = dict(source_env) if source_env is not None else None
        self.stateless = stateless
        self.cwd = cwd or _make_isolated_cwd()
        self._owns_cwd = (cwd is None) or owns_cwd
        self._resume_store_path = resume_store_path
        self._resume_scope = resume_scope
        self._step_deadline_override = step_deadline
        self._call_deadline_override = call_deadline
        self._collect_window_override = collect_window
        self._brave_mode_override = brave_mode
        self._init_timeout_override = initialize_timeout

        self.lock = threading.RLock()
        self._spawn_lock = threading.Lock()
        self.events: queue.Queue[tuple[int, str, Any]] = queue.Queue()
        self.gen = 0
        self.closed = False
        self.retire_reason = ""
        self.last_used = time.monotonic()

        self.conn: AcpConnection | None = None
        self.conn_tools_digest = ""
        self.server: ParkedMcpServer | None = None
        self.session: AcpSession | None = None
        self.gate: PermissionGate | None = None
        self.prompt_thread: threading.Thread | None = None
        self._close_threads: list[threading.Thread] = []
        self.owner_token: threading.Event | None = None

        self.tools_digest = ""
        self.server_name = ""
        self.model = ""
        self.effort = ""
        self.view = TurnView()
        self.handed: list[ParkedCall] = []
        self.guard: set[tuple[str, str]] = set()
        self._last_prompt_text = ""
        self._ckpt_persisted = False

    # -- settings --------------------------------------------------------------

    @property
    def step_deadline(self) -> float:
        if self._step_deadline_override is not None:
            return max(0.5, float(self._step_deadline_override))
        return _plugin_config.resolve_float(
            "step_deadline_seconds",
            "HERMES_JUNIE_ACP_PARKED_STEP_DEADLINE_SECONDS",
            300.0,
            minimum=1.0,
            source_env=self._source_env,
        )

    @property
    def call_deadline(self) -> float:
        if self._call_deadline_override is not None:
            return max(0.5, float(self._call_deadline_override))
        return _plugin_config.resolve_float(
            "call_deadline_seconds",
            "HERMES_JUNIE_ACP_PARKED_CALL_DEADLINE_SECONDS",
            _DEFAULT_CALL_DEADLINE_SECONDS,
            minimum=1.0,
            source_env=self._source_env,
        )

    @property
    def collect_window(self) -> float:
        if self._collect_window_override is not None:
            return max(0.0, min(5.0, float(self._collect_window_override)))
        return _plugin_config.resolve_float(
            "collect_window_seconds",
            "HERMES_JUNIE_ACP_PARKED_COLLECT_WINDOW_SECONDS",
            0.05,
            minimum=0.0,
            maximum_clamp=5.0,
            source_env=self._source_env,
        )

    @property
    def brave_mode(self) -> str:
        if self._brave_mode_override is not None:
            return self._brave_mode_override
        return _plugin_config.resolve_str(
            "brave_mode",
            "HERMES_JUNIE_ACP_PARKED_BRAVE_MODE",
            "off",
            choices=frozenset({"off", "brave-auto", "on"}),
            source_env=self._source_env,
        )

    @property
    def init_timeout(self) -> float:
        if self._init_timeout_override is not None:
            return max(1.0, float(self._init_timeout_override))
        return _plugin_config.resolve_float(
            "initialize_timeout_seconds",
            "HERMES_JUNIE_ACP_PARKED_INITIALIZE_TIMEOUT_SECONDS",
            90.0,
            minimum=1.0,
            source_env=self._source_env,
        )

    def _disk_resume_eligible(self) -> bool:
        return (
            not self.stateless
            and bool(self.key)
            and self._resume_store_path is not None
            and _resume_store.disk_resume_enabled(self._source_env)
        )

    def update_env(self, *, base_env: Mapping[str, str] | None, source_env: Mapping[str, str] | None) -> None:
        with self.lock:
            if base_env is not None:
                self._base_env = dict(base_env)
            if source_env is not None:
                self._source_env = dict(source_env)

    # -- public API ------------------------------------------------------------

    def run(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        token: threading.Event | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        token = token or threading.Event()
        if token.is_set():
            raise CancelledByUser("request cancelled")

        specs = mcp_tools(tools)
        t_digest = tools_digest(specs)
        s_name = server_name_for_tools(specs)
        req_model = str(model or "").strip()
        req_effort = str(effort or "").strip().lower()

        disk_ckpt: dict[str, Any] | None = None
        if self.view.consumed == 0 and self._disk_resume_eligible():
            disk_ckpt = _resume_store.load_checkpoint(
                self._resume_store_path,
                self.key,
                expected_scope=self._resume_scope,
                ttl_seconds=_resume_store.resume_ttl_seconds(self._source_env),
            )

        decision_kind = ""
        resume_ckpt: dict[str, Any] | None = None
        delta_msgs: list[dict[str, Any]] = []
        invalidate_ckpt = False
        need_open = False
        need_resume = False
        need_switch = False
        recycle_conn = False

        with self.lock:
            if self.closed:
                raise CancelledByUser("conversation closed")
            decision = classify(messages, self.view, tools)
            why = ""
            if (
                decision.kind == "replay"
                and self.view.consumed == 0
                and not self.view.retired
                and disk_ckpt is not None
                and not disk_ckpt.get("prefix_drifted", False)
                and self._disk_resume_eligible()
            ):
                msgs_clean = [m for m in messages if isinstance(m, dict)]
                ckpt_consumed = int(disk_ckpt["consumed"])
                if (
                    disk_ckpt.get("tools_digest") == t_digest
                    and disk_ckpt.get("server_name") == s_name
                    and 0 < ckpt_consumed < len(msgs_clean)
                    and fingerprint(msgs_clean[:ckpt_consumed]) == disk_ckpt.get("prefix_fp")
                ):
                    cand_delta = msgs_clean[ckpt_consumed:]
                    if any(m.get("role") == "user" for m in cand_delta):
                        decision.kind = "disk_resume"
                        resume_ckpt = disk_ckpt
                        delta_msgs = cand_delta
            if decision.kind == "continue" and t_digest != self.tools_digest:
                decision.kind, why = "replay", "tool list changed"
                recycle_conn = True
            elif decision.kind == "continue" and (req_model != self.model or req_effort != self.effort):
                decision.kind, why = "switch", "model or effort changed"
            if decision.kind == "resume_held" and self.session is not None and not self.handed and self.view.live:
                raise ProviderError("duplicate tool-result request while step is still running")
            if decision.kind == "resume_held" and (self.session is None or not self.handed):
                decision.kind = "replay"
            if (
                self.view.live
                and not self.stateless
                and decision.kind not in ("guest", "resume_held")
                and get_auxiliary_call_task()
            ):
                return {"guest": True}
            if decision.kind == "guest":
                return {"guest": True}
            if decision.kind == "replay" and self.view.consumed and not why:
                why = (
                    f"session retired ({self.retire_reason})"
                    if self.view.retired
                    else "history prefix drifted"
                    if self.view.prefix_drifted
                    else explain_mismatch(messages, list(self.view.seen))
                )
            self.last_used = time.monotonic()
            logger.info("junie-acp-parked turn: %s%s", decision.kind, f" ({why})" if why else "")

            if self._ckpt_persisted or disk_ckpt is not None:
                invalidate_ckpt = True
                self._ckpt_persisted = False

            self.owner_token = token
            decision_kind = decision.kind

            if decision.kind == "resume_held":
                self.view = replace(self.view, prefix_drifted=self.view.prefix_drifted or decision.prefix_drifted)
                gen = self.gen
                steer_note = "\n\n".join(
                    _content_text(m.get("content")).strip() for m in decision.steer_messages if _content_text(m.get("content")).strip()
                )
                handed = list(self.handed)
                self.handed = []
                if self.session is not None:
                    self.session.reset_turn_usage()
                    self.session.mark_activity()
                for idx, call in enumerate(handed):
                    note = steer_note if idx == len(handed) - 1 else ""
                    text, imgs = _tool_answer(decision.tool_results.get(call.id), note)
                    call.answer(text, images=imgs)
            elif decision.kind == "continue":
                gen = self.gen
                delta_msgs = decision.delta
                self.guard.clear()
                if self.session is not None:
                    self.session.reset_turn_usage()
                blocks, text = render_delta_blocks(delta_msgs)
                self._last_prompt_text = text
                self._start_prompt_locked(gen, blocks, messages)
            elif decision.kind == "switch":
                gen = self.gen
                delta_msgs = decision.delta
                need_switch = True
            elif decision.kind == "disk_resume":
                self._retire_locked("disk_resume", recycle_conn=False)
                gen = self.gen
                need_resume = True
            else:
                # supersede or replay
                self._retire_locked(decision.kind, recycle_conn=recycle_conn or (t_digest != self.conn_tools_digest))
                gen = self.gen
                self.guard = trailing_tool_round(messages) if decision.kind == "replay" else set()
                need_open = True

        if invalidate_ckpt and self._disk_resume_eligible():
            _resume_store.delete_checkpoint(self._resume_store_path, self.key, scope=self._resume_scope)

        if need_resume and resume_ckpt is not None:
            self._resume_or_replay(gen, messages, specs, t_digest, s_name, req_model, req_effort, resume_ckpt, delta_msgs, token)
        elif need_open:
            self._open_and_prompt(gen, messages, specs, t_digest, s_name, req_model, req_effort, token)
        elif need_switch:
            gen = self._switch_or_replay(gen, messages, specs, t_digest, s_name, req_model, req_effort, delta_msgs, token)

        return self._await(messages, gen, token, decision_kind=decision_kind)

    def cancel(self, token: threading.Event | None = None) -> None:
        if token is not None:
            token.set()
        with self.lock:
            if token is not None and self.owner_token is not token:
                return
            self._retire_locked("cancelled", recycle_conn=False)

    def live(self) -> bool:
        with self.lock:
            return self.view.live or (self.session is not None and self.conn is not None and self.conn.alive())

    def close(self) -> None:
        with self.lock:
            self.closed = True
            conn = self._retire_locked("closed", recycle_conn=True, defer_close=True)
            pending_close = list(self._close_threads)
            self._close_threads.clear()
            cwd = self.cwd if self._owns_cwd else None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
        for t in pending_close:
            t.join(timeout=15.0)
        if cwd:
            with contextlib.suppress(OSError):
                shutil.rmtree(cwd, ignore_errors=True)

    # -- internal helpers ------------------------------------------------------

    def _retire_locked(self, reason: str, *, recycle_conn: bool, defer_close: bool = False) -> AcpConnection | None:
        self.gen += 1
        self.retire_reason = reason
        server, session, conn = self.server, self.session, self.conn
        self.server = None
        self.session = None
        self.gate = None
        self.handed = []
        self.view = TurnView(retired=True)
        if recycle_conn:
            self.conn = None
            self.conn_tools_digest = ""

        # Release ordering: retire server first (refuse stragglers), cancel session, then release parked HTTP calls.
        if server is not None:
            server.retire()
        if session is not None:
            with contextlib.suppress(Exception):
                session.cancel()
        if server is not None:
            server.close()
        if session is not None:
            with contextlib.suppress(Exception):
                session.close()
        if recycle_conn and conn is not None:
            if defer_close:
                return conn
            self._close_threads = [t for t in self._close_threads if t.is_alive()]
            t = threading.Thread(target=conn.close, name="junie-acp-close", daemon=True)
            self._close_threads.append(t)
            t.start()
        return None

    def _ensure_conn(self, specs: list[dict[str, Any]], t_digest: str, s_name: str, token: threading.Event) -> AcpConnection:
        with self._spawn_lock:
            if token.is_set():
                raise CancelledByUser("request cancelled")
            with self.lock:
                conn = self.conn
                same_tools = self.conn_tools_digest == t_digest
            if conn is not None and conn.alive() and same_tools:
                return conn
            if conn is not None:
                conn.close()
                with self.lock:
                    if self.conn is conn:
                        self.conn = None
                        self.conn_tools_digest = ""

            args = with_allowed_tools_args(self._base_args, s_name, specs)
            new_conn = AcpConnection(self._command, args, self.cwd, base_env=self._base_env)
            try:
                new_conn.start()
                new_conn.initialize(timeout=self.init_timeout)
            except BaseException:
                new_conn.close()
                raise
            with self.lock:
                if self.closed or token.is_set():
                    new_conn.close()
                    raise CancelledByUser("request cancelled")
                self.conn = new_conn
                self.conn_tools_digest = t_digest
            return new_conn

    def _make_server_and_gate(
        self, gen: int, specs: list[dict[str, Any]], s_name: str
    ) -> tuple[ParkedMcpServer, PermissionGate]:
        def on_call(call: ParkedCall) -> None:
            self.events.put((gen, "call", call))

        def on_deadline(call: ParkedCall) -> None:
            self.events.put((gen, "call_deadline", call))

        server = ParkedMcpServer(
            specs,
            on_call,
            deadline=self.call_deadline,
            on_deadline=on_deadline,
            server_name=s_name,
        ).start()
        gate = PermissionGate(s_name, server.tool_names, on_tool_completed=server.mark_completed)
        return server, gate

    def _start_prompt_locked(self, gen: int, blocks: list[dict[str, Any]], messages: Sequence[dict[str, Any]]) -> None:
        session = self.session
        assert session is not None
        self.view = TurnView(
            consumed=len([m for m in messages if isinstance(m, dict)]),
            prefix_fp=fingerprint(list(messages)),
            live=True,
        )

        def worker() -> None:
            try:
                res = session.prompt(blocks, timeout=None)
                self.events.put((gen, "done", res))
            except BaseException as exc:
                self.events.put((gen, "error", exc))

        t = threading.Thread(target=worker, name=f"junie-acp-prompt-{gen}", daemon=True)
        self.prompt_thread = t
        t.start()

    def _open_and_prompt(
        self,
        gen: int,
        messages: list[dict[str, Any]],
        specs: list[dict[str, Any]],
        t_digest: str,
        s_name: str,
        req_model: str,
        req_effort: str,
        token: threading.Event,
    ) -> None:
        conn = self._ensure_conn(specs, t_digest, s_name, token)
        server, gate = self._make_server_and_gate(gen, specs, s_name)
        mcp_cfg = server.acp_mcp_server_config() if specs else None
        try:
            session = new_session(
                conn,
                mcp_server=mcp_cfg,
                gate=gate,
                model=req_model or None,
                effort=req_effort or None,
                brave_mode=self.brave_mode,
            )
        except BaseException:
            server.close()
            raise
        with self.lock:
            if self.closed or self.gen != gen or token.is_set():
                server.close()
                session.close()
                raise CancelledByUser("request cancelled")
            self.server = server
            self.gate = gate
            self.session = session
            self.tools_digest = t_digest
            self.server_name = s_name
            self.model = req_model
            self.effort = req_effort
            blocks, text = render_replay_blocks(messages)
            self._last_prompt_text = text
            self._start_prompt_locked(gen, blocks, messages)

    def _resume_or_replay(
        self,
        gen: int,
        messages: list[dict[str, Any]],
        specs: list[dict[str, Any]],
        t_digest: str,
        s_name: str,
        req_model: str,
        req_effort: str,
        ckpt: dict[str, Any],
        delta_msgs: list[dict[str, Any]],
        token: threading.Event,
    ) -> None:
        try:
            conn = self._ensure_conn(specs, t_digest, s_name, token)
            server, gate = self._make_server_and_gate(gen, specs, s_name)
            mcp_cfg = server.acp_mcp_server_config() if specs else None
            try:
                session = resume_session(
                    conn,
                    session_id=str(ckpt["session_id"]),
                    mcp_server=mcp_cfg,
                    gate=gate,
                    model=req_model or None,
                    effort=req_effort or None,
                    brave_mode=self.brave_mode,
                )
            except BaseException:
                server.close()
                raise
            with self.lock:
                if self.closed or self.gen != gen or token.is_set():
                    server.close()
                    session.close()
                    raise CancelledByUser("request cancelled")
                self.server = server
                self.gate = gate
                self.session = session
                self.tools_digest = t_digest
                self.server_name = s_name
                self.model = req_model
                self.effort = req_effort
                blocks, text = render_delta_blocks(delta_msgs)
                self._last_prompt_text = text
                self._start_prompt_locked(gen, blocks, messages)
        except CancelledByUser:
            raise
        except Exception as exc:
            logger.warning("junie-acp-parked: disk resume failed (%s: %s); falling back to replay", type(exc).__name__, exc)
            if self._disk_resume_eligible():
                _resume_store.delete_checkpoint(self._resume_store_path, self.key, scope=self._resume_scope)
            with self.lock:
                self._retire_locked("resume_failed", recycle_conn=False)
                new_gen = self.gen
            self._open_and_prompt(new_gen, messages, specs, t_digest, s_name, req_model, req_effort, token)

    def _switch_or_replay(
        self,
        gen: int,
        messages: list[dict[str, Any]],
        specs: list[dict[str, Any]],
        t_digest: str,
        s_name: str,
        req_model: str,
        req_effort: str,
        delta_msgs: list[dict[str, Any]],
        token: threading.Event,
    ) -> int:
        with self.lock:
            session = self.session
        if session is not None:
            try:
                switch_model_and_effort(
                    session.conn,
                    session,
                    model=req_model or None,
                    effort=req_effort or None,
                    brave_mode=self.brave_mode,
                )
                with self.lock:
                    if not self.closed and self.gen == gen and self.session is session and not token.is_set():
                        self.model = req_model
                        self.effort = req_effort
                        session.reset_turn_usage()
                        blocks, text = render_delta_blocks(delta_msgs)
                        self._last_prompt_text = text
                        self._start_prompt_locked(gen, blocks, messages)
                        return gen
            except Exception as exc:
                logger.warning("junie-acp-parked: in-place switch failed (%s: %s); replaying", type(exc).__name__, exc)
        with self.lock:
            self._retire_locked("switch_failed", recycle_conn=False)
            new_gen = self.gen
        self._open_and_prompt(new_gen, messages, specs, t_digest, s_name, req_model, req_effort, token)
        return new_gen

    def _drain_updates(self, session: AcpSession | None, text_chunks: list[str], thought_chunks: list[str]) -> None:
        if session is None:
            return
        while True:
            try:
                upd = session.updates.get_nowait()
            except queue.Empty:
                break
            utype = upd.get("sessionUpdate")
            content = upd.get("content")
            if utype == "agent_message_chunk" and isinstance(content, dict) and content.get("type") == "text":
                text_chunks.append(str(content.get("text") or ""))
            elif utype == "agent_thought_chunk" and isinstance(content, dict) and content.get("type") == "text":
                thought_chunks.append(str(content.get("text") or ""))

    def _await(
        self,
        messages: list[dict[str, Any]],
        gen: int,
        token: threading.Event,
        *,
        decision_kind: str,
    ) -> dict[str, Any]:
        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        batch: list[ParkedCall] = []
        collect_until: float | None = None
        step_budget = self.step_deadline
        last_activity = time.monotonic()

        while True:
            if token.is_set():
                raise CancelledByUser("request cancelled")
            with self.lock:
                session = self.session
                if self.gen != gen:
                    raise CancelledByUser("request superseded")
            if session is not None and session.last_activity > last_activity:
                last_activity = session.last_activity
            self._drain_updates(session, text_chunks, thought_chunks)

            now = time.monotonic()
            if collect_until is not None and now >= collect_until and batch:
                return self._finish_tool_batch(messages, gen, batch, text_chunks, thought_chunks, session)

            if now - last_activity >= step_budget:
                logger.warning("junie-acp-parked: step deadline exceeded (%.1fs idle); recycling child", step_budget)
                with self.lock:
                    if self.gen == gen:
                        self._retire_locked("step_timeout", recycle_conn=True)
                raise StepTimeout(f"Junie ACP step produced no activity for {step_budget:g}s")

            wait_s = 0.05
            if collect_until is not None:
                wait_s = max(0.005, min(wait_s, collect_until - now))
            try:
                ev_gen, kind, payload = self.events.get(timeout=wait_s)
            except queue.Empty:
                continue
            if ev_gen != gen:
                continue
            last_activity = time.monotonic()
            if kind == "call":
                call: ParkedCall = payload
                sig = (call.name, canonical_args(call.arguments))
                if sig in self.guard:
                    logger.warning("junie-acp-parked: replay guard refused duplicate tool call %s", call.name)
                    call.answer("Skipped: identical tool call was already executed before replay.", is_error=True)
                    continue
                batch.append(call)
                if collect_until is None:
                    collect_until = time.monotonic() + self.collect_window
            elif kind == "call_deadline":
                # Parked HTTP call timed out; continue waiting for Junie to wrap up or hit step deadline.
                logger.warning("junie-acp-parked: parked MCP call deadline exceeded for %s", payload.name)
            elif kind == "done":
                self._drain_updates(session, text_chunks, thought_chunks)
                # Brief settle drain for any trailing agent_message_chunk.
                time.sleep(_SETTLE_DRAIN_SECONDS)
                self._drain_updates(session, text_chunks, thought_chunks)
                if batch:
                    return self._finish_tool_batch(messages, gen, batch, text_chunks, thought_chunks, session)
                return self._finish_prompt(messages, payload, text_chunks, thought_chunks, session)
            elif kind == "error":
                with self.lock:
                    if self.gen == gen:
                        self._retire_locked("error", recycle_conn=True)
                if isinstance(payload, ProviderError):
                    raise payload
                if isinstance(payload, AcpError):
                    raise ProviderError(str(payload)) from payload
                raise ProviderError(f"Junie ACP error: {payload}") from payload

    def _finish_tool_batch(
        self,
        messages: list[dict[str, Any]],
        gen: int,
        batch: list[ParkedCall],
        text_chunks: list[str],
        thought_chunks: list[str],
        session: AcpSession | None,
    ) -> dict[str, Any]:
        handed_ids = tuple(c.id for c in batch)
        with self.lock:
            if self.gen != gen:
                raise CancelledByUser("request superseded")
            self.handed = list(batch)
            self.view = view_after(messages, handed_out=handed_ids, live=True, prefix_drifted=self.view.prefix_drifted)
            for c in batch:
                self.guard.add((c.name, canonical_args(c.arguments)))
        text = "".join(text_chunks)
        reasoning = "".join(thought_chunks)
        usage_ns, obs = build_completion_usage(
            prompt_text=self._last_prompt_text,
            completion_text=text,
            last_usage_update=session.last_usage_update() if session is not None else None,
            result_usage=None,
        )
        return {
            "text": text,
            "reasoning": reasoning,
            "tool_calls": batch,
            "finish_reason": "tool_calls",
            "usage": usage_ns,
            "usage_observation": obs,
        }

    def _finish_prompt(
        self,
        messages: list[dict[str, Any]],
        prompt_result: PromptResult,
        text_chunks: list[str],
        thought_chunks: list[str],
        session: AcpSession | None,
    ) -> dict[str, Any]:
        text = "".join(text_chunks)
        reasoning = "".join(thought_chunks)
        result_usage = parse_result_usage(prompt_result.result)
        last_update = session.last_usage_update() if session is not None else None
        usage_ns, obs = build_completion_usage(
            prompt_text=self._last_prompt_text,
            completion_text=text,
            last_usage_update=last_update,
            result_usage=result_usage,
        )
        saw_foreign = False
        with self.lock:
            self.handed = []
            self.guard.clear()
            saw_foreign = bool(self.gate and self.gate.saw_foreign_tool)
            new_view = view_after(messages, handed_out=(), live=False, prefix_drifted=self.view.prefix_drifted)
            self.view = new_view
            self.last_used = time.monotonic()
            can_persist = (
                prompt_result.finish_reason == "stop"
                and not saw_foreign
                and not new_view.prefix_drifted
                and self._disk_resume_eligible()
                and session is not None
            )
            if can_persist and session is not None:
                _resume_store.save_checkpoint(
                    self._resume_store_path,
                    self.key,
                    scope=self._resume_scope,
                    session_id=session.session_id,
                    tools_digest=self.tools_digest,
                    server_name=self.server_name,
                    prefix_fp=new_view.prefix_fp,
                    consumed=new_view.consumed,
                    model=self.model,
                    effort=self.effort,
                    prefix_drifted=False,
                )
                self._ckpt_persisted = True
        return {
            "text": text,
            "reasoning": reasoning,
            "tool_calls": [],
            "finish_reason": prompt_result.finish_reason,
            "usage": usage_ns,
            "usage_observation": obs,
        }


class Registry:
    """Process-wide pool of warm Junie ACP ``Conversation`` instances."""

    def __init__(
        self,
        command: str,
        base_args: Sequence[str],
        *,
        resume_store_path: Path | None = None,
        resume_scope: str = "",
        source_env: Mapping[str, str] | None = None,
    ) -> None:
        self._command = command
        self._base_args = tuple(base_args)
        self._resume_store_path = resume_store_path
        self._resume_scope = resume_scope
        self._source_env = dict(source_env) if source_env is not None else None
        self._lock = threading.Lock()
        self._conversations: dict[str, Conversation] = {}

    def get(
        self,
        key: str,
        *,
        base_env: Mapping[str, str] | None = None,
        source_env: Mapping[str, str] | None = None,
    ) -> Conversation:
        self.reap()
        if not key:
            return Conversation(
                "",
                self._command,
                self._base_args,
                base_env=base_env,
                source_env=source_env or self._source_env,
                stateless=True,
            )
        with self._lock:
            conv = self._conversations.get(key)
            if conv is None or conv.closed:
                conv = Conversation(
                    key,
                    self._command,
                    self._base_args,
                    base_env=base_env,
                    source_env=source_env or self._source_env,
                    resume_store_path=self._resume_store_path,
                    resume_scope=self._resume_scope,
                )
                self._conversations[key] = conv
            else:
                conv.update_env(base_env=base_env, source_env=source_env)
            return conv

    def guest(
        self,
        *,
        base_env: Mapping[str, str] | None = None,
        source_env: Mapping[str, str] | None = None,
    ) -> Conversation:
        return Conversation(
            "",
            self._command,
            self._base_args,
            base_env=base_env,
            source_env=source_env or self._source_env,
            stateless=True,
        )

    def reap(self) -> None:
        max_idle = _plugin_config.resolve_int(
            "max_idle_warm",
            "HERMES_JUNIE_ACP_PARKED_MAX_IDLE_WARM",
            4,
            minimum=0,
            source_env=self._source_env,
        )
        idle_ttl = _plugin_config.resolve_float(
            "idle_ttl_seconds",
            "HERMES_JUNIE_ACP_PARKED_IDLE_TTL_SECONDS",
            1800.0,
            minimum=0.0,
            source_env=self._source_env,
        )
        now = time.monotonic()
        evict: list[Conversation] = []
        with self._lock:
            idle: list[tuple[float, str, Conversation]] = []
            for k, conv in list(self._conversations.items()):
                if conv.closed:
                    self._conversations.pop(k, None)
                    continue
                if conv.view.live:
                    continue
                age = now - conv.last_used
                if idle_ttl == 0 or age >= idle_ttl:
                    evict.append(self._conversations.pop(k))
                else:
                    idle.append((conv.last_used, k, conv))
            if len(idle) > max_idle:
                idle.sort(key=lambda item: item[0])
                for _, k, _conv in idle[: len(idle) - max_idle]:
                    evict.append(self._conversations.pop(k))
        for conv in evict:
            conv.close()

    def close_all(self) -> None:
        with self._lock:
            convs = list(self._conversations.values())
            self._conversations.clear()
        for conv in convs:
            conv.close()


def scope_digest(command: str, args: Sequence[str], home: str = "") -> str:
    blob = f"{home}\0{command}\0{json.dumps(list(args))}".encode()
    return hashlib.sha256(blob).hexdigest()[:24]
