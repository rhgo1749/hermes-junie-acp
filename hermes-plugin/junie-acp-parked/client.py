"""OpenAI-client-compatible facade for JetBrains Junie ACP (Parked-MCP engine)."""

from __future__ import annotations

import atexit
import json
import os
import shlex
import threading
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from . import plugin_config as _plugin_config
from . import resume_store as _resume_store
from ._hermes_seam import (
    _DualModeCompletionCreate,
    _conversation_affinity,
    completion_to_stream_chunks,
)
from .acp_connection import build_subprocess_env
from .conversation import Conversation, Registry, scope_digest

ACP_MARKER_BASE_URL = "acp://junie-parked"
EFFORT_ENV = "HERMES_JUNIE_ACP_PARKED_EFFORT"
_EFFORT_VALUES = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})

_registries: dict[tuple[str, str, tuple[str, ...]], Registry] = {}
_registries_lock = threading.Lock()


def resolve_command(source_env: Mapping[str, str] | None = None, pinned: str | None = None) -> str:
    env = source_env if source_env is not None else os.environ
    for var in ("HERMES_JUNIE_ACP_PARKED_COMMAND", "JUNIE_CLI_PATH"):
        val = str(env.get(var, "") or "").strip()
        if val:
            return val
    cfg = _plugin_config.get_setting("command")
    if isinstance(cfg, str) and cfg.strip():
        return cfg.strip()
    return str(pinned or "junie").strip() or "junie"


def resolve_args(source_env: Mapping[str, str] | None = None, pinned: Sequence[str] = ()) -> list[str]:
    env = source_env if source_env is not None else os.environ
    raw = str(env.get("HERMES_JUNIE_ACP_PARKED_ARGS", "") or "").strip()
    if raw:
        return shlex.split(raw)
    if pinned:
        return list(pinned)
    return ["--acp=true", "--skip-update-check"]


def resolve_effort(reasoning_effort: Any, source_env: Mapping[str, str] | None = None) -> str | None:
    env = source_env if source_env is not None else os.environ
    override = str(env.get(EFFORT_ENV, "") or "").strip().lower()
    if override and override != "auto":
        return override if override in _EFFORT_VALUES else None
    cfg = _plugin_config.get_setting("thinking_level")
    if isinstance(cfg, str):
        norm = cfg.strip().lower()
        if norm and norm != "auto" and norm in _EFFORT_VALUES:
            return norm
    req = str(reasoning_effort or "").strip().lower()
    if req in _EFFORT_VALUES:
        return req
    return None


def _get_registry(
    command: str,
    args: Sequence[str],
    *,
    owner_home: str = "",
    source_env: Mapping[str, str] | None = None,
) -> Registry:
    key = (owner_home, command, tuple(args))
    with _registries_lock:
        reg = _registries.get(key)
        if reg is None:
            store_path = _resume_store.default_store_path(owner_home=owner_home, source_env=source_env)
            reg = Registry(
                command,
                args,
                resume_store_path=store_path,
                resume_scope=scope_digest(command, args, owner_home),
                source_env=source_env,
            )
            _registries[key] = reg
        return reg


@atexit.register
def _shutdown_all() -> None:
    with _registries_lock:
        regs = list(_registries.values())
        _registries.clear()
    for reg in regs:
        reg.close_all()


def _to_completion(result: dict[str, Any], model: str) -> SimpleNamespace:
    tool_calls = [
        SimpleNamespace(
            id=c.id,
            type="function",
            function=SimpleNamespace(name=c.name, arguments=json.dumps(c.arguments, ensure_ascii=False)),
        )
        for c in result["tool_calls"]
    ] or None
    reasoning = result.get("reasoning") or None
    message = SimpleNamespace(
        content=result.get("text") or "",
        tool_calls=tool_calls,
        reasoning=reasoning,
        reasoning_content=reasoning,
        reasoning_details=None,
    )
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=result["finish_reason"])],
        usage=result.get("usage"),
        model=model,
    )
    completion.junie_usage = result.get("usage_observation")
    return completion


class JunieParkedClient:
    """OpenAI-compatible facade driving Junie ACP with Parked-MCP tool ownership."""

    SUPPORTS_HERMES_TOOL_CALLS = True
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        command: str | None = None,
        args: Sequence[str] | None = None,
        acp_command: str | None = None,
        acp_args: Sequence[str] | None = None,
        **_: Any,
    ) -> None:
        self.api_key = api_key or "junie-acp-parked"
        self.base_url = base_url or ACP_MARKER_BASE_URL
        self._pinned_command = acp_command or command
        self._pinned_args = tuple(acp_args if acp_args is not None else (args or ()))
        self._inflight: tuple[Conversation, threading.Event] | None = None
        self._inflight_lock = threading.Lock()
        self.is_closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_DualModeCompletionCreate(self)))

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        reasoning_effort: Any = None,
        **_: Any,
    ) -> Any:
        msgs = list(messages or [])
        command = resolve_command(pinned=self._pinned_command)
        args = resolve_args(pinned=self._pinned_args)
        child_env = build_subprocess_env()
        owner_home = str(os.environ.get("HERMES_HOME") or "")
        registry = _get_registry(command, args, owner_home=owner_home, source_env=os.environ)
        key = _conversation_affinity(msgs, os.getcwd())
        conv = registry.get(key, base_env=child_env, source_env=os.environ)
        token = threading.Event()
        effort = resolve_effort(reasoning_effort, os.environ)
        with self._inflight_lock:
            self._inflight = (conv, token)
        try:
            result = conv.run(msgs, tools, model, token, effort)
            if result.get("guest"):
                guest = registry.guest(base_env=child_env, source_env=os.environ)
                with self._inflight_lock:
                    self._inflight = (guest, token)
                try:
                    result = guest.run(msgs, tools, model, token, effort)
                finally:
                    guest.close()
        finally:
            with self._inflight_lock:
                self._inflight = None
            if conv.stateless:
                conv.close()
        completion = _to_completion(result, model or "junie-acp-parked")
        return completion_to_stream_chunks(completion) if stream else completion

    def cancel(self) -> None:
        with self._inflight_lock:
            inflight = self._inflight
        if inflight is not None:
            conv, token = inflight
            conv.cancel(token)

    def close(self) -> None:
        self.is_closed = True
