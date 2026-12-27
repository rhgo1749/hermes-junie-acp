"""JetBrains Junie ACP (Parked-MCP) provider plugin for Hermes Agent."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from . import plugin_config as _plugin_config

logger = logging.getLogger(__name__)

_MODELS_CACHE_LOCK = threading.Lock()
_MODELS_CACHE: dict[tuple[str, tuple[str, ...]], tuple[float, list[dict[str, Any]]]] = {}


def _discovery_ttl() -> float:
    return _plugin_config.resolve_float(
        "discovery_ttl_seconds",
        "HERMES_JUNIE_ACP_PARKED_DISCOVERY_TTL_SECONDS",
        600.0,
        minimum=0.0,
        maximum_clamp=86400.0,
    )


def _discover_junie_models(command: str, args: tuple[str, ...], *, timeout: float = 60.0) -> list[dict[str, Any]] | None:
    cache_key = (command, args)
    with _MODELS_CACHE_LOCK:
        cached = _MODELS_CACHE.get(cache_key)
        if cached is not None and time.monotonic() < cached[0]:
            return list(cached[1])
    try:
        from .acp_connection import AcpConnection, build_subprocess_env
        from .session import extract_model_rows

        with tempfile.TemporaryDirectory(prefix="hermes-junie-discover-") as cwd:
            conn = AcpConnection(command, list(args), cwd, base_env=build_subprocess_env())
            conn.start()
            try:
                conn.initialize(timeout=timeout)
                sess = conn.request("session/new", {"cwd": conn.cwd, "mcpServers": []}, timeout=timeout)
                res = sess if isinstance(sess, dict) else {}
                sid = str(res.get("sessionId") or "").strip()
                if sid:
                    conn.close_session(sid)
            finally:
                conn.close()
        rows = extract_model_rows(res.get("configOptions"))
        if not rows:
            return None
        ttl = _discovery_ttl()
        if ttl > 0:
            with _MODELS_CACHE_LOCK:
                _MODELS_CACHE[cache_key] = (time.monotonic() + ttl, list(rows))
        return rows
    except Exception:
        logger.debug("junie-acp-parked: model discovery failed", exc_info=True)
        return None


class JunieParkedProfile(ProviderProfile):
    """JetBrains Junie CLI driven over ACP with Parked-MCP tool ownership."""

    def create_client(self, **client_kwargs: Any) -> Any:
        from .client import JunieParkedClient

        return JunieParkedClient(**client_kwargs)

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        from .client import resolve_args, resolve_command

        cmd = resolve_command(pinned=self.process_command)
        args = tuple(resolve_args(pinned=self.process_args))
        return _discover_junie_models(cmd, args)

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        rows = self.discover_models()
        if not rows:
            return None
        return [str(row["id"]) for row in rows if row.get("id")] or None

    def build_api_kwargs_extras(self, *, reasoning_config: dict | None = None, **_: Any) -> tuple[dict, dict]:
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "none"}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        return {}, ({"reasoning_effort": effort} if effort else {})


junie_acp_parked = JunieParkedProfile(
    name="junie-acp-parked",
    aliases=("junie-parked", "junie-mcp"),
    display_name="JetBrains Junie (ACP Parked-MCP)",
    description="JetBrains Junie CLI over ACP with Parked-MCP tool ownership, session reuse, and effort control",
    signup_url="https://junie.jetbrains.com/cli",
    api_mode="chat_completions",
    base_url="acp://junie-parked",
    auth_type="external_process",
    env_vars=(),
    supports_vision=True,
    process_command="junie",
    process_args=("--acp=true", "--skip-update-check"),
    process_command_env_vars=("HERMES_JUNIE_ACP_PARKED_COMMAND", "JUNIE_CLI_PATH"),
    process_args_env_var="HERMES_JUNIE_ACP_PARKED_ARGS",
    fallback_models=(),
)

register_provider(junie_acp_parked)
