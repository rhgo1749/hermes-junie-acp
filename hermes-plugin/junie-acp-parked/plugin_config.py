"""Read-only resolver for plugin settings in ``${HERMES_HOME}/config.yaml``.

Precedence (strict):
  1. Explicit function/constructor argument
  2. Non-empty ``HERMES_JUNIE_ACP_PARKED_*`` environment variable
  3. ``plugins.entries.<plugin-id>.settings.<key>`` in ``${HERMES_HOME}/config.yaml``
  4. Code default
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - minimal CI fallback
    yaml = None  # type: ignore[assignment]

CANONICAL_PLUGIN_IDS: tuple[str, ...] = (
    "junie-acp-parked",
    "model-providers/junie-acp-parked",
)

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "enabled"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", "disabled"})
_cache_lock = threading.Lock()
_config_cache: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}


def reset_cache() -> None:
    with _cache_lock:
        _config_cache.clear()


def _hermes_home() -> Path | None:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:
        raw = os.environ.get("HERMES_HOME", "").strip()
        if raw:
            return Path(os.path.expandvars(os.path.expanduser(raw)))
        return None


def _load_settings() -> dict[str, Any]:
    if yaml is None:
        return {}
    home = _hermes_home()
    if home is None:
        return {}
    cfg_path = home / "config.yaml"
    try:
        st = cfg_path.stat()
    except OSError:
        return {}
    stamp = (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
    key = str(cfg_path)
    with _cache_lock:
        cached = _config_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return dict(cached[1])
    try:
        doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    settings: dict[str, Any] = {}
    if isinstance(doc, dict):
        plugins = doc.get("plugins")
        entries = plugins.get("entries") if isinstance(plugins, dict) else None
        if isinstance(entries, dict):
            for pid in CANONICAL_PLUGIN_IDS:
                entry = entries.get(pid)
                raw = entry.get("settings") if isinstance(entry, dict) else None
                if isinstance(raw, dict):
                    settings = dict(raw)
                    break
    with _cache_lock:
        if len(_config_cache) >= 16:
            _config_cache.clear()
        _config_cache[key] = (stamp, dict(settings))
    return settings


def get_setting(key: str, default: Any = None) -> Any:
    return _load_settings().get(key, default)


def resolve_str(
    key: str,
    env_names: str | tuple[str, ...],
    default: str,
    *,
    choices: frozenset[str] | None = None,
    source_env: Mapping[str, str] | None = None,
) -> str:
    env = source_env if source_env is not None else os.environ
    names = (env_names,) if isinstance(env_names, str) else env_names
    for name in names:
        raw = str(env.get(name, "") or "").strip()
        if raw:
            norm = raw.lower() if choices is not None else raw
            if choices is None or norm in choices:
                return norm
    cfg = get_setting(key)
    if isinstance(cfg, str) and cfg.strip():
        norm = cfg.strip().lower() if choices is not None else cfg.strip()
        if choices is None or norm in choices:
            return norm
    return default


def resolve_bool(
    key: str,
    env_name: str,
    default: bool,
    *,
    source_env: Mapping[str, str] | None = None,
) -> bool:
    env = source_env if source_env is not None else os.environ
    raw = str(env.get(env_name, "") or "").strip().lower()
    if raw in _TRUE_TOKENS:
        return True
    if raw in _FALSE_TOKENS:
        return False
    cfg = get_setting(key)
    if isinstance(cfg, bool):
        return cfg
    if isinstance(cfg, str):
        norm = cfg.strip().lower()
        if norm in _TRUE_TOKENS:
            return True
        if norm in _FALSE_TOKENS:
            return False
    return default


def resolve_int(
    key: str,
    env_name: str,
    default: int,
    *,
    minimum: int = 0,
    maximum: int | None = None,
    source_env: Mapping[str, str] | None = None,
) -> int:
    env = source_env if source_env is not None else os.environ
    raw = env.get(env_name)
    candidate: Any = raw if (raw is not None and str(raw).strip() != "") else get_setting(key)
    if candidate is None or isinstance(candidate, bool):
        return default
    try:
        value = int(candidate)
    except (TypeError, ValueError):
        return default
    if value < minimum:
        return minimum
    if maximum is not None and value > maximum:
        return maximum
    return value


def resolve_float(
    key: str,
    env_name: str,
    default: float,
    *,
    minimum: float = 0.0,
    maximum_clamp: float | None = None,
    source_env: Mapping[str, str] | None = None,
) -> float:
    env = source_env if source_env is not None else os.environ
    raw = env.get(env_name)
    candidate: Any = raw if (raw is not None and str(raw).strip() != "") else get_setting(key)
    if candidate is None or isinstance(candidate, bool):
        return default
    try:
        value = float(candidate)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value < minimum:
        return default
    if maximum_clamp is not None and value > maximum_clamp:
        return maximum_clamp
    return value
