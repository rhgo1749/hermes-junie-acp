"""Atomic 0600 JSON store for idle Junie ``session/resume`` checkpoints.

Stores ONLY hashed affinity keys, fingerprints, tool digests, model string,
timestamp, and the opaque native ``session_id`` — never prompt or reply text.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from . import plugin_config as _plugin_config

STORE_VERSION = 1
DEFAULT_TTL_SECONDS = 7 * 24 * 60 * 60
MAX_ENTRIES = 512
_LOCK = threading.RLock()


def default_store_path(owner_home: str = "", source_env: Mapping[str, str] | None = None) -> Path | None:
    env = source_env if source_env is not None else os.environ
    override = str(env.get("HERMES_JUNIE_ACP_PARKED_STATE_FILE", "") or "").strip()
    if override:
        return Path(override).expanduser()
    if owner_home:
        return Path(owner_home) / "cache" / "junie-acp-parked-sessions.json"
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "cache" / "junie-acp-parked-sessions.json"
    except Exception:
        return None


def disk_resume_enabled(source_env: Mapping[str, str] | None = None) -> bool:
    return _plugin_config.resolve_bool(
        "disk_resume",
        "HERMES_JUNIE_ACP_PARKED_DISK_RESUME",
        True,
        source_env=source_env,
    )


def resume_ttl_seconds(source_env: Mapping[str, str] | None = None) -> float:
    return _plugin_config.resolve_float(
        "resume_ttl_seconds",
        "HERMES_JUNIE_ACP_PARKED_RESUME_TTL_SECONDS",
        DEFAULT_TTL_SECONDS,
        minimum=0.0,
        source_env=source_env,
    )


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        with contextlib.suppress(OSError):
            os.chmod(lock_path, 0o600)
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows fallback
            fcntl = None
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return {"version": STORE_VERSION, "entries": {}}
    if not isinstance(data, dict) or data.get("version") != STORE_VERSION:
        return {"version": STORE_VERSION, "entries": {}}
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return {"version": STORE_VERSION, "entries": {}}
    return {"version": STORE_VERSION, "entries": dict(entries)}


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=True, sort_keys=True)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _entry_key(scope: str, conv_key: str) -> str:
    return f"{scope}|{conv_key}"


def load_checkpoint(
    path: Path | None,
    conv_key: str,
    *,
    expected_scope: str,
    ttl_seconds: float,
) -> dict[str, Any] | None:
    if path is None or not conv_key or ttl_seconds <= 0:
        return None
    with _LOCK:
        with _file_lock(path):
            data = _read(path)
    entry = data["entries"].get(_entry_key(expected_scope, conv_key))
    if not isinstance(entry, dict):
        return None
    saved_at = entry.get("saved_at")
    if not isinstance(saved_at, (int, float)) or time.time() - float(saved_at) > ttl_seconds:
        return None
    sid = str(entry.get("session_id") or "").strip()
    if not sid or entry.get("scope") != expected_scope:
        return None
    consumed = entry.get("consumed")
    if not isinstance(consumed, int) or isinstance(consumed, bool) or consumed <= 0:
        return None
    return dict(entry)


def save_checkpoint(
    path: Path | None,
    conv_key: str,
    *,
    scope: str,
    session_id: str,
    tools_digest: str,
    server_name: str,
    prefix_fp: str,
    consumed: int,
    model: str,
    effort: str,
    prefix_drifted: bool = False,
) -> None:
    if path is None or not conv_key or not session_id or consumed <= 0:
        return
    now = time.time()
    record = {
        "scope": scope,
        "session_id": session_id,
        "tools_digest": tools_digest,
        "server_name": server_name,
        "prefix_fp": prefix_fp,
        "consumed": int(consumed),
        "model": str(model or ""),
        "effort": str(effort or ""),
        "prefix_drifted": bool(prefix_drifted),
        "saved_at": now,
    }
    with _LOCK:
        with _file_lock(path):
            data = _read(path)
            entries = data["entries"]
            entries[_entry_key(scope, conv_key)] = record
            if len(entries) > MAX_ENTRIES:
                ordered = sorted(
                    entries.items(),
                    key=lambda kv: float(kv[1].get("saved_at", 0)) if isinstance(kv[1], dict) else 0.0,
                )
                for old_k, _ in ordered[: len(entries) - MAX_ENTRIES]:
                    entries.pop(old_k, None)
            _write(path, {"version": STORE_VERSION, "entries": entries})


def delete_checkpoint(path: Path | None, conv_key: str, *, scope: str) -> None:
    if path is None or not conv_key:
        return
    ekey = _entry_key(scope, conv_key)
    with _LOCK:
        with _file_lock(path):
            data = _read(path)
            if ekey in data["entries"]:
                del data["entries"][ekey]
                _write(path, data)
