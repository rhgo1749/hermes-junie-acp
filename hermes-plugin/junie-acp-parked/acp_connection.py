"""One Junie ACP child process spoken to over NDJSON JSON-RPC 2.0 on stdio.

Security posture:
  * Child environment routes through Hermes' ``served_profile_child_env`` /
    ``hermes_subprocess_env`` policy (strips Tier-1 secrets while keeping
    Junie/BYOK credentials and ``HOME``).
  * Stderr is drained into a bounded ring buffer and redacted before surfacing.
  * Request params (``session/new`` and ``session/resume`` carry the MCP bearer
    token) are never logged.
  * Teardown uses ``process_teardown.terminate_process_tree`` so child/JVM
    descendants are reaped cleanly on POSIX and Windows.
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from . import process_teardown as _process_teardown

log = logging.getLogger(__name__)

CANCELLED_OUTCOME: dict[str, Any] = {"outcome": {"outcome": "cancelled"}}
INITIALIZE_PARAMS: dict[str, Any] = {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
    "clientInfo": {
        "name": "hermes-junie-acp-parked",
        "title": "Hermes Junie ACP (Parked-MCP)",
        "version": "0.1.0",
    },
}

_STDERR_KEEP_LINES = 120
_STDERR_LINE_CHARS = 2048
_CLOSE_STDIN_LOCK_TIMEOUT = 0.5
_REQUEST_POLL_INTERVAL = 0.1
_SECRET_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._~+/=-]+|--auth[=\s]+\S+|sk-[A-Za-z0-9_-]{8,}|perm_[A-Za-z0-9_-]{8,})",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(
    r"(\b401\b|\b403\b|unauthenticated|unauthorized|invalid[_ -]?token|login required|not authenticated|auth.*failed)",
    re.IGNORECASE,
)
_RATE_RE = re.compile(
    r"(\b429\b|rate[_ -]?limit|too many requests|quota.*exceeded|resource[_ -]?exhausted)",
    re.IGNORECASE,
)
_SAFE_ENV_KEYS = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE",
    "TMPDIR", "TEMP", "TMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME",
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
    "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "HTTPS_PROXY", "HTTP_PROXY",
    "NO_PROXY", "https_proxy", "http_proxy", "no_proxy", "JAVA_HOME", "JAVA_OPTS",
    "JUNIE_API_KEY", "JUNIE_CLI_PATH", "JUNIE_DATA",
})

PermissionHandler = Callable[[dict[str, Any]], dict[str, Any] | None]


class AcpError(RuntimeError):
    """Base class for Junie ACP transport errors."""


class AcpProcessExit(AcpError):
    """The Junie ACP child exited unexpectedly."""

    def __init__(self, message: str, *, exit_status: int | None = None, retry_class: str | None = None) -> None:
        super().__init__(message)
        self.exit_status = exit_status
        self.retry_class = retry_class


class AcpRpcError(AcpError):
    """A JSON-RPC error returned by Junie."""

    def __init__(self, code: Any, message: str) -> None:
        super().__init__(f"ACP error {code}: {message}")
        self.code = code
        self.rpc_message = message


def _redact(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _classify_stderr(lines: Sequence[str]) -> str | None:
    joined = "\n".join(lines[-25:])
    if not joined:
        return None
    if _RATE_RE.search(joined):
        return "rate_limit"
    if _AUTH_RE.search(joined):
        return "auth"
    return None


def _resolve_home_dir(source_env: Mapping[str, str]) -> str:
    home = str(source_env.get("HOME") or os.environ.get("HOME") or "").strip()
    if home:
        return home
    expanded = os.path.expanduser("~")
    if expanded and expanded != "~":
        return expanded
    return "/tmp"


def build_subprocess_env(source_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Build a safe environment for the Junie CLI subprocess."""
    env: dict[str, str] | None = None
    try:
        from tools.environments.local import hermes_subprocess_env

        local_mod = sys.modules.get("tools.environments.local")
        served_fn = getattr(local_mod, "served_profile_child_env", None) if local_mod is not None else None
        fn = served_fn if callable(served_fn) else hermes_subprocess_env
        env = dict(fn(inherit_credentials=True))
    except ImportError:
        env = None
    except Exception:
        # Preserve fail-closed posture inside Hermes if the policy hook itself breaks.
        if "tools" in sys.modules or "providers" in sys.modules:
            raise
        env = None

    if env is None:
        base = source_env if source_env is not None else os.environ
        env = {k: str(v) for k, v in base.items() if k in _SAFE_ENV_KEYS and v is not None}

    ref = source_env if source_env is not None else os.environ
    host_home = _resolve_home_dir(ref)
    env["HOME"] = host_home
    if token := str(ref.get("JUNIE_API_KEY") or "").strip():
        env["JUNIE_API_KEY"] = token
    if junie_data := str(ref.get("JUNIE_DATA") or "").strip():
        env["JUNIE_DATA"] = junie_data
    # Ensure non-interactive clean output without update prompts.
    env.setdefault("NO_COLOR", "1")
    with contextlib.suppress(Exception):
        from hermes_constants import apply_subprocess_home_env

        apply_subprocess_home_env(env)
    if not str(env.get("JUNIE_DATA") or "").strip():
        child_home = str(env.get("HOME") or "").strip()
        if child_home and host_home and child_home != host_home:
            child_data = os.path.join(child_home, ".local", "share", "junie")
            host_data = os.path.join(host_home, ".local", "share", "junie")
            if not os.path.isdir(child_data) and os.path.isdir(host_data):
                env["JUNIE_DATA"] = host_data
    return env


class _Pending:
    __slots__ = ("error", "event", "on_response", "result")

    def __init__(self, on_response: Callable[[], None] | None = None) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Exception | None = None
        self.on_response = on_response


class AcpConnection:
    """Thread-safe NDJSON JSON-RPC 2.0 client over stdio to ``junie --acp=true``."""

    def __init__(
        self,
        command: str,
        args: Sequence[str],
        cwd: str,
        *,
        base_env: Mapping[str, str] | None = None,
        client_info: Mapping[str, str] | None = None,
        client_capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        self._argv = [command, *args]
        self._cwd = cwd
        self._base_env = dict(base_env) if base_env is not None else None
        self._client_info = dict(client_info) if client_info is not None else dict(INITIALIZE_PARAMS["clientInfo"])
        self._client_caps = (
            dict(client_capabilities)
            if client_capabilities is not None
            else dict(INITIALIZE_PARAMS["clientCapabilities"])
        )
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.RLock()
        self._dispatch_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._pending: dict[int, _Pending] = {}
        self._sessions: dict[str, tuple[Callable[[dict[str, Any]], None], PermissionHandler]] = {}
        self._pending_perms: dict[str, list[Any]] = {}
        self._stderr: collections.deque[str] = collections.deque(maxlen=_STDERR_KEEP_LINES)
        self._exit_error: AcpProcessExit | None = None
        self._exited = threading.Event()
        self._close_requested = threading.Event()
        self._teardown_lock = threading.Lock()
        self._teardown_done = False
        self._threads: list[threading.Thread] = []

        self.cwd = cwd
        self.agent_info: dict[str, Any] = {}
        self.agent_capabilities: dict[str, Any] = {}
        self.supports_images = False
        self.supports_load_session = False
        self.supports_session_resume = False
        self.supports_session_close = False
        self.supports_http_mcp = False

    def start(self) -> None:
        env = dict(self._base_env) if self._base_env is not None else build_subprocess_env()
        popen_kwargs: dict[str, Any] = {
            "cwd": self._cwd,
            "env": env,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "start_new_session": os.name != "nt",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(self._argv, **popen_kwargs)
        except FileNotFoundError as exc:
            raise AcpError(
                f"Could not start Junie ACP command '{self._argv[0]}'. "
                "Install the JetBrains Junie CLI or set HERMES_JUNIE_ACP_PARKED_COMMAND / JUNIE_CLI_PATH."
            ) from exc
        self._proc = proc
        t_out = threading.Thread(target=self._read_stdout, args=(proc,), name="junie-acp-stdout", daemon=True)
        t_err = threading.Thread(target=self._read_stderr, args=(proc,), name="junie-acp-stderr", daemon=True)
        self._threads = [t_out, t_err]
        t_out.start()
        t_err.start()

    def alive(self) -> bool:
        proc = self._proc
        return proc is not None and not self._exited.is_set() and proc.poll() is None

    def initialize(self, timeout: float = 90.0) -> dict[str, Any]:
        params = {
            "protocolVersion": 1,
            "clientCapabilities": self._client_caps,
            "clientInfo": self._client_info,
        }
        result = self.request("initialize", params, timeout=timeout)
        res = result if isinstance(result, dict) else {}
        caps = res.get("agentCapabilities") if isinstance(res.get("agentCapabilities"), dict) else {}
        self.agent_info = res.get("agentInfo") if isinstance(res.get("agentInfo"), dict) else {}
        self.agent_capabilities = caps
        prompt_caps = caps.get("promptCapabilities") if isinstance(caps.get("promptCapabilities"), dict) else {}
        mcp_caps = caps.get("mcpCapabilities") if isinstance(caps.get("mcpCapabilities"), dict) else {}
        sess_caps = caps.get("sessionCapabilities") if isinstance(caps.get("sessionCapabilities"), dict) else {}
        self.supports_images = bool(prompt_caps.get("image"))
        self.supports_load_session = bool(caps.get("loadSession"))
        self.supports_session_resume = isinstance(sess_caps.get("resume"), dict)
        self.supports_session_close = isinstance(sess_caps.get("close"), dict)
        self.supports_http_mcp = bool(mcp_caps.get("http"))
        return res

    def attach_session(
        self,
        session_id: str,
        on_update: Callable[[dict[str, Any]], None],
        on_permission: PermissionHandler,
    ) -> None:
        with self._lock:
            self._sessions[session_id] = (on_update, on_permission)

    def detach_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            pending = self._pending_perms.pop(session_id, [])
        for req_id in pending:
            self._send_result(req_id, CANCELLED_OUTCOME)

    def request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = 60.0,
        on_response: Callable[[], None] | None = None,
    ) -> Any:
        if self._exited.is_set() or self._proc is None:
            raise self._exit_error or AcpProcessExit("Junie ACP process is not running")
        req_id = next(self._ids)
        waiter = _Pending(on_response=on_response)
        with self._lock:
            self._pending[req_id] = waiter
        try:
            self._write_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        except BaseException:
            with self._lock:
                self._pending.pop(req_id, None)
            raise
        deadline = None if timeout is None else (time.monotonic() + max(0.1, float(timeout)))
        while True:
            remaining = _REQUEST_POLL_INTERVAL if deadline is None else min(_REQUEST_POLL_INTERVAL, deadline - time.monotonic())
            if deadline is not None and remaining <= 0:
                with self._lock:
                    self._pending.pop(req_id, None)
                raise TimeoutError(f"ACP request '{method}' timed out after {timeout}s")
            if waiter.event.wait(timeout=max(0.01, remaining)):
                if waiter.error is not None:
                    raise waiter.error
                return waiter.result

    def notify(self, method: str, params: dict[str, Any]) -> None:
        if self._exited.is_set() or self._proc is None:
            return
        with contextlib.suppress(OSError, AcpError):
            self._write_json({"jsonrpc": "2.0", "method": method, "params": params})

    def cancel_session(self, session_id: str) -> None:
        with self._lock:
            pending = self._pending_perms.pop(session_id, [])
        for req_id in pending:
            self._send_result(req_id, CANCELLED_OUTCOME)
        self.notify("session/cancel", {"sessionId": session_id})

    def close_session(self, session_id: str) -> None:
        self.detach_session(session_id)
        if not self.supports_session_close or not self.alive():
            return
        with contextlib.suppress(Exception):
            self.request("session/close", {"sessionId": session_id}, timeout=5.0)

    def stderr_tail(self, limit: int = 20) -> list[str]:
        with self._lock:
            return list(self._stderr)[-limit:]

    def close(self) -> None:
        with self._teardown_lock:
            if self._teardown_done:
                return
            self._teardown_done = True
        self._close_requested.set()
        proc = self._proc
        with self._lock:
            sessions = list(self._sessions.keys())
            self._sessions.clear()
            pending_perms = [rid for rids in self._pending_perms.values() for rid in rids]
            self._pending_perms.clear()
        for req_id in pending_perms:
            with contextlib.suppress(Exception):
                self._send_result(req_id, CANCELLED_OUTCOME)
        for sid in sessions:
            with contextlib.suppress(Exception):
                self.notify("session/cancel", {"sessionId": sid})
        graceful = False
        if self._write_lock.acquire(timeout=_CLOSE_STDIN_LOCK_TIMEOUT):
            try:
                if proc is not None and proc.stdin is not None:
                    with contextlib.suppress(OSError):
                        proc.stdin.close()
                    graceful = True
            finally:
                self._write_lock.release()
        if proc is not None:
            with contextlib.suppress(Exception):
                _process_teardown.terminate_process_tree(proc, graceful_stdin=graceful)
        self._fail_pending(AcpProcessExit("Junie ACP connection closed"))
        self._exited.set()
        for t in self._threads:
            t.join(timeout=1.0)
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()

    # -- internal I/O ----------------------------------------------------------

    def _write_json(self, obj: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise AcpProcessExit("Junie ACP stdin is closed")
        raw = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(raw)
                proc.stdin.flush()
            except OSError as exc:
                raise AcpProcessExit(f"Junie ACP stdin write failed: {exc}") from exc

    def _send_result(self, req_id: Any, result: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            self._write_json({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _send_error(self, req_id: Any, code: int, message: str) -> None:
        with contextlib.suppress(Exception):
            self._write_json({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})

    def _fail_pending(self, error: AcpProcessExit) -> None:
        with self._lock:
            self._exit_error = self._exit_error or error
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.error = waiter.error or error
            waiter.event.set()

    def _read_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if not line:
                    continue
                safe = _redact(line[:_STDERR_LINE_CHARS])
                with self._lock:
                    self._stderr.append(safe)
        except Exception:
            return

    def _read_stdout(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                self._handle_message(msg)
        except Exception:
            pass
        finally:
            status = proc.poll()
            tail = self.stderr_tail(15)
            retry_class = _classify_stderr(tail)
            summary = f"Junie ACP process exited (status={status})"
            if retry_class:
                summary += f" [{retry_class}]"
            if tail and not self._close_requested.is_set():
                summary += ": " + " | ".join(tail[-5:])
            self._exited.set()
            self._fail_pending(AcpProcessExit(summary, exit_status=status, retry_class=retry_class))

    def _handle_message(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        if method is None and req_id is not None:
            with self._lock:
                waiter = self._pending.pop(req_id, None)
            if waiter is None:
                return
            if waiter.on_response is not None:
                with contextlib.suppress(Exception):
                    waiter.on_response()
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                if isinstance(err, dict):
                    waiter.error = AcpRpcError(err.get("code"), str(err.get("message") or "RPC error"))
                else:
                    waiter.error = AcpRpcError(-32000, str(err))
            else:
                waiter.result = msg.get("result")
            waiter.event.set()
            return

        if method == "session/update":
            params = msg.get("params")
            if not isinstance(params, dict):
                return
            sid = str(params.get("sessionId") or "")
            update = params.get("update")
            if not sid or not isinstance(update, dict):
                return
            with self._lock:
                entry = self._sessions.get(sid)
            if entry is not None:
                on_update = entry[0]
                with self._dispatch_lock:
                    try:
                        on_update(update)
                    except Exception:
                        log.exception("junie-acp-parked: session/update handler failed")
            return

        if method == "session/request_permission" and req_id is not None:
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            sid = str(params.get("sessionId") or "")
            with self._lock:
                entry = self._sessions.get(sid)
            if entry is None:
                self._send_result(req_id, CANCELLED_OUTCOME)
                return
            on_permission = entry[1]
            try:
                outcome = on_permission(params)
            except Exception:
                log.exception("junie-acp-parked: permission handler failed")
                outcome = None
            if outcome is None:
                with self._lock:
                    self._pending_perms.setdefault(sid, []).append(req_id)
                return
            self._send_result(req_id, outcome)
            return

        if method is not None and req_id is not None:
            # No fs/terminal client capabilities are advertised.
            self._send_error(req_id, -32601, f"Unsupported client method: {method}")
