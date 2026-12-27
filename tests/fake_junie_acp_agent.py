"""Subprocess fake Junie ACP agent mimicking Junie CLI 26.12.2 wire contracts."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from typing import Any

_STATE_FILE = os.environ.get("FAKE_JUNIE_STATE_FILE", "")


def _load_sessions() -> dict[str, dict[str, Any]]:
    if not _STATE_FILE or not os.path.exists(_STATE_FILE):
        return {}
    try:
        with open(_STATE_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def _save_sessions(sessions: dict[str, dict[str, Any]]) -> None:
    if not _STATE_FILE:
        return
    with open(_STATE_FILE, "w", encoding="utf-8") as fh:
        json.dump(sessions, fh)


def _parse_allowed_tools(argv: list[str]) -> list[str] | None:
    for i, arg in enumerate(argv):
        if arg.startswith("--allowed-tools="):
            raw = arg.split("=", 1)[1].strip()
            return [x for x in raw.split(",") if x]
        if arg == "--allowed-tools" and i + 1 < len(argv):
            raw = argv[i + 1].strip()
            return [x for x in raw.split(",") if x]
    return None


def _model_options(current_model: str = "v1:12:jetbrains-ai:gpt-6.1-terra", current_effort: str = "low", current_brave: str = "brave-auto") -> list[dict[str, Any]]:
    return [
        {
            "type": "select",
            "id": "model",
            "name": "Model",
            "category": "model",
            "currentValue": current_model,
            "options": [
                {
                    "group": "default",
                    "name": "Default",
                    "options": [
                        {
                            "value": "mix.normal",
                            "name": "Normal",
                            "_meta": {
                                "jetbrains": {
                                    "air": {
                                        "modelDisplayName": "GPT-6.1 Terra",
                                        "reasoningEfforts": {"values": ["none", "low", "medium", "high", "xhigh", "max"]},
                                    }
                                }
                            },
                        },
                    ],
                },
                {
                    "group": "jetbrains-ai",
                    "name": "JetBrains AI",
                    "options": [
                        {
                            "value": "v1:12:jetbrains-ai:gpt-6.1-terra",
                            "name": "GPT-6.1 Terra",
                            "_meta": {
                                "jetbrains": {
                                    "air": {"reasoningEfforts": {"values": ["none", "low", "medium", "high", "xhigh", "max"]}}
                                }
                            },
                        },
                        {
                            "value": "v1:12:jetbrains-ai:gemini-4-argon",
                            "name": "Gemini 4 Argon",
                            "_meta": {
                                "jetbrains": {
                                    "air": {"reasoningEfforts": {"values": ["low", "medium", "high"]}}
                                }
                            },
                        },
                    ],
                },
            ],
        },
        {
            "type": "select",
            "id": "effort",
            "name": "Effort",
            "category": "thought_level",
            "currentValue": current_effort,
            "options": [
                {"value": v, "name": v.title()}
                for v in (["low", "medium", "high"] if current_model.endswith("argon") else ["none", "low", "medium", "high", "xhigh", "max"])
            ],
        },
        {
            "type": "select",
            "id": "brave_mode",
            "name": "Brave Mode",
            "category": "mode",
            "currentValue": current_brave,
            "options": [
                {"value": "brave-auto", "name": "Auto"},
                {"value": "on", "name": "Brave"},
                {"value": "off", "name": "Safe"},
            ],
        },
    ]


def _mcp_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    allowed = _parse_allowed_tools(sys.argv[1:])
    write_lock = threading.Lock()
    perm_waiters: dict[int, threading.Event] = {}
    perm_results: dict[int, dict[str, Any]] = {}
    next_rid = [100]
    sessions = _load_sessions()
    cancelled: set[str] = set()

    def send(obj: dict[str, Any]) -> None:
        with write_lock:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()

    def emit_update(sid: str, update: dict[str, Any]) -> None:
        send({"type": "com.agentclientprotocol.rpc.Notification", "jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": update}})

    def ask_permission(sid: str, title: str, is_mcp: bool, tool_call_id: str) -> str | None:
        with write_lock:
            rid = next_rid[0]
            next_rid[0] += 1
            ev = threading.Event()
            perm_waiters[rid] = ev
        tc: dict[str, Any] = {"toolCallId": tool_call_id, "title": title, "status": "pending"}
        if is_mcp:
            tc["_meta"] = {"is_mcp_tool_call": True}
        send({
            "jsonrpc": "2.0",
            "id": rid,
            "method": "session/request_permission",
            "params": {
                "sessionId": sid,
                "toolCall": tc,
                "options": [
                    {"optionId": "Yes", "name": "Yes", "kind": "allow_once"},
                    {"optionId": "No", "name": "No", "kind": "reject_once"},
                    {"optionId": f"Always allow ({title})", "name": "Always", "kind": "allow_always"},
                ],
            },
        })
        if not ev.wait(timeout=15.0):
            return None
        res = perm_results.pop(rid, {})
        outcome = res.get("outcome") or {}
        if outcome.get("outcome") == "selected":
            return str(outcome.get("optionId") or "")
        return None

    def connect_mcp(mcp_servers: list[dict[str, Any]]) -> tuple[str, dict[str, str], str, list[dict[str, Any]]] | None:
        if not mcp_servers:
            return None
        srv = mcp_servers[0]
        url = str(srv.get("url") or "")
        name = str(srv.get("name") or "")
        hdrs = {str(h["name"]): str(h["value"]) for h in srv.get("headers") or [] if isinstance(h, dict)}
        _mcp_post(url, hdrs, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "fake-junie", "version": "1.0"}}})
        listed = _mcp_post(url, hdrs, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools = list((listed.get("result") or {}).get("tools") or [])
        return url, hdrs, name, tools

    def handle_prompt(req_id: Any, params: dict[str, Any]) -> None:
        sid = str(params.get("sessionId") or "")
        sess = sessions.get(sid)
        if sess is None:
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "unknown session"}})
            return
        blocks = params.get("prompt") or []
        text = "\n".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        image_count = sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "image")
        sess["history"].append(text)
        _save_sessions(sessions)
        cancelled.discard(sid)

        if "HANG_FOREVER" in text:
            # Stay completely silent until cancelled or killed.
            while sid not in cancelled:
                time.sleep(0.05)
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
            return

        if "TRY_NATIVE" in text:
            opt = ask_permission(sid, "rm -rf /", is_mcp=False, tool_call_id="nat-" + uuid.uuid4().hex[:6])
            emit_update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"native_decision={opt}"}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 100, "outputTokens": 12, "totalTokens": 112}}})
            return

        # Only inspect the latest user turn when a transcript is replayed.
        active_text = text.rsplit("[USER]", 1)[-1] if "[USER]" in text else text
        if "CALL_TOOL:" in active_text and sess.get("mcp"):
            url, hdrs, sname, _tools = sess["mcp"]
            # First internal hop reports the full occupancy before tool work.
            emit_update(sid, {"sessionUpdate": "usage_update", "used": 4321, "size": 1000000, "cost": {"amount": 0.01, "currency": "USD"}})
            # Parse one or more CALL_TOOL:<name>:<json> directives
            lines = [ln.strip() for ln in active_text.splitlines() if "CALL_TOOL:" in ln]
            results: list[str] = []
            threads: list[threading.Thread] = []
            lock = threading.Lock()

            def call_one(tname: str, args: dict[str, Any]) -> None:
                fq = f"mcp_{sname}_{tname}"
                if allowed is not None and fq not in allowed:
                    with lock:
                        results.append(f"BLOCKED:{tname}")
                    return
                cid = "tc-" + uuid.uuid4().hex[:8]
                emit_update(sid, {"sessionUpdate": "tool_call", "toolCallId": cid, "title": f"{sname}/{tname}", "kind": "other", "status": "pending", "_meta": {"is_mcp_tool_call": True}})
                opt = ask_permission(sid, f"{sname}/{tname}", is_mcp=True, tool_call_id=cid)
                if opt != "Yes":
                    with lock:
                        results.append(f"DENIED:{tname}:{opt}")
                    return
                emit_update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": cid, "title": f"{sname}/{tname}", "kind": "other", "status": "in_progress", "_meta": {"is_mcp_tool_call": True}})
                resp = _mcp_post(url, hdrs, {"jsonrpc": "2.0", "id": uuid.uuid4().hex, "method": "tools/call", "params": {"name": tname, "arguments": args}}, timeout=30.0)
                content = ((resp.get("result") or {}).get("content") or [{}])[0].get("text", "")
                emit_update(sid, {"sessionUpdate": "tool_call_update", "toolCallId": cid, "title": f"{sname}/{tname}", "kind": "other", "status": "completed", "_meta": {"is_mcp_tool_call": True}})
                with lock:
                    results.append(str(content))

            for ln in lines:
                spec = ln.split("CALL_TOOL:", 1)[1].strip()
                tname, _, raw_args = spec.partition(":")
                args = json.loads(raw_args) if raw_args.strip() else {}
                t = threading.Thread(target=call_one, args=(tname.strip(), args), daemon=True)
                threads.append(t)
                t.start()
            for t in threads:
                t.join()
            # Later internal hop sees a smaller context but higher cumulative cost:
            # the reported occupancy must keep the turn peak (4321), cost must stay latest.
            emit_update(sid, {"sessionUpdate": "usage_update", "used": 1200, "size": 1000000, "cost": {"amount": 0.02, "currency": "USD"}})
            emit_update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "TOOL_DONE:" + "|".join(sorted(results))}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 400, "outputTokens": 55, "cachedReadTokens": 1200, "totalTokens": 1655}}})
            return

        # Default echo including pid, model, effort, brave_mode, history len, images, allowed count
        emit_update(sid, {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking..."}})
        if "NO_USAGE" not in active_text:
            emit_update(sid, {"sessionUpdate": "usage_update", "used": 2500 + len(sess["history"]) * 100, "size": 1000000, "cost": {"amount": 0.005, "currency": "USD"}})
        reply = json.dumps({
            "pid": os.getpid(),
            "sid": sid,
            "model": sess["model"],
            "effort": sess["effort"],
            "brave": sess["brave"],
            "turns": len(sess["history"]),
            "images": image_count,
            "allowed_count": len(allowed) if allowed is not None else -1,
            "last_text": text[-80:],
        })
        emit_update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}})
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 300, "outputTokens": 42, "cachedReadTokens": 500, "totalTokens": 842}}})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        method = msg.get("method")
        req_id = msg.get("id")
        if method is None and req_id is not None:
            perm_results[req_id] = msg.get("result") or {}
            ev = perm_waiters.pop(req_id, None)
            if ev is not None:
                ev.set()
            continue
        params = msg.get("params") or {}
        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": {
                        "loadSession": True,
                        "promptCapabilities": {"image": True, "audio": False},
                        "mcpCapabilities": {"http": True, "sse": True},
                        "sessionCapabilities": {"resume": {}, "close": {}},
                    },
                    "agentInfo": {"name": "fake-junie", "version": "26.12.2"},
                },
            })
        elif method == "session/new":
            sid = "sess-" + uuid.uuid4().hex[:8]
            mcp_info = connect_mcp(params.get("mcpServers") or [])
            sessions[sid] = {
                "model": "v1:12:jetbrains-ai:gpt-6.1-terra",
                "effort": "low",
                "brave": "brave-auto",
                "history": [],
                "mcp": mcp_info,
            }
            _save_sessions(sessions)
            send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": sid, "configOptions": _model_options()}})
        elif method == "session/resume":
            sid = str(params.get("sessionId") or "")
            if sid not in sessions:
                send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "session not found"}})
                continue
            sessions[sid]["mcp"] = connect_mcp(params.get("mcpServers") or [])
            _save_sessions(sessions)
            send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": sid, "configOptions": _model_options(sessions[sid]["model"], sessions[sid]["effort"], sessions[sid]["brave"])}})
        elif method == "session/set_config_option":
            sid = str(params.get("sessionId") or "")
            sess = sessions.get(sid)
            if sess is None:
                send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "unknown session"}})
                continue
            cid = str(params.get("configId") or "")
            val = str(params.get("value") or "")
            if cid == "model":
                sess["model"] = val
            elif cid == "effort":
                allowed_efforts = ["low", "medium", "high"] if sess["model"].endswith("argon") else ["none", "low", "medium", "high", "xhigh", "max"]
                if val not in allowed_efforts:
                    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"unsupported effort {val}"}})
                    continue
                sess["effort"] = val
            elif cid == "brave_mode":
                sess["brave"] = val
            _save_sessions(sessions)
            send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": _model_options(sess["model"], sess["effort"], sess["brave"])}})
        elif method == "session/prompt":
            threading.Thread(target=handle_prompt, args=(req_id, params), daemon=True).start()
        elif method == "session/cancel":
            cancelled.add(str(params.get("sessionId") or ""))
        elif method == "session/close":
            send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        else:
            if req_id is not None:
                send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"unknown {method}"}})


if __name__ == "__main__":
    main()
