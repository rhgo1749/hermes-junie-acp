"""End-to-end subprocess tests driving fake_junie_acp_agent.py via Conversation & JunieParkedClient."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "hermes-plugin" / "junie-acp-parked"
FAKE_AGENT = ROOT / "tests" / "fake_junie_acp_agent.py"
PKG_NAME = "junie_acp_parked"


def _load_pkg():
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    if "providers" not in sys.modules:
        providers_mod = types.ModuleType("providers")
        providers_mod._registered = []
        providers_mod.register_provider = lambda p: providers_mod._registered.append(p)
        base_mod = types.ModuleType("providers.base")

        class ProviderProfile:
            def __init__(self, **kw):
                for k, v in kw.items():
                    setattr(self, k, v)

        base_mod.ProviderProfile = ProviderProfile
        sys.modules["providers"] = providers_mod
        sys.modules["providers.base"] = base_mod
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


_load_pkg()
conversation = importlib.import_module(f"{PKG_NAME}.conversation")
resume_store = importlib.import_module(f"{PKG_NAME}.resume_store")

TOOLS_A = [
    {
        "type": "function",
        "function": {
            "name": "echo_msg",
            "description": "Echo a message.",
            "parameters": {"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
        },
    }
]
TOOLS_B = TOOLS_A + [
    {
        "type": "function",
        "function": {
            "name": "add_nums",
            "description": "Add two ints.",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        },
    }
]


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.state_file = Path(self.td.name) / "fake-sessions.json"
        self.store_file = Path(self.td.name) / "checkpoints.json"
        self.env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": self.td.name,
            "FAKE_JUNIE_STATE_FILE": str(self.state_file),
        }

    def tearDown(self):
        self.td.cleanup()

    def _make_conv(self, key="conv-1", *, step_deadline=15.0):
        return conversation.Conversation(
            key,
            sys.executable,
            [str(FAKE_AGENT), "--acp=true"],
            base_env=self.env,
            source_env=self.env,
            resume_store_path=self.store_file,
            resume_scope="scope-test",
            step_deadline=step_deadline,
            call_deadline=15.0,
            collect_window=0.05,
        )

    def test_parked_mcp_parallel_tools_continue_switch_and_recycle(self):
        conv = self._make_conv()
        try:
            # 1. Parallel parked tool calls inside ONE ACP prompt
            msgs = [{"role": "user", "content": 'CALL_TOOL:echo_msg:{"msg":"one"}\nCALL_TOOL:add_nums:{"a":2,"b":3}'}]
            r1 = conv.run(msgs, TOOLS_B, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r1["finish_reason"], "tool_calls")
            self.assertEqual(len(r1["tool_calls"]), 2)
            by_name = {c.name: c for c in r1["tool_calls"]}
            self.assertEqual(by_name["echo_msg"].arguments, {"msg": "one"})
            self.assertEqual(by_name["add_nums"].arguments, {"a": 2, "b": 3})

            # 2. Resume held with tool results (same ACP prompt!)
            msgs2 = msgs + [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                        for c in r1["tool_calls"]
                    ],
                },
                {"role": "tool", "tool_call_id": by_name["echo_msg"].id, "content": "ECHO:one"},
                {"role": "tool", "tool_call_id": by_name["add_nums"].id, "content": "SUM:5"},
            ]
            r2 = conv.run(msgs2, TOOLS_B, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r2["finish_reason"], "stop")
            self.assertEqual(r2["text"], "TOOL_DONE:ECHO:one|SUM:5")
            self.assertEqual(r2["usage"].prompt_tokens, 4321)
            self.assertEqual(r2["usage"].prompt_tokens_source, "usage_update_used")
            self.assertEqual(r2["usage"].completion_tokens, 55)

            # 3. Continue on same session & process (no replay)
            msgs3 = msgs2 + [
                {"role": "assistant", "content": r2["text"]},
                {"role": "user", "content": "next turn"},
            ]
            r3 = conv.run(msgs3, TOOLS_B, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            info3 = json.loads(r3["text"])
            self.assertEqual(info3["turns"], 2)
            self.assertEqual(info3["brave"], "off")
            self.assertEqual(info3["allowed_count"], 2)

            # 4. In-place model + effort switch (clamps xhigh -> high on argon!)
            msgs4 = msgs3 + [
                {"role": "assistant", "content": r3["text"]},
                {"role": "user", "content": "switch turn"},
            ]
            r4 = conv.run(msgs4, TOOLS_B, "v1:12:jetbrains-ai:gemini-4-argon", effort="xhigh")
            info4 = json.loads(r4["text"])
            self.assertEqual(info4["pid"], info3["pid"])
            self.assertEqual(info4["sid"], info3["sid"])
            self.assertEqual(info4["model"], "v1:12:jetbrains-ai:gemini-4-argon")
            self.assertEqual(info4["effort"], "high")
            self.assertEqual(info4["turns"], 3)

            # 5. Tool list change recycles the subprocess with new --allowed-tools
            msgs5 = msgs4 + [
                {"role": "assistant", "content": r4["text"]},
                {"role": "user", "content": "tool change"},
            ]
            r5 = conv.run(msgs5, TOOLS_A, "v1:12:jetbrains-ai:gemini-4-argon", effort="high")
            info5 = json.loads(r5["text"])
            self.assertNotEqual(info5["pid"], info4["pid"])
            self.assertNotEqual(info5["sid"], info4["sid"])
            self.assertEqual(info5["allowed_count"], 1)
        finally:
            conv.close()

    def test_disk_resume_across_fresh_conversation(self):
        c1 = self._make_conv(key="conv-resume")
        try:
            m1 = [{"role": "user", "content": "first message"}]
            r1 = c1.run(m1, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            sid1 = json.loads(r1["text"])["sid"]
            pid1 = json.loads(r1["text"])["pid"]
        finally:
            c1.close()

        c2 = self._make_conv(key="conv-resume")
        try:
            m2 = m1 + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "after restart"}]
            r2 = c2.run(m2, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            info2 = json.loads(r2["text"])
            self.assertNotEqual(info2["pid"], pid1)
            self.assertEqual(info2["sid"], sid1)
            self.assertEqual(info2["turns"], 2)
        finally:
            c2.close()

    def test_native_permission_denied_with_reject_once(self):
        conv = self._make_conv(key="conv-deny")
        try:
            r = conv.run([{"role": "user", "content": "TRY_NATIVE"}], TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra")
            self.assertEqual(r["finish_reason"], "stop")
            self.assertEqual(r["text"], "native_decision=No")
        finally:
            conv.close()

    def test_step_deadline_times_out_silent_hang(self):
        conv = self._make_conv(key="conv-hang", step_deadline=0.6)
        try:
            with self.assertRaises(conversation.StepTimeout):
                conv.run([{"role": "user", "content": "HANG_FOREVER"}], TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra")
            # Process should be recycled after timeout; next normal turn succeeds.
            r = conv.run([{"role": "user", "content": "recover"}], TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra")
            self.assertEqual(r["finish_reason"], "stop")
        finally:
            conv.close()

    def test_cancel_and_image_forwarding(self):
        conv = self._make_conv(key="conv-img")
        try:
            token = threading.Event()
            t = threading.Timer(0.25, lambda: conv.cancel(token))
            t.start()
            with self.assertRaises(conversation.CancelledByUser):
                conv.run([{"role": "user", "content": "HANG_FOREVER"}], TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", token=token)
            t.join()

            r = conv.run(
                [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    ],
                }],
                [],
                "v1:12:jetbrains-ai:gpt-6.1-terra",
            )
            info = json.loads(r["text"])
            self.assertEqual(info["images"], 1)
            self.assertEqual(info["allowed_count"], 0)
        finally:
            conv.close()


    def test_close_terminates_child_synchronously(self):
        conv = self._make_conv(key="conv-close")
        r = conv.run([{"role": "user", "content": "hello"}], TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra")
        self.assertEqual(r["finish_reason"], "stop")
        proc = conv.conn._proc if conv.conn is not None else None
        self.assertIsNotNone(proc)
        conv.close()
        self.assertIsNotNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
