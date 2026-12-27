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
        if os.name == "nt":
            for key in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP"):
                if key in os.environ:
                    self.env[key] = os.environ[key]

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
            # Issue #2 regression: the fake's later hop reports used=1200 (down
            # from the turn peak 4321) with higher cumulative cost 0.02. The
            # reported prompt_tokens must keep the peak, cost must stay latest.
            self.assertEqual(r1["usage"].prompt_tokens, 4321)
            self.assertEqual(r1["usage"].prompt_tokens_source, "usage_update_used")
            self.assertEqual(r1["usage"].context_length, 1000000)
            self.assertEqual(r2["usage"].prompt_tokens, 4321)
            self.assertEqual(r2["usage"].prompt_tokens_source, "usage_update_used")
            self.assertEqual(r2["usage"].completion_tokens, 55)
            self.assertEqual(r2["usage"].context_length, 1000000)
            self.assertEqual(r2["usage_observation"]["context"]["used"], 4321)
            self.assertEqual(r2["usage_observation"]["context"]["cost"]["amount"], 0.02)
            self.assertEqual(r2["usage_observation"]["context"]["size"], 1000000)
            self.assertFalse(r2["usage_observation"]["is_billing_usage"])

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

            # 4. In-place model + effort switch using clean ID (clamps xhigh -> high on argon!)
            msgs4 = msgs3 + [
                {"role": "assistant", "content": r3["text"]},
                {"role": "user", "content": "switch turn"},
            ]
            r4 = conv.run(msgs4, TOOLS_B, "gemini-4-argon", effort="xhigh")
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

    def test_no_usage_update_carry_forward_across_continue(self):
        # Issue #2 regression: a `continue` turn whose prompt produces no
        # usage_update must carry forward the last valid occupancy instead of
        # falling back to a delta-only local estimate.
        conv = self._make_conv(key="conv-carry-forward")
        try:
            r1 = conv.run([{"role": "user", "content": "first turn"}], TOOLS_A,
                          "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r1["usage"].prompt_tokens, 2600)  # fake: 2500 + 100 * 1
            self.assertEqual(r1["usage"].prompt_tokens_source, "usage_update_used")

            msgs2 = [
                {"role": "user", "content": "first turn"},
                {"role": "assistant", "content": r1["text"]},
                {"role": "user", "content": "NO_USAGE second turn"},
            ]
            r2 = conv.run(msgs2, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r2["finish_reason"], "stop")
            self.assertEqual(r2["usage"].prompt_tokens, 2600)  # carried forward, not ~5 tokens
            self.assertEqual(r2["usage"].prompt_tokens_source, "usage_update_used")
            self.assertFalse(r2["usage"].estimated)
            self.assertEqual(r2["usage"].context_length, 1000000)
            self.assertFalse(r2["usage_observation"]["is_billing_usage"])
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


    def _delivered_prompts(self) -> list[str]:
        data = json.loads(self.state_file.read_text(encoding="utf-8"))
        prompts: list[str] = []
        for sess in data.values():
            prompts.extend(sess.get("history") or [])
        return prompts

    def test_provider_switch_replay_short_long_multibyte_and_tool_heavy(self):
        # 1. Short history first replay after provider switch
        c_short = self._make_conv(key="conv-switch-short")
        try:
            short_msgs = [
                {"role": "system", "content": "SYS_SHORT_RULE"},
                {"role": "user", "content": "SHORT_DECISION_MAPLE"},
                {"role": "assistant", "content": "SHORT_ACK_MAPLE"},
                {"role": "user", "content": "short follow up"},
            ]
            r = c_short.run(short_msgs, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r["finish_reason"], "stop")
            delivered = self._delivered_prompts()[-1]
            self.assertIn("[SYSTEM]\nSYS_SHORT_RULE", delivered)
            self.assertIn("[USER]\nSHORT_DECISION_MAPLE", delivered)
            self.assertIn("[ASSISTANT]\nSHORT_ACK_MAPLE", delivered)
            self.assertIn("[USER]\nshort follow up", delivered)
            self.assertNotIn("CONTEXT OMITTED", delivered)
        finally:
            c_short.close()

        # 2. >200KB ASCII history first replay
        c_ascii = self._make_conv(key="conv-switch-ascii")
        try:
            ascii_msgs = [
                {"role": "system", "content": "SYS_ASCII_KEEP"},
                {"role": "user", "content": "OLD_ASCII " * 25_000},
                {"role": "user", "content": "RECENT_ASCII_DECISION"},
                {"role": "user", "content": "latest ascii ask"},
            ]
            with self.assertLogs(conversation.logger, level="INFO") as logs_ascii:
                r = c_ascii.run(ascii_msgs, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r["finish_reason"], "stop")
            delivered = self._delivered_prompts()[-1]
            self.assertLessEqual(len(delivered.encode("utf-8")), conversation._MAX_REPLAY_BYTES)
            self.assertIn("[SYSTEM]\nSYS_ASCII_KEEP", delivered)
            self.assertIn("[CONTEXT OMITTED:", delivered)
            self.assertIn("[USER]\nRECENT_ASCII_DECISION", delivered)
            self.assertIn("[USER]\nlatest ascii ask", delivered)
            self.assertNotIn("RECENT_ASCII_DECISION", "\n".join(logs_ascii.output))
        finally:
            c_ascii.close()

        # 3. Multibyte Korean >200KB UTF-8 history first replay
        c_ko = self._make_conv(key="conv-switch-ko")
        try:
            ko_msgs = [
                {"role": "system", "content": "SYS_KO_KEEP"},
                {"role": "user", "content": "가" * 75_000},
                {"role": "user", "content": "최신 한글 결정 사항"},
            ]
            r = c_ko.run(ko_msgs, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r["finish_reason"], "stop")
            delivered = self._delivered_prompts()[-1]
            self.assertLessEqual(len(delivered.encode("utf-8")), conversation._MAX_REPLAY_BYTES)
            self.assertIn("[SYSTEM]\nSYS_KO_KEEP", delivered)
            self.assertIn("[CONTEXT OMITTED:", delivered)
            self.assertIn("[USER]\n최신 한글 결정 사항", delivered)
        finally:
            c_ko.close()

        # 4. Tool-heavy >200KB history first replay preserves conversational turns
        c_tool = self._make_conv(key="conv-switch-tool")
        try:
            tool_msgs = [
                {"role": "system", "content": "SYS_TOOL_KEEP"},
                {"role": "user", "content": "TOOL_DECISION_SPRUCE"},
            ]
            for i in range(8):
                tool_msgs.append({
                    "role": "assistant",
                    "content": f"TOOL_STEP_{i}",
                    "tool_calls": [{"id": f"tc{i}", "function": {"name": "echo_msg", "arguments": "{}"}}],
                })
                tool_msgs.append({"role": "tool", "tool_call_id": f"tc{i}", "content": "T" * 35_000})
            tool_msgs.append({"role": "user", "content": "latest tool question"})
            r = c_tool.run(tool_msgs, TOOLS_A, "v1:12:jetbrains-ai:gpt-6.1-terra", effort="low")
            self.assertEqual(r["finish_reason"], "stop")
            delivered = self._delivered_prompts()[-1]
            self.assertLessEqual(len(delivered.encode("utf-8")), conversation._MAX_REPLAY_BYTES)
            self.assertIn("[SYSTEM]\nSYS_TOOL_KEEP", delivered)
            self.assertIn("[USER]\nTOOL_DECISION_SPRUCE", delivered)
            self.assertIn("[USER]\nlatest tool question", delivered)
            self.assertIn("TOOL_STEP_0", delivered)
            self.assertIn("TOOL_STEP_7", delivered)
            self.assertNotIn("CONTEXT OMITTED", delivered)
        finally:
            c_tool.close()


if __name__ == "__main__":
    unittest.main()
