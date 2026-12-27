"""Unit tests for Junie Parked-MCP modules (no subprocess needed)."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "hermes-plugin" / "junie-acp-parked"
PKG_NAME = "junie_acp_parked"


def _load_pkg():
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    # Provide minimal providers stub if Hermes is absent.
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


PKG = _load_pkg()
allowed_tools = importlib.import_module(f"{PKG_NAME}.allowed_tools")
permission = importlib.import_module(f"{PKG_NAME}.permission")
session = importlib.import_module(f"{PKG_NAME}.session")
usage = importlib.import_module(f"{PKG_NAME}.usage")
resume_store = importlib.import_module(f"{PKG_NAME}.resume_store")


class TestAllowedTools(unittest.TestCase):
    def test_deterministic_server_name_and_args(self):
        tools = [
            {"type": "function", "function": {"name": "zeta", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "alpha", "parameters": {"type": "object", "properties": {"a": {"type": ["string", "null"]}}}}},
        ]
        specs = allowed_tools.mcp_tools(tools)
        self.assertEqual([s["name"] for s in specs], ["alpha", "zeta"])
        self.assertEqual(specs[0]["inputSchema"]["properties"]["a"]["type"], "string")
        sname = allowed_tools.server_name_for_tools(specs)
        self.assertTrue(sname.startswith("hermes-j-"))
        self.assertEqual(sname, allowed_tools.server_name_for_tools(list(reversed(specs))))
        args = allowed_tools.with_allowed_tools_args(["--acp=true", "--allowed-tools=old"], sname, specs)
        self.assertIn("--skip-update-check", args)
        self.assertEqual(args[-1], f"--allowed-tools=mcp_{sname}_alpha,mcp_{sname}_zeta")

    def test_empty_tools_still_emits_empty_flag(self):
        specs = allowed_tools.mcp_tools([])
        sname = allowed_tools.server_name_for_tools(specs)
        args = allowed_tools.with_allowed_tools_args(["--acp=true"], sname, specs)
        self.assertEqual(args[-1], "--allowed-tools=")


class TestPermissionGate(unittest.TestCase):
    def test_allows_only_declared_mcp_with_allow_once(self):
        completed = []
        gate = permission.PermissionGate("hermes-j-1234", ["echo_msg"], on_tool_completed=completed.append)
        res = gate.decide({
            "toolCall": {
                "toolCallId": "c1",
                "title": "hermes-j-1234/echo_msg",
                "_meta": {"is_mcp_tool_call": True},
            },
            "options": [
                {"optionId": "Always", "kind": "allow_always"},
                {"optionId": "Yes", "kind": "allow_once"},
                {"optionId": "No", "kind": "reject_once"},
            ],
        })
        self.assertEqual(res, {"outcome": {"outcome": "selected", "optionId": "Yes"}})
        gate.observe_update({
            "sessionUpdate": "tool_call_update",
            "toolCallId": "c1",
            "title": "hermes-j-1234/echo_msg",
            "status": "completed",
            "_meta": {"is_mcp_tool_call": True},
        })
        self.assertEqual(completed, ["echo_msg"])
        self.assertFalse(gate.saw_foreign_tool)

    def test_denies_native_foreign_server_and_missing_meta(self):
        gate = permission.PermissionGate("hermes-j-1234", ["echo_msg"])
        opts = [{"optionId": "Yes", "kind": "allow_once"}, {"optionId": "No", "kind": "reject_once"}]
        # Wrong server
        r1 = gate.decide({"toolCall": {"title": "other/echo_msg", "_meta": {"is_mcp_tool_call": True}}, "options": opts})
        # Undeclared tool
        r2 = gate.decide({"toolCall": {"title": "hermes-j-1234/shell", "_meta": {"is_mcp_tool_call": True}}, "options": opts})
        # Missing meta
        r3 = gate.decide({"toolCall": {"title": "hermes-j-1234/echo_msg"}, "options": opts})
        # Native tool
        r4 = gate.decide({"toolCall": {"title": "rm -rf /"}, "options": opts})
        for r in (r1, r2, r3, r4):
            self.assertEqual(r, {"outcome": {"outcome": "selected", "optionId": "No"}})
        gate.observe_update({"sessionUpdate": "tool_call", "toolCallId": "nat1", "title": "echo hi", "status": "in_progress"})
        self.assertTrue(gate.saw_foreign_tool)

    def test_accepts_structured_meta_mcp(self):
        gate = permission.PermissionGate("hermes-j-1234", ["echo_msg"])
        r = gate.decide({
            "toolCall": {
                "title": "ignored",
                "_meta": {"is_mcp_tool_call": True, "mcp": {"server": "hermes-j-1234", "tool": "echo_msg"}},
            },
            "options": [{"optionId": "Yes", "kind": "allow_once"}],
        })
        self.assertEqual(r, {"outcome": {"outcome": "selected", "optionId": "Yes"}})


class TestSessionModelsAndEffort(unittest.TestCase):
    def test_extracts_grouped_models_and_clamps_effort(self):
        cfg = [
            {
                "id": "model",
                "options": [
                    {
                        "group": "default",
                        "options": [{
                            "value": "mix.normal",
                            "name": "Normal",
                            "_meta": {"jetbrains": {"air": {"modelDisplayName": "GPT-6.1 Terra"}}},
                        }],
                    },
                    {
                        "group": "jetbrains-ai",
                        "options": [{
                            "value": "v1:12:jetbrains-ai:gemini-4-argon",
                            "name": "Gemini 4 Argon",
                            "_meta": {"jetbrains": {"air": {"reasoningEfforts": {"values": ["low", "medium", "high"]}}}},
                        }],
                    },
                ],
            }
        ]
        rows = session.extract_model_rows(cfg)
        self.assertEqual(rows, [
            {"id": "mix.normal", "label": "Normal (GPT-6.1 Terra)"},
            {"id": "gemini-4-argon", "label": "Gemini 4 Argon"},
        ])
        self.assertEqual(
            session.resolve_wire_model_id(cfg, "gemini-4-argon"),
            "v1:12:jetbrains-ai:gemini-4-argon",
        )
        self.assertEqual(
            session.resolve_wire_model_id(cfg, "v1:12:jetbrains-ai:gemini-4-argon"),
            "v1:12:jetbrains-ai:gemini-4-argon",
        )
        self.assertEqual(
            session.extract_model_efforts(cfg, "gemini-4-argon"),
            ("low", "medium", "high"),
        )
        efforts = session.extract_model_efforts(cfg, "v1:12:jetbrains-ai:gemini-4-argon")
        self.assertEqual(efforts, ("low", "medium", "high"))
        self.assertEqual(session.nearest_effort("max", efforts), "high")
        self.assertEqual(session.nearest_effort("none", efforts), "low")
        self.assertEqual(session.nearest_effort("medium", efforts), "medium")

    def test_disambiguates_colliding_vendor_prefixes(self):
        cfg = [
            {
                "id": "model",
                "options": [
                    {"value": "v1:12:jetbrains-ai:gpt-6-luna", "name": "GPT-6 Luna"},
                    {"value": "v1:12:openai:gpt-6-luna", "name": "GPT-6 Luna"},
                    {"value": "v1:12:jetbrains-ai:claude-haiku-5-5", "name": "Claude Haiku 5.5"},
                ],
            }
        ]
        rows = session.extract_model_rows(cfg)
        self.assertEqual([r["id"] for r in rows], [
            "jetbrains-ai-gpt-6-luna",
            "openai-gpt-6-luna",
            "claude-haiku-5-5",
        ])
        self.assertEqual(
            session.resolve_wire_model_id(cfg, "openai-gpt-6-luna"),
            "v1:12:openai:gpt-6-luna",
        )


class TestUsage(unittest.TestCase):
    def test_prefers_usage_update_used_and_result_output(self):
        upd = usage.parse_usage_update({"used": 15000, "size": 1000000, "cost": {"amount": 0.02, "currency": "USD"}})
        res = usage.parse_result_usage({"usage": {"inputTokens": 3000, "outputTokens": 250, "cachedReadTokens": 12000, "totalTokens": 15250}})
        ns, obs = usage.build_completion_usage(prompt_text="hi", completion_text="hello", last_usage_update=upd, result_usage=res)
        self.assertEqual(ns.prompt_tokens, 15000)
        self.assertEqual(ns.prompt_tokens_source, "usage_update_used")
        self.assertEqual(ns.completion_tokens, 250)
        self.assertEqual(ns.completion_tokens_source, "result_output_tokens")
        self.assertEqual(ns.prompt_tokens_details.cached_tokens, 12000)
        self.assertFalse(ns.estimated)
        self.assertFalse(obs["is_billing_usage"])
        self.assertEqual(obs["context"]["cost"]["amount"], 0.02)
        self.assertEqual(ns.context_length, 1000000)

    def test_rejects_invalid_and_falls_back(self):
        self.assertIsNone(usage.parse_usage_update({"used": True, "size": 1000}))
        self.assertIsNone(usage.parse_usage_update({"used": -1, "size": 1000}))
        self.assertIsNone(usage.parse_usage_update({"used": 500, "size": 0}))
        ns, obs = usage.build_completion_usage(prompt_text="안녕하세요", completion_text="반가워요", last_usage_update=None, result_usage=None)
        self.assertTrue(ns.estimated)
        self.assertEqual(ns.prompt_tokens_source, "local_estimate")
        self.assertGreater(ns.prompt_tokens, 0)
        self.assertIsNone(obs)


class TestUsagePeakAndCarryForward(unittest.TestCase):
    """Regression tests for issue #2: per-turn peak `used`, carry-forward."""

    def _session(self):
        return session.AcpSession(None, "sess-test", None)

    def test_peak_used_survives_smaller_later_hop_and_cost_stays_latest(self):
        sess = self._session()
        sess.record_usage_update({"used": 9000, "size": 1000000, "cost": {"amount": 0.01, "currency": "USD"}})
        sess.record_usage_update({"used": 1200, "size": 1000000, "cost": {"amount": 0.02, "currency": "USD"}})
        snap = sess.last_usage_update()
        self.assertEqual(snap["used"], 9000)  # peak, not the smaller later hop
        self.assertEqual(snap["size"], 1000000)
        self.assertEqual(snap["cost"]["amount"], 0.02)  # latest cumulative cost

    def test_reset_clears_peak_but_keeps_carry_forward(self):
        sess = self._session()
        self.assertIsNone(sess.last_usage_update())  # fresh session: nothing yet
        sess.record_usage_update({"used": 9000, "size": 1000000, "cost": {"amount": 0.01, "currency": "USD"}})
        sess.reset_turn_usage()
        # Carry-forward: no fresh frame yet, previous reading is retained.
        self.assertEqual(sess.last_usage_update()["used"], 9000)
        # A new frame in the new turn re-establishes the peak (reset worked).
        sess.record_usage_update({"used": 3000, "size": 1000000, "cost": {"amount": 0.005, "currency": "USD"}})
        self.assertEqual(sess.last_usage_update()["used"], 3000)

    def test_auxiliary_hop_size_change_keeps_peak(self):
        # Same logical turn, auxiliary hop reporting a different (smaller)
        # window: the main model's peak must not be discarded.
        sess = self._session()
        sess.record_usage_update({"used": 9000, "size": 1000000, "cost": {"amount": 0.01, "currency": "USD"}})
        sess.record_usage_update({"used": 1500, "size": 200000, "cost": {"amount": 0.03, "currency": "USD"}})
        snap = sess.last_usage_update()
        self.assertEqual(snap["used"], 9000)
        self.assertEqual(snap["size"], 1000000)  # peak frame's window, not the auxiliary one
        self.assertEqual(snap["cost"]["amount"], 0.03)  # latest cumulative cost

    def test_larger_used_on_other_window_updates_peak_and_size_together(self):
        sess = self._session()
        sess.record_usage_update({"used": 9000, "size": 1000000, "cost": {"amount": 0.01, "currency": "USD"}})
        sess.record_usage_update({"used": 9500, "size": 200000, "cost": {"amount": 0.02, "currency": "USD"}})
        snap = sess.last_usage_update()
        self.assertEqual(snap["used"], 9500)
        self.assertEqual(snap["size"], 200000)  # new peak frame's window
        self.assertEqual(snap["cost"]["amount"], 0.02)

    def test_carry_forward_avoids_delta_only_estimate(self):
        sess = self._session()
        sess.record_usage_update({"used": 4321, "size": 1000000, "cost": {"amount": 0.01, "currency": "USD"}})
        sess.reset_turn_usage()
        ns, obs = usage.build_completion_usage(
            prompt_text="tiny delta",
            completion_text="done",
            last_usage_update=sess.last_usage_update(),
            result_usage={"outputTokens": 7},
        )
        self.assertEqual(ns.prompt_tokens, 4321)
        self.assertEqual(ns.prompt_tokens_source, "usage_update_used")
        self.assertFalse(ns.estimated)
        self.assertEqual(ns.context_length, 1000000)
        self.assertFalse(obs["is_billing_usage"])


class TestResumeStore(unittest.TestCase):
    def test_round_trip_and_mode_0600(self):
        import os
        import stat
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "store.json"
            resume_store.save_checkpoint(
                p,
                "sha256:abc",
                scope="scope1",
                session_id="sess-1",
                tools_digest="td1",
                server_name="hermes-j-td1",
                prefix_fp="fp1",
                consumed=2,
                model="m1",
                effort="low",
            )
            if os.name != "nt":
                mode = stat.S_IMODE(os.stat(p).st_mode)
                self.assertEqual(mode, 0o600)
            loaded = resume_store.load_checkpoint(p, "sha256:abc", expected_scope="scope1", ttl_seconds=60.0)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["session_id"], "sess-1")
            self.assertIsNone(resume_store.load_checkpoint(p, "sha256:abc", expected_scope="other", ttl_seconds=60.0))
            resume_store.delete_checkpoint(p, "sha256:abc", scope="scope1")
            self.assertIsNone(resume_store.load_checkpoint(p, "sha256:abc", expected_scope="scope1", ttl_seconds=60.0))


class TestPluginEntry(unittest.TestCase):
    def test_registered_surface_and_effort_mapping(self):
        profile = PKG.junie_acp_parked
        self.assertEqual(profile.name, "junie-acp-parked")
        self.assertEqual(profile.auth_type, "external_process")
        self.assertTrue(profile.supports_vision)
        self.assertEqual(profile.build_api_kwargs_extras(reasoning_config={"effort": "HIGH"}), ({}, {"reasoning_effort": "high"}))
        self.assertEqual(profile.build_api_kwargs_extras(reasoning_config={"enabled": False}), ({}, {"reasoning_effort": "none"}))


class TestSubprocessEnv(unittest.TestCase):
    def test_sets_junie_data_when_profile_home_overrides_host_home(self):
        import tempfile
        import types

        acp_connection = importlib.import_module(f"{PKG_NAME}.acp_connection")
        with tempfile.TemporaryDirectory() as td:
            host_home = Path(td) / "host"
            profile_home = Path(td) / "profile"
            (host_home / ".local" / "share" / "junie").mkdir(parents=True)
            profile_home.mkdir(parents=True)
            fake_mod = types.ModuleType("hermes_constants")
            fake_mod.apply_subprocess_home_env = lambda env: env.__setitem__("HOME", str(profile_home))
            prev = sys.modules.get("hermes_constants")
            sys.modules["hermes_constants"] = fake_mod
            try:
                env = acp_connection.build_subprocess_env({"HOME": str(host_home), "PATH": "/usr/bin"})
            finally:
                if prev is None:
                    sys.modules.pop("hermes_constants", None)
                else:
                    sys.modules["hermes_constants"] = prev
            self.assertEqual(env["HOME"], str(profile_home))
            self.assertEqual(env["JUNIE_DATA"], str(host_home / ".local" / "share" / "junie"))


class TestReplayCompaction(unittest.TestCase):
    def setUp(self):
        self.conv = importlib.import_module(f"{PKG_NAME}.conversation")

    def test_short_history_preserved_and_logs_metadata_only(self):
        msgs = [
            {"role": "system", "content": "SYS_SECRET_TOKEN_111"},
            {"role": "user", "content": "USER_SECRET_TOKEN_222"},
            {"role": "assistant", "content": "ASST_SECRET_TOKEN_333"},
            {"role": "user", "content": "LATEST_SECRET_TOKEN_444"},
        ]
        with self.assertLogs(self.conv.logger, level="INFO") as logs:
            blocks, text = self.conv.render_replay_blocks(msgs)
        self.assertEqual(blocks[0]["text"], text)
        self.assertIn("[SYSTEM]\nSYS_SECRET_TOKEN_111", text)
        self.assertIn("[USER]\nUSER_SECRET_TOKEN_222", text)
        self.assertIn("[ASSISTANT]\nASST_SECRET_TOKEN_333", text)
        self.assertIn("[USER]\nLATEST_SECRET_TOKEN_444", text)
        self.assertNotIn("CONTEXT OMITTED", text)
        joined = "\n".join(logs.output)
        self.assertIn("messages=4", joined)
        self.assertIn("role_bytes=", joined)
        self.assertIn("compacted=False", joined)
        self.assertIn("omitted_messages=0", joined)
        for secret in ("SYS_SECRET_TOKEN_111", "USER_SECRET_TOKEN_222", "ASST_SECRET_TOKEN_333", "LATEST_SECRET_TOKEN_444"):
            self.assertNotIn(secret, joined)

    def test_long_ascii_and_multibyte_korean_respect_utf8_byte_budget(self):
        # Single giant ASCII message (>200KB) stays close to budget instead of halving to ~100KB.
        ascii_msgs = [
            {"role": "system", "content": "KEEP_SYSTEM_ASCII"},
            {"role": "user", "content": "A" * 210_000},
        ]
        with self.assertLogs(self.conv.logger, level="INFO") as logs_ascii:
            _, ascii_text = self.conv.render_replay_blocks(ascii_msgs)
        ascii_bytes = len(ascii_text.encode("utf-8"))
        self.assertLessEqual(ascii_bytes, self.conv._MAX_REPLAY_BYTES)
        self.assertGreater(ascii_bytes, 190_000)
        self.assertIn("[SYSTEM]\nKEEP_SYSTEM_ASCII", ascii_text)
        self.assertIn("[USER]\n", ascii_text)
        self.assertIn("compacted=True", "\n".join(logs_ascii.output))
        self.assertIn("trimmed_protected=1", "\n".join(logs_ascii.output))

        # Korean 70K chars (~210KB UTF-8, <100K chars): previously bypassed _trim_middle completely.
        ko_70k = [
            {"role": "system", "content": "KEEP_SYSTEM_KO_70K"},
            {"role": "user", "content": "가" * 70_000},
        ]
        _, ko_70k_text = self.conv.render_replay_blocks(ko_70k)
        self.assertLessEqual(len(ko_70k_text.encode("utf-8")), self.conv._MAX_REPLAY_BYTES)
        self.assertIn("[SYSTEM]\nKEEP_SYSTEM_KO_70K", ko_70k_text)
        self.assertIn("[USER]\n", ko_70k_text)

        # Korean 120K chars (~360KB UTF-8, >100K chars): previously left ~299KB UTF-8.
        ko_120k = [
            {"role": "system", "content": "KEEP_SYSTEM_KO_120K"},
            {"role": "user", "content": "한" * 120_000},
        ]
        _, ko_120k_text = self.conv.render_replay_blocks(ko_120k)
        self.assertLessEqual(len(ko_120k_text.encode("utf-8")), self.conv._MAX_REPLAY_BYTES)
        self.assertIn("[SYSTEM]\nKEEP_SYSTEM_KO_120K", ko_120k_text)
        self.assertIn("[USER]\n", ko_120k_text)

    def test_tool_heavy_shrinks_oldest_tool_results_before_dropping_turns(self):
        msgs = [
            {"role": "system", "content": "SYS_TOOL_HEAVY"},
            {"role": "user", "content": "EARLY_DECISION_SPRUCE_304"},
        ]
        for i in range(8):
            msgs.append({
                "role": "assistant",
                "content": f"TURN_NOTE_{i}",
                "tool_calls": [{"id": f"c{i}", "function": {"name": "read_log", "arguments": "{}"}}],
            })
            msgs.append({
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": f"TOOL_{i}_HEAD_" + ("X" * 35_000) + f"_TOOL_{i}_TAIL",
            })
        msgs.append({"role": "user", "content": "LATEST_QUESTION_KEEP"})

        with self.assertLogs(self.conv.logger, level="INFO") as logs:
            _, text = self.conv.render_replay_blocks(msgs)

        self.assertLessEqual(len(text.encode("utf-8")), self.conv._MAX_REPLAY_BYTES)
        self.assertIn("[SYSTEM]\nSYS_TOOL_HEAVY", text)
        self.assertIn("[USER]\nEARLY_DECISION_SPRUCE_304", text)
        self.assertIn("[USER]\nLATEST_QUESTION_KEEP", text)
        for i in range(8):
            self.assertIn(f"TURN_NOTE_{i}", text)
            self.assertIn(f"[TOOL RESULT c{i}]", text)
        self.assertNotIn("CONTEXT OMITTED", text)
        # Oldest tool result was shrunk; newest tool result kept its larger size.
        self.assertIn("...[truncated", text.split("[TOOL RESULT c0]", 1)[1].split("[ASSISTANT]", 1)[0])
        joined = "\n".join(logs.output)
        self.assertIn("compacted=True", joined)
        self.assertIn("omitted_messages=0", joined)
        self.assertNotIn("EARLY_DECISION_SPRUCE_304", joined)

    def test_multiturn_overflow_omits_on_message_boundaries_with_transparent_marker(self):
        msgs = [
            {"role": "system", "content": "SYS_KEEP_BOUNDARY"},
            {"role": "user", "content": "OLD_FILLER_A " * 10_000},
            {"role": "assistant", "content": "OLD_REPLY_B " * 18_000},
            {"role": "user", "content": "RECENT_DECISION_BIRCH_881"},
            {"role": "assistant", "content": "ACK_BIRCH_881"},
            {"role": "user", "content": "LATEST_FOLLOWUP_ASK"},
        ]
        with self.assertLogs(self.conv.logger, level="INFO") as logs:
            _, text = self.conv.render_replay_blocks(msgs)

        self.assertLessEqual(len(text.encode("utf-8")), self.conv._MAX_REPLAY_BYTES)
        self.assertIn("[SYSTEM]\nSYS_KEEP_BOUNDARY", text)
        self.assertIn("[CONTEXT OMITTED:", text)
        self.assertIn("messages 2-3", text)
        self.assertIn("assistant: 1, user: 1", text)
        self.assertNotIn("OLD_FILLER_A", text)
        self.assertNotIn("OLD_REPLY_B", text)
        self.assertIn("[USER]\nRECENT_DECISION_BIRCH_881", text)
        self.assertIn("[ASSISTANT]\nACK_BIRCH_881", text)
        self.assertIn("[USER]\nLATEST_FOLLOWUP_ASK", text)
        joined = "\n".join(logs.output)
        self.assertIn("omitted_messages=2", joined)
        self.assertNotIn("RECENT_DECISION_BIRCH_881", joined)

    def test_stage3_preserves_latest_user_over_system_when_system_can_shrink(self):
        # Even when the latest [USER] message is larger than [SYSTEM], trim [SYSTEM]
        # first so the latest question stays intact within the UTF-8 byte budget.
        sys_body = "SYS_HEAD " + ("S" * 100_000) + " SYS_TAIL"
        user_body = "USER_HEAD " + ("U" * 120_000) + " USER_TAIL"
        msgs = [
            {"role": "system", "content": sys_body},
            {"role": "user", "content": user_body},
        ]
        with self.assertLogs(self.conv.logger, level="INFO") as logs:
            _, text = self.conv.render_replay_blocks(msgs)
        self.assertLessEqual(len(text.encode("utf-8")), self.conv._MAX_REPLAY_BYTES)
        self.assertIn(f"[USER]\n{user_body}", text)
        self.assertIn("SYS_HEAD", text)
        self.assertIn("SYS_TAIL", text)
        self.assertIn("...[truncated", text.split("[USER]\n", 1)[0])
        self.assertIn("trimmed_protected=1", "\n".join(logs.output))

    def test_trim_utf8_middle_respects_multibyte_boundaries_and_small_limits(self):
        sample = "가나다라마바사아자차카타파하" * 50
        trimmed = self.conv._trim_utf8_middle(sample, 120)
        self.assertLessEqual(len(trimmed.encode("utf-8")), 120)
        self.assertIn("...[truncated", trimmed)
        tiny = self.conv._trim_utf8_middle(sample, 10)
        self.assertLessEqual(len(tiny.encode("utf-8")), 10)

    def test_cancel_racing_with_done_event_raises_cancelled(self):
        import threading

        conv = self.conv.Conversation("conv-race", sys.executable, [])
        token = threading.Event()
        gen = conv.gen
        # Simulate cancel firing right after _await enters events.get(), just
        # before the child's stopReason="cancelled" done event wakes it up.
        conv.events.put(
            (gen, "done", self.conv.PromptResult(stop_reason="cancelled", finish_reason="cancelled", result={"stopReason": "cancelled"}))
        )
        real_get = conv.events.get

        def racing_get(*args, **kwargs):
            item = real_get(*args, **kwargs)
            conv.owner_token = token
            conv.cancel(token)
            return item

        conv.events.get = racing_get
        with self.assertRaises(self.conv.CancelledByUser):
            conv._await([{"role": "user", "content": "hi"}], gen, token, decision_kind="replay")

    def test_finish_prompt_rejects_stale_generation(self):
        conv = self.conv.Conversation("conv-stale-gen", sys.executable, [])
        stale_gen = conv.gen
        conv.gen += 1
        with self.assertRaises(self.conv.CancelledByUser):
            conv._finish_prompt(
                [{"role": "user", "content": "hi"}],
                stale_gen,
                self.conv.PromptResult(stop_reason="cancelled", finish_reason="cancelled", result={"stopReason": "cancelled"}),
                [],
                [],
                None,
            )


if __name__ == "__main__":
    unittest.main()
