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

    def test_rejects_invalid_and_falls_back(self):
        self.assertIsNone(usage.parse_usage_update({"used": True, "size": 1000}))
        self.assertIsNone(usage.parse_usage_update({"used": -1, "size": 1000}))
        self.assertIsNone(usage.parse_usage_update({"used": 500, "size": 0}))
        ns, obs = usage.build_completion_usage(prompt_text="안녕하세요", completion_text="반가워요", last_usage_update=None, result_usage=None)
        self.assertTrue(ns.estimated)
        self.assertEqual(ns.prompt_tokens_source, "local_estimate")
        self.assertGreater(ns.prompt_tokens, 0)
        self.assertIsNone(obs)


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


if __name__ == "__main__":
    unittest.main()
