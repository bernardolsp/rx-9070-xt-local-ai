"""Unit and integration tests for DevBench (mock ACP v1 server, telemetry parsers, starters, grader, reports)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

DEVBENCH_DIR = Path(__file__).resolve().parents[1]
if str(DEVBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(DEVBENCH_DIR))

from devbench_pkg.acp_client import ACPClient, ToolCallRecord, TurnTrace
from devbench_pkg.adapters import DEFAULT_REFERENCE_MODEL, build_adapter, is_hosted_reference
from devbench_pkg.grader import compute_scores
from devbench_pkg.report import render_html_dashboard, render_markdown_summary
from devbench_pkg.sim_user import InteractionResult, looks_like_clarification_or_plan_stop, run_simulated_session
from devbench_pkg.telemetry import build_forensic_summary, parse_prometheus_metrics, parse_proxy_logs, parse_upstream_logs
from scenarios import get_scenario


MOCK_ACP_SERVER_CODE = r"""
import json, sys
from pathlib import Path

cwd = Path(".")
turn = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({
            "jsonrpc": "2.0", "id": mid,
            "result": {"protocolVersion": 1, "agentInfo": {"name": "mock-acp", "version": "1.0"}, "agentCapabilities": {}}
        }), flush=True)
    elif method == "session/new":
        cwd = Path(msg["params"]["cwd"])
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "ses_mock_1", "configOptions": []}}), flush=True)
    elif method == "session/prompt":
        turn += 1
        # Turn 1: ask a design clarification question before editing!
        if turn == 1:
            print(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "ses_mock_1", "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Before I start, what visual theme and status transition rules do you prefer?"}}}
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0", "id": mid,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 2000, "outputTokens": 40, "cachedReadTokens": 0}}
            }), flush=True)
        else:
            # Request permission once, then emit tool call + edit file
            print(json.dumps({
                "jsonrpc": "2.0", "id": 900 + turn, "method": "session/request_permission",
                "params": {"toolCall": {"name": "bash", "title": "bun test"}, "options": [{"optionId": "allow_once", "kind": "allow_once"}]}
            }), flush=True)
            # Read client's permission response
            _perm = sys.stdin.readline()
            print(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "ses_mock_1", "update": {"sessionUpdate": "tool_call", "toolCallId": f"tc_{turn}", "name": "bash", "title": "bun test", "status": "pending", "rawInput": {"command": "bun test"}}}
            }), flush=True)
            (cwd / "notes.txt").write_text(f"edited on turn {turn}\n")
            print(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "ses_mock_1", "update": {"sessionUpdate": "tool_call_update", "toolCallId": f"tc_{turn}", "status": "completed", "rawOutput": "ok"}}
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "ses_mock_1", "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"Completed turn {turn}."}}}
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0", "id": mid,
                "result": {"stopReason": "end_turn", "usage": {"inputTokens": 5000, "outputTokens": 120, "cachedReadTokens": 4500}}
            }), flush=True)
"""


class TestTelemetryParsers(unittest.TestCase):
    def test_tabby_multiline_and_cache_bust_detection(self) -> None:
        sample_log = """
02:03:02.029 INFO:     #4 chat/completions (stream): 13,495 prompt tokens ·
                       top_k: 64 (req), top_p: 0.95 (req), max_tokens: 16384
                       (req)
02:03:14.951 INFO:     #4 chat/completions (stream): parsed 1 tool call
                       (muse_glimmer)
02:03:14.952 INFO:     #4 chat/completions (stream): 52 tokens generated at 23.9
                       T/s · prompt 13,495 tokens, none cached, 13,495 new in
                       10.7 s (1,258 T/s) · first token 10.7 s, total 12.9 s ·
                       draft 48/60 accepted (80%)
02:03:16.469 INFO:     #5 chat/completions (stream): 17 tokens generated at
                       191.5 T/s · prompt 13,570 tokens, 98% cached, 258 new in
                       1.35 s (191 T/s) · first token 1.36 s, total 1.45 s ·
                       draft 15/30 accepted (50%)
02:04:10.000 INFO:     #6 chat/completions (stream): 600 tokens generated at
                       127.4 T/s · prompt 15,816 tokens, none cached, 15,816 new
                       in 7.92 s (1,997 T/s) · first token 7.92 s, total 12.6 s
                       · draft 497/1545 accepted (32%) · max_tokens reached
"""
        parsed = parse_upstream_logs(sample_log)
        self.assertEqual(len(parsed["requests"]), 3)
        r0, r1, r2 = parsed["requests"]
        self.assertEqual(r0["tool_calls_parsed"], 1)
        self.assertEqual(r0["tool_parser"], "muse_glimmer")
        self.assertEqual(r1["cached_pct"], 98.0)
        self.assertEqual(r1["decode_tps"], 191.5)
        self.assertTrue(r2["max_tokens_reached"])

        proxy = parse_proxy_logs("[INFO] <glimmer-1.5-30b> Health check passed on http://localhost:5800/health\n")
        samples = [
            {"ts": 1000.0, "gpu_power_w": 180.0, "gpu_vram_used_mib": 15200.0, "host_swap_used_mib": 100.0},
            {"ts": 1036.0, "gpu_power_w": 220.0, "gpu_vram_used_mib": 15500.0, "host_swap_used_mib": 100.0},
        ]
        summary = build_forensic_summary(parsed, proxy, samples, [], {}, [])
        # Request #6 dropped to 0% cached on >4K prompt -> must be flagged as a cache bust!
        self.assertEqual(len(summary["cache_busts"]), 1)
        self.assertEqual(summary["cache_busts"][0]["req_num"], 6)
        self.assertEqual(summary["truncations"], 1)
        # 200W avg over 36s (0.01h) = 2.0 Wh
        self.assertAlmostEqual(summary["gpu_wh"], 2.0, places=2)
        self.assertAlmostEqual(summary["mean_warm_cache_pct"], 49.0, places=1)

    def test_prometheus_gpu_parser(self) -> None:
        prom = """
llamaswap_gpu_power_draw_watts{gpu="pci:0000:03:00.0",id="1",name="AMD Radeon RX 9070 XT"} 245
llamaswap_gpu_memory_used_bytes{gpu="pci:0000:11:00.0",id="0",name="AMD Raphael"} 31010816
llamaswap_gpu_memory_used_bytes{gpu="pci:0000:03:00.0",id="1",name="AMD Radeon RX 9070 XT"} 16950468608
llamaswap_gpu_temperature_celsius{gpu="pci:0000:03:00.0",id="1",name="AMD Radeon RX 9070 XT"} 62
llamaswap_memory_used_bytes 6255706112
llamaswap_swap_used_bytes 524288000
"""
        m = parse_prometheus_metrics(prom)
        self.assertEqual(m["gpu_power_w"], 245.0)
        self.assertGreater(m["gpu_vram_used_mib"], 16000.0)
        self.assertEqual(m["gpu_temp_c"], 62.0)
        self.assertEqual(m["host_swap_used_mib"], 500.0)


class TestAdaptersAndReference(unittest.TestCase):
    def test_reference_detection_and_adapter_configs(self) -> None:
        self.assertFalse(is_hosted_reference("glimmer-1.5-30b"))
        self.assertFalse(is_hosted_reference("radiance/nemochonk-95b"))
        self.assertTrue(is_hosted_reference(DEFAULT_REFERENCE_MODEL))

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            ws = rd / "ws"
            ws.mkdir()
            s_omp = build_adapter(acp="omp", model_id="glimmer-1.5-30b", workspace=ws, run_dir=rd, thinking="medium")
            self.assertIn("radiance/glimmer-1.5-30b", (rd / "omp-run-config.yml").read_text())
            self.assertIn("--mode", s_omp.cmd)

            s_ref = build_adapter(acp="omp", model_id=DEFAULT_REFERENCE_MODEL, workspace=ws, run_dir=rd, thinking="high")
            self.assertIn(DEFAULT_REFERENCE_MODEL, (rd / "omp-run-config.yml").read_text())
            self.assertIn(DEFAULT_REFERENCE_MODEL, s_ref.cmd)

            s_oc = build_adapter(acp="opencode", model_id="nemochonk-95b", workspace=ws, run_dir=rd, api_key="k123")
            oc_cfg = json.loads((rd / "opencode-run.json").read_text())
            self.assertEqual(oc_cfg["model"], "radiance/nemochonk-95b")
            self.assertEqual(s_oc.env["OPENCODE_CONFIG"], str(rd / "opencode-run.json"))


class TestMockACPAndDevSim(unittest.TestCase):
    def test_mock_acp_clarification_pivot_and_recovery(self) -> None:
        scenario = get_scenario("incident-warroom")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ws = root / "workspace"
            shots = root / "screenshots"
            scenario.prepare_workspace(ws)
            mock_script = root / "mock_acp.py"
            mock_script.write_text(MOCK_ACP_SERVER_CODE, encoding="utf-8")

            client = ACPClient([sys.executable, "-u", str(mock_script)], cwd=ws, log_path=root / "wire.jsonl")
            client.start()
            try:
                client.initialize(timeout=10)
                sid = client.new_session(ws, timeout=10)
                self.assertEqual(sid, "ses_mock_1")
                inter = run_simulated_session(
                    client=client,
                    scenario=scenario,
                    workspace=ws,
                    screenshots_dir=shots,
                    turn_timeout=20,
                    max_clarifications=1,
                    max_recovery_turns=1,
                    user_mode="kb",
                )
            finally:
                client.close()

            # Turn 1 asked question -> Clarification Turn 2 -> Pivot Turn 3 -> Recovery Turn 4 (since mock didn't fix bugs)
            self.assertEqual(inter.clarification_turns, 1)
            self.assertEqual(inter.pivot_turns, 1)
            self.assertEqual(inter.recovery_nudges, 1)
            self.assertEqual(inter.total_user_inputs, 4)
            self.assertTrue((ws / "notes.txt").exists())
            self.assertIsNotNone(inter.final_probe)
            # Permission request handled cleanly on turns 2..4
            self.assertGreaterEqual(len(inter.turns[1].permission_requests), 1)

            # Verify scoring & HTML/Markdown report rendering
            scores = compute_scores(
                interaction=inter,
                probe=inter.final_probe,
                forensics={"telemetry_disabled": True, "is_reference": True},
                total_wall_s=42.5,
            )
            self.assertIn("workflow_score", scores)
            self.assertGreaterEqual(scores["overall"], 0.0)
            self.assertLessEqual(scores["overall"], 100.0)

            fake_run = {
                "run_id": "test_run",
                "scenario": {"id": scenario.id, "title": scenario.title},
                "acp": "mock",
                "model_id": DEFAULT_REFERENCE_MODEL,
                "is_reference": True,
                "thinking": "medium",
                "total_wall_s": 42.5,
                "git": {"shortstat": "1 file changed"},
                "interaction": inter.to_dict(),
                "probe": inter.final_probe.to_dict(),
                "forensics": {"mean_warm_cache_pct": 95.0, "mean_decode_tps": 140.0, "requests": []},
                "scores": scores,
            }
            md = render_markdown_summary([fake_run])
            html_out = render_html_dashboard([fake_run])
            self.assertIn("**[REF]**", md)
            self.assertIn("DevBench", html_out)
            self.assertIn("REF", html_out)


class TestStarterWorkspaces(unittest.TestCase):
    def test_incident_warroom_starter_boots_and_exposes_seeded_bugs(self) -> None:
        sc = get_scenario("incident-warroom")
        self.assertIn("you can ask", sc.turn1_prompt.lower())
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            sc.prepare_workspace(ws)
            probe = sc.run_probe(ws, full=True, screenshots_dir=Path(td) / "shots")
            self.assertTrue(probe.server_started)
            self.assertTrue(probe.bun_test_passed)
            # Starter intentionally fails filtering, validation, concurrency 409, and notes!
            by_id = {c.id: c.passed for c in probe.checks}
            self.assertTrue(by_id["server_boot"])
            self.assertFalse(by_id["api_filtering"])
            self.assertFalse(by_id["optimistic_concurrency_409"])
            self.assertFalse(by_id["timeline_notes"])

    def test_design_studio_starter_boots_and_renders(self) -> None:
        sc = get_scenario("design-studio")
        self.assertIn("you can ask", sc.turn1_prompt.lower())
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            sc.prepare_workspace(ws)
            probe = sc.run_probe(ws, full=True, screenshots_dir=Path(td) / "shots")
            self.assertTrue(probe.server_started)
            self.assertTrue(probe.bun_test_passed)
            by_id = {c.id: c.passed for c in probe.checks}
            self.assertTrue(by_id["server_boot"])
            self.assertFalse(by_id["preset_update"])
            self.assertFalse(by_id["preset_delete"])


if __name__ == "__main__":
    unittest.main()
