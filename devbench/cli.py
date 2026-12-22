#!/usr/bin/env python3
"""DevBench CLI — Interactive Multi-ACP Local Model Workflow Benchmark.

Usage:
  ./devbench/cli.py doctor
  ./devbench/cli.py list
  ./devbench/cli.py run --models glimmer-1.5-30b,nemochonk-95b --acps omp --scenario incident-warroom
  ./devbench/cli.py report
  ./devbench/cli.py inspect <run_id>
  ./devbench/cli.py judge <run_id> --judge-model <model> --judge-url <url>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

# Allow running directly as `./devbench/cli.py` from repo root or inside devbench/
DEVBENCH_DIR = Path(__file__).resolve().parent
if str(DEVBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(DEVBENCH_DIR))

from devbench_pkg.adapters import DEFAULT_REFERENCE_MODEL, read_api_key
from devbench_pkg.browser_probe import find_chrome_binary
from devbench_pkg.grader import run_blind_judge, run_blind_judge_panel
from devbench_pkg.report import load_runs, render_markdown_summary, write_reports
from devbench_pkg.runner import RunConfig, execute_run
from scenarios import SCENARIOS

DEFAULT_BASE_URL = "http://127.0.0.1:18081/v1"
DEFAULT_RUNS_DIR = DEVBENCH_DIR / "runs"


def _fetch_json(url: str, api_key: str) -> tuple[bool, object]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return True, json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        return False, str(exc)


def cmd_doctor(args: argparse.Namespace) -> int:
    key = read_api_key(args.api_key_file)
    root = args.base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    print("=== DevBench Environment Doctor ===")
    for bin_name in ("omp", "opencode", "bun", "git", "python3"):
        p = shutil.which(bin_name)
        print(f"  [{'OK' if p else 'MISSING':7}] {bin_name:10} -> {p or 'not in PATH'}")
    chrome = find_chrome_binary()
    print(f"  [{'OK' if chrome else 'WARN':7}] {'chrome':10} -> {chrome or 'not found (screenshots/browser audit skipped)'}")
    print(f"  [{'OK' if key else 'WARN':7}] {'api_key':10} -> {'loaded' if key else 'missing (~/.omp/agent/llama-swap.key)'}")

    ok_m, models = _fetch_json(root + "/v1/models", key)
    if ok_m and isinstance(models, dict):
        ids = [m.get("id") for m in models.get("data", [])]
        print(f"  [OK     ] llama-swap -> {root} ({len(ids)} models: {', '.join(ids)})")
    else:
        print(f"  [FAIL   ] llama-swap -> {root}/v1/models: {models}")

    ok_r, running = _fetch_json(root + "/running", key)
    if ok_r:
        print(f"  [OK     ] /running   -> {running}")
    else:
        print(f"  [WARN   ] /running   -> {running}")

    try:
        req = urllib.request.Request(root + "/metrics", headers={"Authorization": f"Bearer {key}"} if key else {})
        with urllib.request.urlopen(req, timeout=5) as r:
            text = r.read().decode("utf-8", "replace")
        has_gpu = "llamaswap_gpu_power_draw_watts" in text
        print(f"  [OK     ] /metrics   -> Prometheus reachable (GPU watts={'active' if has_gpu else 'idle/unloaded'})")
    except Exception as exc:
        print(f"  [FAIL   ] /metrics   -> {exc}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    print("=== Scenarios ===")
    for sid, cls in SCENARIOS.items():
        inst = cls()
        print(f"  - {sid:18} : {inst.title}\n    {inst.tagline}")

    print("\n=== ACP Adapters ===")
    print("  - omp                : oh-my-pi native ACP (`omp --mode=acp --offline`)")
    print("  - opencode           : OpenCode ACP (`opencode acp --pure`)")
    print("  - custom             : Any ACP v1 stdio binary via `--acp-cmd`")

    key = read_api_key(args.api_key_file)
    ok, data = _fetch_json(args.base_url.rstrip("/") + "/models", key)
    print("\n=== Reference Frontier Baseline ===")
    print(f"  - {DEFAULT_REFERENCE_MODEL:38} : Close-to-frontier hosted reference via `--with-ref`")
    print("\n=== Live llama-swap Models ===")
    if ok and isinstance(data, dict):
        for m in data.get("data", []):
            print(f"  - {m.get('id'):28} : {m.get('name') or ''}")
    else:
        print(f"  (unreachable: {data})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.with_ref and args.ref_model not in models:
        models.append(args.ref_model)
    acps = [a.strip() for a in args.acps.split(",") if a.strip()]
    scenarios = [s.strip() for s in args.scenario.split(",") if s.strip()]
    runs_root = Path(args.runs_dir)

    completed_ids: list[str] = []
    for scenario_id in scenarios:
        for model_id in models:
            for acp in acps:
                cfg = RunConfig(
                    scenario_id=scenario_id,
                    model_id=model_id,
                    acp=acp,
                    thinking=args.thinking,
                    base_url=args.base_url,
                    api_key_file=args.api_key_file,
                    custom_acp_cmd=args.acp_cmd,
                    runs_root=runs_root,
                    turn_timeout_s=args.turn_timeout,
                    max_clarifications=args.max_clarifications,
                    max_recovery_turns=args.max_recovery,
                    skip_pivot=args.skip_pivot,
                    enable_telemetry=not args.no_telemetry,
                    ssh_audit_host=args.ssh_audit,
                    user_mode=args.user_mode,
                    user_llm_url=args.user_llm_url,
                    user_llm_model=args.user_llm_model,
                    judge_url=args.judge_url,
                    judge_model=args.judge_model,
                    taste_skill=args.taste_skill,
                    tag=args.tag,
                )
                res = execute_run(cfg)
                completed_ids.append(res["run_id"])

    html_path, md_path = write_reports(runs_root)
    print("\n" + render_markdown_summary(load_runs(runs_root, completed_ids)))
    print(f"Dashboard : {html_path}")
    print(f"Summary   : {md_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir)
    ids = [x.strip() for x in args.runs.split(",") if x.strip()] if args.runs else None
    html_path, md_path = write_reports(runs_root, ids)
    print(render_markdown_summary(load_runs(runs_root, ids)))
    print(f"Generated: {html_path} and {md_path}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    run_dir = Path(args.runs_dir) / args.run_id
    if not run_dir.exists():
        run_dir = Path(args.run_id)
    rf = run_dir / "result.json"
    if not rf.is_file():
        print(f"Result not found: {rf}", file=sys.stderr)
        return 1
    r = json.loads(rf.read_text(encoding="utf-8"))
    sc = r["scores"]
    fx = r["forensics"]
    print(f"Run      : {r['run_id']}")
    print(f"Model/ACP: {r['model_id']} via {r['acp']} (thinking={r['thinking']})")
    print(f"Overall  : {sc['overall']}/100  | Wall: {r['total_wall_s']}s | Inputs: {r['interaction']['total_user_inputs']}")
    for k, v in sc["dimensions"].items():
        print(f"  - {k:11}: {v['score']:5.1f}")
    print("\nChecks:")
    for c in r["probe"]["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['label']} :: {c['detail']}")
    print("\nllama-swap Forensics:")
    print(
        f"  reqs={fx.get('engine_requests_count')} warm_cache={fx.get('mean_warm_cache_pct')}% "
        f"decode={fx.get('mean_decode_tps')} t/s draft={fx.get('mean_draft_accept_pct')}% "
        f"gpu_wh={fx.get('gpu_wh')} peak_vram={fx.get('peak_vram_mib')} MiB"
    )
    for a in fx.get("anomalies") or []:
        print(f"  [ANOMALY] {a}")
    return 0


def _apply_blind_verdict(run_dir: Path, verdict: dict) -> None:
    (run_dir / "blind_judge.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    rf = run_dir / "result.json"
    if not rf.is_file():
        return
    r = json.loads(rf.read_text(encoding="utf-8"))
    det = float(r["scores"]["dimensions"]["creativity"]["detail"]["deterministic_score"])
    j_creat = verdict.get("creativity_score")
    if isinstance(j_creat, (int, float)):
        r["scores"]["dimensions"]["creativity"]["score"] = round(0.5 * det + 0.5 * float(j_creat), 2)
    r["scores"]["dimensions"]["creativity"]["detail"]["blind_judge"] = verdict
    r["blind_judge"] = verdict
    w = r["scores"]["weights"]
    d = r["scores"]["dimensions"]
    r["scores"]["overall"] = round(sum(d[k]["score"] * w[k] for k in w), 2)
    r["scores"]["workflow_score"] = round(
        (
            d["functional"]["score"] * w["functional"]
            + d["autonomy"]["score"] * w["autonomy"]
            + d["design"]["score"] * w["design"]
            + d["creativity"]["score"] * w["creativity"]
        )
        / (1.0 - w["engine"]),
        2,
    )
    rf.write_text(json.dumps(r, indent=2), encoding="utf-8")


def cmd_judge(args: argparse.Namespace) -> int:
    runs_root = Path(args.runs_dir)
    if args.panel_scenario:
        run_dirs = []
        for rf in sorted(runs_root.glob("*/result.json")):
            r = json.loads(rf.read_text(encoding="utf-8"))
            if r.get("scenario", {}).get("id") != args.panel_scenario:
                continue
            if args.exclude_tag and args.exclude_tag in rf.parent.name:
                continue
            if args.include_tag and args.include_tag not in rf.parent.name:
                continue
            run_dirs.append(rf.parent)
        if not run_dirs:
            print(f"No runs found for scenario={args.panel_scenario}", file=sys.stderr)
            return 1
        panel = run_blind_judge_panel(run_dirs, judge_model=args.judge_model)
        out_path = runs_root / f"blind_panel_{args.panel_scenario}.json"
        out_path.write_text(json.dumps(panel, indent=2), encoding="utf-8")
        if args.apply:
            for rd in run_dirs:
                v = panel["runs"].get(rd.name)
                if v:
                    _apply_blind_verdict(rd, v)
            write_reports(runs_root)
        print(json.dumps(panel, indent=2))
        return 0

    if not args.run_id:
        print("Specify a run_id or --panel-scenario <scenario_id>", file=sys.stderr)
        return 1
    run_dir = runs_root / args.run_id
    if not run_dir.exists():
        run_dir = Path(args.run_id)
    bundle = run_dir / "judge_bundle.json"
    if not bundle.is_file():
        print(f"Missing judge_bundle.json in {run_dir}", file=sys.stderr)
        return 1
    if args.judge_url:
        key = args.judge_key or read_api_key(args.api_key_file)
        verdict = run_blind_judge(bundle, base_url=args.judge_url, model=args.judge_model, api_key=key)
    else:
        panel = run_blind_judge_panel([run_dir], judge_model=args.judge_model)
        verdict = panel["runs"].get(run_dir.name, {})
    _apply_blind_verdict(run_dir, verdict)
    write_reports(runs_root)
    print(json.dumps(verdict, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="devbench", description="Interactive Multi-ACP Local Model Workflow Benchmark")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama-swap OpenAI base URL")
    p.add_argument("--api-key-file", default=None, help="Path to llama-swap API key file")
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="Directory for run artifacts and reports")

    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Verify ACP agents, Bun, Chrome, and llama-swap telemetry endpoints")
    sub.add_parser("list", help="List available scenarios, ACP adapters, and live llama-swap models")

    pr = sub.add_parser("run", help="Run one or more (scenario, model, acp) workflow benchmarks")
    pr.add_argument("--models", required=True, help="Comma-separated model IDs (e.g. glimmer-1.5-30b,nemochonk-95b,qwen4-35b-a3b)")
    pr.add_argument("--with-ref", action="store_true", help=f"Also run hosted frontier reference baseline ({DEFAULT_REFERENCE_MODEL})")
    pr.add_argument("--ref-model", default=DEFAULT_REFERENCE_MODEL, help="Hosted reference model ID used with --with-ref")
    pr.add_argument("--acps", default="omp", help="Comma-separated ACP adapters: omp,opencode,custom")
    pr.add_argument("--scenario", default="incident-warroom", help="Comma-separated scenario IDs")
    pr.add_argument("--thinking", default="medium", help="Thinking effort for omp (off|low|medium|high)")
    pr.add_argument("--acp-cmd", default="", help="Custom ACP command when using --acps custom")
    pr.add_argument("--turn-timeout", type=float, default=600.0, help="Seconds per ACP turn")
    pr.add_argument("--max-clarifications", type=int, default=2, help="Max clarification rounds")
    pr.add_argument("--max-recovery", type=int, default=2, help="Max bug-fix recovery nudges")
    pr.add_argument("--skip-pivot", action="store_true", help="Run Turn 1 only (quick smoke mode)")
    pr.add_argument("--no-telemetry", action="store_true", help="Disable llama-swap telemetry attachment")
    pr.add_argument("--ssh-audit", default=None, help="Optional SSH host (e.g. user@gpu-host) to capture journalctl")
    pr.add_argument("--user-mode", choices=["dynamic", "kb", "human"], default="dynamic", help="Simulated developer reply mode: dynamic (LLM persona via omp -p or HTTP, falls back to KB), kb (offline deterministic), or human (live interactive stdin)")
    pr.add_argument("--user-llm-url", default="", help="Optional OpenAI-compatible HTTP URL for dynamic simulated developer (if empty, uses `omp -p --no-tools --model <user-llm-model>`)")
    pr.add_argument("--user-llm-model", default=DEFAULT_REFERENCE_MODEL, help=f"Model ID for dynamic simulated developer (default: {DEFAULT_REFERENCE_MODEL})")
    pr.add_argument("--judge-url", default="", help="Optional OpenAI-compatible URL for blind LLM-as-Judge")
    pr.add_argument("--judge-model", default="", help="Optional model ID for blind LLM-as-Judge")
    pr.add_argument("--taste-skill", action="store_true", help="Attach isolated Taste Skill v2.6 to workspace (auto-on for design-studio)")
    pr.add_argument("--tag", default="", help="Optional run tag suffix")

    prep = sub.add_parser("report", help="Regenerate HTML dashboard and Markdown leaderboard")
    prep.add_argument("--runs", default="", help="Optional comma-separated run IDs to include")

    pin = sub.add_parser("inspect", help="Inspect a completed run in the terminal")
    pin.add_argument("run_id", help="Run directory name or path")

    pj = sub.add_parser("judge", help="Run vision-assisted blind LLM-as-Judge on one run or a comparative scenario panel")
    pj.add_argument("run_id", nargs="?", default="", help="Run directory name or path (omit when using --panel-scenario)")
    pj.add_argument("--panel-scenario", default="", help="Blind-compare all runs of a scenario side-by-side with rendered screenshots")
    pj.add_argument("--include-tag", default="", help="Only include runs whose run_id contains this substring")
    pj.add_argument("--exclude-tag", default="", help="Exclude runs whose run_id contains this substring")
    pj.add_argument("--apply", action="store_true", help="Apply blind panel creativity scores into result.json & report.html")
    pj.add_argument("--judge-url", default="", help="Optional OpenAI-compatible base URL (omit to use omp -p vision judge)")
    pj.add_argument("--judge-model", default="stencil/google/gemini-4-neon", help="Judge model ID (default: stencil/google/gemini-4-neon)")
    pj.add_argument("--judge-key", default="", help="Judge API key (defaults to llama-swap key)")

    args = p.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "list": cmd_list,
        "run": cmd_run,
        "report": cmd_report,
        "inspect": cmd_inspect,
        "judge": cmd_judge,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
