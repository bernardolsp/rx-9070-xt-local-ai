"""End-to-end single & matrix benchmark orchestrator for DevBench."""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from devbench_pkg.adapters import build_adapter, is_hosted_reference, open_acp_session, read_api_key
from devbench_pkg.grader import compute_scores, export_blind_judge_bundle, run_blind_judge
from devbench_pkg.sim_user import run_simulated_session
from devbench_pkg.telemetry import LlamaSwapCollector
from scenarios import get_scenario


@dataclass
class RunConfig:
    scenario_id: str
    model_id: str
    acp: str = "omp"
    thinking: str = "medium"
    base_url: str = "http://127.0.0.1:18081/v1"
    api_key_file: str | None = None
    custom_acp_cmd: str = ""
    runs_root: Path = Path("devbench/runs")
    turn_timeout_s: float = 600.0
    max_clarifications: int = 2
    max_recovery_turns: int = 2
    skip_pivot: bool = False
    enable_telemetry: bool = True
    ssh_audit_host: str | None = None
    user_mode: str = "dynamic"  # dynamic | kb | human
    user_llm_url: str = ""
    user_llm_model: str = "stencil/deepseek/deepseek-v4.1-flash"
    user_llm_key: str = ""
    judge_url: str = ""
    judge_model: str = ""
    judge_key: str = ""
    taste_skill: bool = False
    tag: str = ""


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-")[:48]


def _attach_taste_skill(workspace: Path, log: Any) -> bool:
    """Attach isolated Taste Skill v2.6 into the run workspace without modifying user ~/.omp or ~/.agents."""
    import shutil

    skill_src = Path(__file__).resolve().parent.parent / "skills" / "taste-skill"
    if not (skill_src / "SKILL.md").exists():
        log(f"TasteSkill: not found at {skill_src} (run devbench/scripts/fetch_taste_skill.sh)")
        return False

    ws_skill_dir = workspace / ".agents" / "skills" / "design-taste-frontend"
    ws_skill_dir.parent.mkdir(parents=True, exist_ok=True)
    if ws_skill_dir.exists() or ws_skill_dir.is_symlink():
        if ws_skill_dir.is_symlink():
            ws_skill_dir.unlink()
        else:
            shutil.rmtree(ws_skill_dir)
    # Symlink keeps workspace fast & lightweight while readable by omp, opencode, and custom ACPs
    ws_skill_dir.symlink_to(skill_src)

    agents_md = workspace / "AGENTS.md"
    agents_md.write_text(
        "# Design Craft & Taste Skill v2.6 (`design-taste-frontend`)\n\n"
        "Before designing or building any frontend UI in this workspace, read and apply:\n"
        "- `.agents/skills/design-taste-frontend/SKILL.md`\n"
        "- `.agents/skills/design-taste-frontend/references/writing.md` (if present)\n\n"
        "Key rules for interactive web tools/dashboards:\n"
        "- Start inside the working task with a real example; pair controls directly beside live effects.\n"
        "- Use space deliberately. Skip decorative rules, invented marks, routine arrows, eyebrows,\n"
        "  uppercase mono spam labels, generic card trios, noisy badges, preset purple/neon, and glow.\n"
        "- Take color from material/light; reserve cream for visible surfaces; keep text crisp and readable.\n"
        "- Group labels, values, and units cleanly; verify layout on both desktop (1440px) and mobile (390px).\n",
        encoding="utf-8",
    )

    # Exclude injected skill harness files from git diff / changes.patch so grading sees only model code
    git_exclude = workspace / ".git" / "info" / "exclude"
    if git_exclude.parent.exists():
        existing = git_exclude.read_text(encoding="utf-8") if git_exclude.exists() else ""
        additions = ["/.agents/", "/AGENTS.md", "/.taste-skill/"]
        with git_exclude.open("a", encoding="utf-8") as fh:
            for item in additions:
                if item not in existing:
                    fh.write(f"\n{item}\n")

    log("TasteSkill: attached isolated Taste Skill v2.6 (.agents/skills/design-taste-frontend + AGENTS.md)")
    return True


def _prewarm_local_model(base_url: str, api_key: str, model_id: str, log: Any) -> float:
    """Trigger llama-swap model load before Turn 1 timer starts so cold swap time doesn't truncate Turn 1."""
    import urllib.request

    bare_model = model_id.split("/", 1)[-1]
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": bare_model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "stream": False,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.monotonic()
    log(f"Pre-warm : loading {bare_model} via llama-swap before Turn 1 timer...")
    try:
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=240) as resp:
            resp.read()
        dt = time.monotonic() - t0
        log(f"Pre-warm : {bare_model} ready in {dt:.1f}s")
        return dt
    except Exception as exc:
        dt = time.monotonic() - t0
        log(f"Pre-warm : warning after {dt:.1f}s ({exc}); continuing anyway")
        return dt


def _aggregate_acp_usage(turns: list[Any]) -> dict[str, int]:
    totals = {"inputTokens": 0, "outputTokens": 0, "cachedReadTokens": 0, "totalTokens": 0}
    for t in turns:
        u = getattr(t, "usage", None) or {}
        for k in totals:
            totals[k] += int(u.get(k) or 0)
    return totals


def _capture_git_patch(workspace: Path, out_patch: Path) -> dict[str, Any]:
    subprocess.run(["git", "add", "-A"], cwd=str(workspace), check=False)
    diff = subprocess.run(["git", "diff", "--cached"], cwd=str(workspace), capture_output=True, text=True).stdout
    stat = subprocess.run(["git", "diff", "--cached", "--shortstat"], cwd=str(workspace), capture_output=True, text=True).stdout.strip()
    files = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=str(workspace), capture_output=True, text=True).stdout.splitlines()
    # Unstage so working tree stays clean for human inspection
    subprocess.run(["git", "reset", "-q"], cwd=str(workspace), check=False)
    out_patch.write_text(diff, encoding="utf-8")
    return {"shortstat": stat, "files_changed": len(files), "files": files, "patch_bytes": len(diff.encode("utf-8"))}


def execute_run(cfg: RunConfig) -> dict[str, Any]:
    scenario = get_scenario(cfg.scenario_id)
    ts = time.strftime("%Y%m%d-%H%M%S")
    tag_part = f"_{_slug(cfg.tag)}" if cfg.tag else ""
    run_id = f"{ts}_{_slug(cfg.acp)}_{_slug(cfg.model_id)}_{_slug(cfg.scenario_id)}{tag_part}"
    run_dir = cfg.runs_root / run_id
    workspace = run_dir / "workspace"
    screenshots_dir = run_dir / "screenshots"
    telemetry_dir = run_dir / "telemetry"
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = (run_dir / "run.log").open("w", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"=== DevBench Run: {run_id} ===")
    log(f"Scenario : {scenario.title} ({scenario.id})")
    log(f"ACP      : {cfg.acp} | Model: {cfg.model_id} | Thinking: {cfg.thinking}")

    api_key = read_api_key(cfg.api_key_file)
    scenario.prepare_workspace(workspace)

    taste_attached = False
    if cfg.taste_skill or scenario.id == "design-studio":
        taste_attached = _attach_taste_skill(workspace, log)

    adapter = build_adapter(
        acp=cfg.acp,
        model_id=cfg.model_id,
        workspace=workspace,
        run_dir=run_dir,
        base_url=cfg.base_url,
        api_key=api_key,
        thinking=cfg.thinking,
        custom_cmd=cfg.custom_acp_cmd,
    )
    log(f"Adapter  : {adapter.description}")

    is_ref = is_hosted_reference(cfg.model_id)
    cold_load_s = 0.0
    if not is_ref and cfg.enable_telemetry:
        cold_load_s = _prewarm_local_model(cfg.base_url, api_key, cfg.model_id, log)

    collector: LlamaSwapCollector | None = None
    if cfg.enable_telemetry and not is_ref:
        collector = LlamaSwapCollector(
            base_url=cfg.base_url,
            api_key=api_key,
            out_dir=telemetry_dir,
            ssh_host=cfg.ssh_audit_host,
        )
        log(f"Telemetry: attaching to llama-swap at {collector.root_url} (/logs/stream/*, /api/events, /metrics)")
        collector.start()
    elif is_ref:
        log(f"Reference: hosted baseline ({cfg.model_id}) — skipping local llama-swap GPU telemetry")

    wall_start = time.monotonic()
    client = None
    interaction = None
    run_error = ""
    try:
        client = open_acp_session(adapter, workspace, run_dir / "acp_wire.jsonl")
        log(f"ACP Ready: agent={client.agent_info.get('name')} v{client.agent_info.get('version')} session={client.session_id}")
        interaction = run_simulated_session(
            client=client,
            scenario=scenario,
            workspace=workspace,
            screenshots_dir=screenshots_dir,
            turn_timeout=cfg.turn_timeout_s,
            max_clarifications=cfg.max_clarifications,
            max_recovery_turns=cfg.max_recovery_turns,
            skip_pivot=cfg.skip_pivot,
            user_mode=cfg.user_mode,
            user_llm_url=cfg.user_llm_url,
            user_llm_model=cfg.user_llm_model,
            user_llm_key=cfg.user_llm_key or api_key,
            log=log,
        )
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        log(f"ERROR during run: {run_error}")
    finally:
        if client is not None:
            client.close()

    total_wall_s = time.monotonic() - wall_start
    acp_usage = _aggregate_acp_usage(interaction.turns) if interaction else {}

    if collector is not None:
        forensics = collector.stop_and_analyze(acp_usage_totals=acp_usage)
    else:
        forensics = {"telemetry_disabled": True, "is_reference": is_ref}

    git_summary = _capture_git_patch(workspace, run_dir / "changes.patch")

    # Ensure we always have a probe report even on early error
    if interaction is None:
        from devbench_pkg.sim_user import InteractionResult
        interaction = InteractionResult()
        probe = scenario.run_probe(workspace, full=True, screenshots_dir=screenshots_dir)
    else:
        probe = interaction.final_probe or scenario.run_probe(workspace, full=True, screenshots_dir=screenshots_dir)

    bundle_path = export_blind_judge_bundle(
        run_dir=run_dir,
        workspace=workspace,
        scenario_title=scenario.title,
        interaction=interaction,
        probe=probe,
    )

    blind_judge = None
    if cfg.judge_url and cfg.judge_model:
        try:
            log(f"Blind Judge: scoring bundle with {cfg.judge_model}...")
            blind_judge = run_blind_judge(
                bundle_path,
                base_url=cfg.judge_url,
                model=cfg.judge_model,
                api_key=cfg.judge_key or api_key,
            )
            (run_dir / "blind_judge.json").write_text(json.dumps(blind_judge, indent=2), encoding="utf-8")
        except Exception as exc:
            log(f"Blind Judge failed (non-fatal): {exc}")

    scores = compute_scores(
        interaction=interaction,
        probe=probe,
        forensics=forensics,
        total_wall_s=total_wall_s,
        blind_judge=blind_judge,
    )

    result = {
        "run_id": run_id,
        "timestamp": ts,
        "scenario": {"id": scenario.id, "title": scenario.title},
        "acp": cfg.acp,
        "adapter_description": adapter.description,
        "agent_info": client.agent_info if client else {},
        "model_id": cfg.model_id,
        "is_reference": is_ref,
        "thinking": cfg.thinking,
        "taste_skill": taste_attached,
        "run_error": run_error,
        "cold_load_s": round(cold_load_s, 2),
        "total_wall_s": round(total_wall_s, 2),
        "acp_usage": acp_usage,
        "git": git_summary,
        "interaction": interaction.to_dict(),
        "probe": probe.to_dict(),
        "forensics": forensics,
        "scores": scores,
        "run_dir": str(run_dir),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    log(
        f"=== DONE {run_id}: OVERALL {scores['overall']}/100 "
        f"(Func {scores['dimensions']['functional']['score']}, "
        f"Auto {scores['dimensions']['autonomy']['score']}, "
        f"Design {scores['dimensions']['design']['score']}, "
        f"Creative {scores['dimensions']['creativity']['score']}, "
        f"Engine {scores['dimensions']['engine']['score']}) "
        f"| Inputs={interaction.total_user_inputs} | Wall={total_wall_s:.1f}s ==="
    )
    log_file.close()
    return result
