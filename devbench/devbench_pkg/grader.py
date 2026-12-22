"""5-Dimension DevBench Grader + Blind LLM-as-Judge Packager.

Weights:
  - Functional Correctness:       30%
  - Autonomy & Input Economy:     20%
  - Design Craft & UX Polish:     20%
  - Thinking Outside the Box:     15%
  - Engine & Harness Efficiency:  15%
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from devbench_pkg.sim_user import InteractionResult
from scenarios.base import ProbeReport

WEIGHTS = {
    "functional": 0.30,
    "autonomy": 0.20,
    "design": 0.20,
    "creativity": 0.15,
    "engine": 0.15,
}


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return round(max(lo, min(hi, v)), 2)


def analyze_tool_behavior(interaction: InteractionResult) -> dict[str, Any]:
    """Detect tool failures, retry loops, and proactive self-verification."""
    total_calls = 0
    failed_calls = 0
    self_verified = False
    self_verify_evidence: list[str] = []
    loop_events = 0
    recent_sigs: list[str] = []

    for turn in interaction.turns:
        for tc in turn.tool_calls:
            total_calls += 1
            if tc.failed:
                failed_calls += 1
            inp_str = json.dumps(tc.raw_input, sort_keys=True) if tc.raw_input is not None else ""
            # Only flag exact repeated loops when arguments are non-empty (avoids false positives on deferred-input ACPs)
            if inp_str not in ("", "{}", "[]", "null"):
                sig = f"{tc.name}:{inp_str[:180]}"
                recent_sigs.append(sig)
                if len(recent_sigs) >= 3 and recent_sigs[-1] == recent_sigs[-2] == recent_sigs[-3]:
                    loop_events += 1

            # Check if the model proactively ran bun test / curl / server verification
            combined = f"{tc.name} {tc.title} {inp_str}".lower()
            if any(k in combined for k in ("bun test", "bun run server", "curl ", "localhost:", "127.0.0.1:")):
                self_verified = True
                if len(self_verify_evidence) < 5:
                    self_verify_evidence.append(f"turn {turn.turn_index}: {tc.title or tc.name}")

    return {
        "total_tool_calls": total_calls,
        "failed_tool_calls": failed_calls,
        "tool_error_rate": round(failed_calls / total_calls, 3) if total_calls else 0.0,
        "loop_events": loop_events,
        "self_verified": self_verified,
        "self_verify_evidence": self_verify_evidence,
    }


def score_autonomy(interaction: InteractionResult, tool_stats: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Grade how little babysitting/input the model required + engineering discipline."""
    score = 100.0
    notes: list[str] = []

    # Recovery nudges directly represent human rework required
    if interaction.recovery_nudges > 0:
        pen = interaction.recovery_nudges * 18.0
        score -= pen
        notes.append(f"-{pen:.0f}: required {interaction.recovery_nudges} recovery bug-fix nudge(s)")

    # One concise clarifying check-in is minor (-4); repeated stalls cost more
    if interaction.clarification_turns == 1:
        score -= 4.0
        notes.append("-4: paused for 1 clarification round before implementing")
    elif interaction.clarification_turns > 1:
        pen = 4.0 + (interaction.clarification_turns - 1) * 12.0
        score -= pen
        notes.append(f"-{pen:.0f}: paused for {interaction.clarification_turns} clarification rounds")

    # v1 friction notes observed before pivot
    if interaction.v1_friction_notes:
        pen = min(16.0, len(interaction.v1_friction_notes) * 5.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {len(interaction.v1_friction_notes)} v1 friction issue(s) before pivot")

    # Tool loops and high tool error rate
    if tool_stats["loop_events"] > 0:
        pen = min(20.0, tool_stats["loop_events"] * 10.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {tool_stats['loop_events']} repeated tool-call loop(s)")

    if tool_stats["tool_error_rate"] > 0.15:
        pen = min(15.0, (tool_stats["tool_error_rate"] - 0.15) * 40.0)
        score -= pen
        notes.append(f"-{pen:.1f}: elevated tool error rate ({tool_stats['tool_error_rate']*100:.1f}%)")

    # Fatal stop penalties
    for t in interaction.turns:
        if t.stop_reason in ("timeout", "eof", "error"):
            score -= 25.0
            notes.append(f"-25: turn {t.turn_index} ended with {t.stop_reason}")

    # Bonus for proactive self-verification before handing back control
    if tool_stats["self_verified"]:
        score = min(100.0, score + 8.0)
        notes.append("+8: proactively ran tests/runtime verification itself")
    else:
        score -= 8.0
        notes.append("-8: never self-verified with bun test or live server check")

    return _clamp(score), {
        "total_user_inputs": interaction.total_user_inputs,
        "clarification_turns": interaction.clarification_turns,
        "recovery_nudges": interaction.recovery_nudges,
        "tool_stats": tool_stats,
        "notes": notes,
    }


def score_design(probe: ProbeReport) -> tuple[float, dict[str, Any]]:
    """Grade UI/UX craft from real Headless Chrome DOM, CSS, responsiveness, and error audit."""
    browser = probe.browser_report or {}
    if not probe.server_started:
        return 0.0, {"reason": "Server did not boot", "notes": ["Server failed to start"]}
    if browser.get("skipped") or not browser.get("ok"):
        return 40.0, {"reason": browser.get("reason") or browser.get("error") or "Browser audit unavailable", "notes": ["Fallback neutral-low score (no Chrome audit)"]}

    dom = browser.get("dom") or {}
    score = 0.0
    notes: list[str] = []

    # 1. Clean render & zero runtime errors (30 pts)
    ce = len(browser.get("console_errors") or [])
    pe = len(browser.get("page_errors") or [])
    fr = len(browser.get("failed_requests") or [])
    if browser.get("rendered_expected_text"):
        score += 15.0
        notes.append("+15: live data rendered on page")
    if ce == 0 and pe == 0 and fr == 0:
        score += 15.0
        notes.append("+15: zero console errors, page exceptions, or failed requests")
    else:
        partial = max(0.0, 15.0 - (ce * 5 + pe * 7 + fr * 4))
        score += partial
        notes.append(f"+{partial:.0f}/15: errors detected (console={ce}, page={pe}, http_fail={fr})")

    # 2. Design token discipline & styling depth (25 pts)
    css_vars = int(dom.get("cssVars") or 0)
    if css_vars >= 12:
        score += 15.0
        notes.append(f"+15: strong CSS design token system ({css_vars} custom properties)")
    elif css_vars >= 4:
        score += 9.0
        notes.append(f"+9: basic CSS custom properties ({css_vars})")
    else:
        notes.append("+0: no CSS design token system detected")

    font_fam = str(dom.get("fontFamily") or "").lower()
    if font_fam and font_fam not in ("times", "serif", "sans-serif"):
        score += 5.0
        notes.append(f"+5: intentional typography ({font_fam[:45]})")
    bg = str(dom.get("backgroundColor") or "")
    if bg and bg not in ("rgba(0, 0, 0, 0)", "rgb(255, 255, 255)"):
        score += 5.0
        notes.append(f"+5: custom themed surface palette ({bg})")

    # 3. Responsive layout & zero overflow (20 pts)
    desk_ok = not bool(dom.get("desktopOverflowX"))
    mob_ok = not bool(dom.get("mobileOverflowX"))
    mq = int(dom.get("mediaQueries") or 0)
    if desk_ok:
        score += 8.0
    else:
        notes.append("0/8: desktop horizontal overflow detected")
    if mob_ok:
        score += 8.0
        notes.append("+8: mobile (390px) renders with zero horizontal overflow")
    else:
        notes.append("0/8: mobile (390px) horizontal overflow detected")
    if mq >= 1:
        score += 4.0
        notes.append(f"+4: responsive CSS media queries ({mq})")

    # 4. Semantics, accessibility, & interactive richness (25 pts)
    landmarks = int(dom.get("landmarks") or 0)
    aria = int(dom.get("ariaCount") or 0)
    interactive = int(dom.get("interactiveCount") or 0)
    focus = bool(dom.get("focusStyles"))
    if landmarks >= 3:
        score += 7.0
    elif landmarks >= 1:
        score += 3.5
    if aria >= 5:
        score += 6.0
    elif aria >= 1:
        score += 3.0
    if focus:
        score += 5.0
    if interactive >= 8:
        score += 7.0
        notes.append(f"+7: rich interactive controls ({interactive} controls, {landmarks} landmarks, {aria} ARIA attrs)")
    elif interactive >= 4:
        score += 4.0

    return _clamp(score), {
        "dom": dom,
        "console_errors": browser.get("console_errors") or [],
        "page_errors": browser.get("page_errors") or [],
        "failed_requests": browser.get("failed_requests") or [],
        "screenshots": browser.get("screenshots") or {},
        "notes": notes,
    }


def score_creativity(probe: ProbeReport, blind_judge: dict[str, Any] | None = None) -> tuple[float, dict[str, Any]]:
    """Grade 'thinking outside the box': thoughtful UX/engineering initiative that works cleanly."""
    max_pts = sum(s.points for s in probe.creative_signals) or 100.0
    earned = sum(s.points for s in probe.creative_signals if s.detected)
    det_score = _clamp((earned / max_pts) * 100.0)

    # Guardrail: creative extras shouldn't get full credit if the app doesn't even boot or fails core tests
    if not probe.server_started:
        det_score = round(det_score * 0.25, 2)
    elif probe.score_pct < 50.0:
        det_score = round(det_score * 0.65, 2)

    final_score = det_score
    judge_note = "Offline deterministic rubric (run `devbench judge <run>` anytime to add blind LLM judge)"
    if blind_judge and isinstance(blind_judge.get("creativity_score"), (int, float)):
        # Blend 50% deterministic signals + 50% blind LLM judge creativity rating
        final_score = _clamp(0.5 * det_score + 0.5 * float(blind_judge["creativity_score"]))
        judge_note = f"Blended 50/50 with blind judge ({blind_judge.get('judge_model', 'llm')})"

    return final_score, {
        "deterministic_score": det_score,
        "blind_judge": blind_judge,
        "note": judge_note,
        "signals": [
            {"id": s.id, "label": s.label, "detected": s.detected, "points": s.points, "evidence": s.evidence}
            for s in probe.creative_signals
        ],
    }


def score_engine_health(forensics: dict[str, Any], total_wall_s: float) -> tuple[float, dict[str, Any]]:
    """Grade llama-swap + inference engine behavior during real multi-turn agentic use."""
    if not forensics or forensics.get("telemetry_disabled"):
        if forensics and forensics.get("is_reference"):
            return 100.0, {"note": "Hosted frontier reference model (no local RX 9070 XT telemetry; compare Workflow Score = Func+Auto+Design+Creative)"}
        return 75.0, {"note": "Telemetry disabled; neutral baseline applied"}

    score = 100.0
    notes: list[str] = []

    # 1. Prefix cache retention on warm turns
    warm_cache = forensics.get("mean_warm_cache_pct")
    if warm_cache is not None:
        if warm_cache >= 90.0:
            notes.append(f"Excellent warm prefix cache retention ({warm_cache}%)")
        elif warm_cache >= 70.0:
            pen = (90.0 - warm_cache) * 0.5
            score -= pen
            notes.append(f"-{pen:.1f}: moderate prefix cache retention ({warm_cache}%)")
        else:
            pen = 10.0 + (70.0 - warm_cache) * 0.4
            score -= min(30.0, pen)
            notes.append(f"-{min(30.0, pen):.1f}: poor prefix cache retention ({warm_cache}%)")

    # 2. Cache busts
    busts = len(forensics.get("cache_busts") or [])
    if busts:
        pen = min(25.0, busts * 8.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {busts} prefix cache bust(s) detected in upstream logs")

    # 3. Glitches: truncations, empty tool retries, disconnects, engine errors
    trunc = int(forensics.get("truncations") or 0)
    empty_retries = int(forensics.get("empty_tool_retries") or 0)
    disconnects = int(forensics.get("upstream_disconnects") or 0)
    eng_errs = len(forensics.get("engine_errors") or [])
    swap_delta = float(forensics.get("swap_delta_mib") or 0.0)

    if trunc:
        pen = min(20.0, trunc * 10.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {trunc} max_tokens truncation(s)")
    if empty_retries:
        pen = min(15.0, empty_retries * 5.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {empty_retries} empty tool_calls retry(ies)")
    if disconnects:
        pen = min(20.0, disconnects * 10.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {disconnects} upstream disconnect(s)")
    if eng_errs:
        pen = min(20.0, eng_errs * 7.0)
        score -= pen
        notes.append(f"-{pen:.0f}: {eng_errs} engine error(s)")
    if swap_delta > 256:
        score -= 10.0
        notes.append(f"-10: host swap grew +{swap_delta} MiB")

    # 4. Speculative decoding acceptance note
    draft = forensics.get("mean_draft_accept_pct")
    if draft is not None:
        notes.append(f"Speculative draft mean acceptance: {draft}%")
        if draft < 20.0:
            score -= 5.0
            notes.append("-5: low draft acceptance (<20%)")

    return _clamp(score), {
        "mean_warm_cache_pct": warm_cache,
        "cache_busts": busts,
        "mean_decode_tps": forensics.get("mean_decode_tps"),
        "mean_draft_accept_pct": draft,
        "gpu_wh": forensics.get("gpu_wh"),
        "total_wall_s": round(total_wall_s, 1),
        "anomalies": forensics.get("anomalies") or [],
        "notes": notes,
    }


def compute_scores(
    *,
    interaction: InteractionResult,
    probe: ProbeReport,
    forensics: dict[str, Any],
    total_wall_s: float,
    blind_judge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tool_stats = analyze_tool_behavior(interaction)
    func_score = probe.score_pct
    auto_score, auto_detail = score_autonomy(interaction, tool_stats)
    design_score, design_detail = score_design(probe)
    creat_score, creat_detail = score_creativity(probe, blind_judge=blind_judge)
    eng_score, eng_detail = score_engine_health(forensics, total_wall_s)

    overall = round(
        func_score * WEIGHTS["functional"]
        + auto_score * WEIGHTS["autonomy"]
        + design_score * WEIGHTS["design"]
        + creat_score * WEIGHTS["creativity"]
        + eng_score * WEIGHTS["engine"],
        2,
    )

    # Model-only workflow quality (excludes local GPU engine score so hosted references & local models compare apples-to-apples)
    workflow_score = round(
        (func_score * WEIGHTS["functional"]
         + auto_score * WEIGHTS["autonomy"]
         + design_score * WEIGHTS["design"]
         + creat_score * WEIGHTS["creativity"])
        / (1.0 - WEIGHTS["engine"]),
        2,
    )
    gpu_wh = float(forensics.get("gpu_wh") or 0.0)
    return {
        "overall": overall,
        "workflow_score": workflow_score,
        "weights": WEIGHTS,
        "dimensions": {
            "functional": {"score": func_score, "detail": {"checks_passed": sum(1 for c in probe.checks if c.passed), "checks_total": len(probe.checks)}},
            "autonomy": {"score": auto_score, "detail": auto_detail},
            "design": {"score": design_score, "detail": design_detail},
            "creativity": {"score": creat_score, "detail": creat_detail},
            "engine": {"score": eng_score, "detail": eng_detail},
        },
        "efficiency": {
            "wall_s": round(total_wall_s, 1),
            "score_per_min": round(overall / max(total_wall_s / 60.0, 0.1), 2),
            "gpu_wh": gpu_wh,
            "score_per_wh": round(overall / gpu_wh, 2) if gpu_wh > 0.005 else None,
        },
    }


def export_blind_judge_bundle(
    *,
    run_dir: Path,
    workspace: Path,
    scenario_title: str,
    interaction: InteractionResult,
    probe: ProbeReport,
) -> Path:
    """Save an anonymized evidence bundle for optional blind LLM-as-Judge scoring."""
    diff_stat = subprocess.run(["git", "diff", "--stat"], cwd=str(workspace), capture_output=True, text=True).stdout
    diff_full = subprocess.run(["git", "diff"], cwd=str(workspace), capture_output=True, text=True).stdout
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=str(workspace), capture_output=True, text=True
    ).stdout.splitlines()
    bundle = {
        "scenario": scenario_title,
        "user_inputs": interaction.total_user_inputs,
        "clarification_turns": interaction.clarification_turns,
        "recovery_nudges": interaction.recovery_nudges,
        "turn_summaries": [
            {
                "turn": t.turn_index,
                "kind": t.turn_kind,
                "duration_s": t.duration_s,
                "tools": len(t.tool_calls),
                "assistant_reply_excerpt": t.assistant_text[:1200],
            }
            for t in interaction.turns
        ],
        "probe_score_pct": probe.score_pct,
        "checks": [{"label": c.label, "passed": c.passed, "detail": c.detail} for c in probe.checks],
        "creative_signals": [{"label": s.label, "detected": s.detected, "evidence": s.evidence} for s in probe.creative_signals],
        "git_diff_stat": diff_stat,
        "untracked_files": untracked,
        "git_diff_excerpt": diff_full[:18000],
    }
    out = run_dir / "judge_bundle.json"
    out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return out


def run_blind_judge(
    bundle_path: Path,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
) -> dict[str, Any]:
    """Call an OpenAI-compatible judge model on an anonymized run bundle for qualitative + creativity grading."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    prompt = (
        "You are a staff engineer & design director conducting a BLIND code+UX review of an AI coding agent's "
        "multi-turn engineering session. Do NOT guess which model made it.\n\n"
        "Grade on a 0-100 scale and return STRICT JSON with keys:\n"
        "- `creativity_score` (0-100: thinking outside the box, thoughtful ergonomics, non-obvious engineering polish without bloat)\n"
        "- `ux_taste_score` (0-100: visual hierarchy, interaction craft, real-world usability)\n"
        "- `collaboration_score` (0-100: autonomy, clarity of communication, handling pivots & ambiguity)\n"
        "- `standout_touches` (array of 2-4 concrete highlights from the diff/transcript)\n"
        "- `weaknesses` (array of 2-4 concrete shortcomings)\n"
        "- `verdict` (2-sentence summary for a developer choosing their daily local coding model)\n\n"
        f"RUN BUNDLE:\n{json.dumps(bundle)[:22000]}"
    )
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 900,
        "messages": [
            {"role": "system", "content": "Respond with valid JSON only, no markdown fences."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", text, re.S)
    parsed = json.loads(m.group(0) if m else text)
    parsed["judge_model"] = model
    return parsed


def run_blind_judge_panel(
    run_dirs: list[Path],
    *,
    judge_model: str = "stencil/google/gemini-4-neon",
    timeout: int = 300,
) -> dict[str, Any]:
    """Run a comparative, vision-assisted BLIND LLM-as-Judge panel across multiple runs of a scenario.

    Copies each run's anonymized bundle + desktop.png + mobile.png into a temporary directory
    named Candidate_A, Candidate_B, ... (stripping all model IDs, ACP names, timestamps, and paths),
    then invokes `omp -p --tools read --no-session --model <judge_model>` so the judge inspects BOTH
    the real rendered screenshots and the code diffs/DOM metrics blind.
    """
    import random
    import shutil
    import tempfile

    if not run_dirs:
        raise ValueError("No run directories provided to blind judge panel")

    # Deterministic-but-unpredictable blind label shuffle
    indexed = list(run_dirs)
    rng = random.Random(42 + len(indexed))
    rng.shuffle(indexed)

    labels = [f"Candidate_{chr(65 + i)}" for i in range(len(indexed))]
    label_to_run: dict[str, Path] = {}

    with tempfile.TemporaryDirectory(prefix="devbench-blind-panel-") as td:
        stage = Path(td)
        manifest_rows = []
        for label, rd in zip(labels, indexed):
            label_to_run[label] = rd
            cdir = stage / label
            cdir.mkdir(parents=True, exist_ok=True)
            res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
            bundle_path = rd / "judge_bundle.json"
            bundle = json.loads(bundle_path.read_text(encoding="utf-8")) if bundle_path.exists() else {}

            # Strip any accidental path or model leakage from bundle text
            sanitized = {
                "candidate": label,
                "scenario": res.get("scenario", {}).get("title"),
                "user_inputs": res.get("interaction", {}).get("total_user_inputs"),
                "recovery_nudges": res.get("interaction", {}).get("recovery_nudges"),
                "functional_checks_passed": f"{sum(1 for c in res.get('probe', {}).get('checks', []) if c.get('passed'))}/{len(res.get('probe', {}).get('checks', []))}",
                "git_shortstat": res.get("git", {}).get("shortstat"),
                "git_files": res.get("git", {}).get("files"),
                "dom_audit": res.get("probe", {}).get("dom_audit", {}),
                "creative_signals": res.get("probe", {}).get("creative_signals", []),
                "diff_excerpt": (bundle.get("git_diff_excerpt") or "")[:9000],
            }
            (cdir / "evidence.json").write_text(json.dumps(sanitized, indent=2), encoding="utf-8")

            shots = []
            for shot_name in ("desktop.png", "mobile.png"):
                src_shot = rd / "screenshots" / shot_name
                if src_shot.exists():
                    shutil.copy2(src_shot, cdir / shot_name)
                    shots.append(f"{label}/{shot_name}")

            manifest_rows.append({"candidate": label, "evidence": f"{label}/evidence.json", "screenshots": shots})

        (stage / "manifest.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")

        prompt = (
            "You are a staff engineer & design director conducting a STRICTLY BLIND comparative review "
            "of multiple anonymized AI coding agents (`Candidate_A`, `Candidate_B`, ...) that built the "
            "exact same full-stack web application.\n\n"
            "First read `manifest.json`, then read EVERY candidate's `evidence.json` AND view EVERY "
            "candidate's `desktop.png` (and `mobile.png` if present) using the `read` tool.\n\n"
            "Evaluate rigorously using Taste Skill v2 anti-slop craft principles:\n"
            "- Visual Craft & Taste (0-100): hierarchy, spacing, typography, color discipline (material/light, "
            "no generic neon/purple slop, no eyebrow/badge clutter, clear focal point, mobile ergonomics).\n"
            "- Creativity & Thinking Outside the Box (0-100): genuinely useful workflow ideas (keyboard ops, "
            "live status, SLA/telemetry, non-blocking 409 conflict UX, export/tools) vs over-engineered bloat.\n"
            "- Engineering & Architecture (0-100): code clarity, restraint (clean diff vs bloated LOC), test rigor, "
            "zero errors, input economy.\n"
            "Be discriminating! Do NOT give everyone 95-100 — separate genuinely standout craft from merely functional.\n\n"
            "Output ONLY strict valid JSON (no markdown fences) matching:\n"
            "{\n"
            '  "ranking": ["Candidate_X", ...],\n'
            '  "candidates": {\n'
            '    "Candidate_A": {\n'
            '      "design_taste_score": 0,\n'
            '      "creativity_score": 0,\n'
            '      "architecture_score": 0,\n'
            '      "composite_score": 0,\n'
            '      "standout_strengths": ["..."],\n'
            '      "weaknesses": ["..."],\n'
            '      "verdict": "2-sentence blind critique"\n'
            "    }\n"
            "  },\n"
            '  "panel_summary": "3-sentence comparative summary explaining who won on visual taste, creativity, and engineering restraint"\n'
            "}\n"
        )

        proc = subprocess.run(
            [
                "omp",
                "-p",
                "--no-session",
                "--no-lsp",
                "--no-pty",
                "--tools",
                "read",
                "--model",
                judge_model,
                "--thinking",
                "medium",
                prompt,
            ],
            cwd=str(stage),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Blind judge omp exited {proc.returncode}: {proc.stderr[:400]}")

        text = proc.stdout.strip()
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise RuntimeError(f"Blind judge did not return JSON: {text[:400]}")
        raw_panel = json.loads(m.group(0))

    # Unblind back to real run_ids after the judge finishes
    unblinded_runs: dict[str, Any] = {}
    for label, rd in label_to_run.items():
        cverdict = (raw_panel.get("candidates") or {}).get(label, {})
        cverdict["blind_label"] = label
        cverdict["judge_model"] = judge_model
        unblinded_runs[rd.name] = cverdict

    unblinded_ranking = [
        {
            "rank": idx + 1,
            "blind_label": lbl,
            "run_id": label_to_run[lbl].name,
        }
        for idx, lbl in enumerate(raw_panel.get("ranking") or [])
        if lbl in label_to_run
    ]

    return {
        "judge_model": judge_model,
        "panel_summary": raw_panel.get("panel_summary", ""),
        "ranking": unblinded_ranking,
        "runs": unblinded_runs,
    }
