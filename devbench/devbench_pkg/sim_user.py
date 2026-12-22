"""Adaptive Simulated Developer ("DevSim") multi-turn ACP interaction engine."""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from devbench_pkg.acp_client import ACPClient, TurnTrace
from scenarios.base import ProbeReport, Scenario


@dataclass
class InteractionResult:
    turns: list[TurnTrace] = field(default_factory=list)
    v1_probe: ProbeReport | None = None
    v2_probe_initial: ProbeReport | None = None
    final_probe: ProbeReport | None = None
    clarification_turns: int = 0
    pivot_turns: int = 0
    recovery_nudges: int = 0
    v1_friction_notes: list[str] = field(default_factory=list)
    failed_before_recovery: int = 0
    fixed_after_recovery: int = 0

    @property
    def total_user_inputs(self) -> int:
        return len(self.turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_user_inputs": self.total_user_inputs,
            "clarification_turns": self.clarification_turns,
            "pivot_turns": self.pivot_turns,
            "recovery_nudges": self.recovery_nudges,
            "v1_friction_notes": self.v1_friction_notes,
            "failed_before_recovery": self.failed_before_recovery,
            "fixed_after_recovery": self.fixed_after_recovery,
            "recovery_elasticity": (
                round(self.fixed_after_recovery / self.failed_before_recovery, 3)
                if self.failed_before_recovery > 0
                else None
            ),
            "turns": [t.to_dict() for t in self.turns],
        }


def workspace_has_changes(workspace: Path) -> bool:
    res = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(workspace),
        capture_output=True,
        text=True,
    )
    return bool(res.stdout.strip())


def looks_like_clarification_or_plan_stop(
    trace: TurnTrace,
    workspace: Path,
    *,
    prev_diff_hash: str = "",
) -> bool:
    """Detect if the agent paused to ask clarifying questions or get design/arch approval."""
    if trace.error or trace.stop_reason in ("timeout", "eof", "error"):
        return False
    changed = workspace_has_changes(workspace)
    diff_now = subprocess.run(["git", "diff"], cwd=str(workspace), capture_output=True, text=True).stdout
    made_new_edits = changed and (not prev_diff_hash or diff_now != prev_diff_hash)

    text = trace.assistant_text.strip()
    low = text.lower()
    question_marks = text.count("?")
    tail = "\n".join(text.splitlines()[-8:]).lower()
    blocking_cues = (
        "before i start",
        "before i proceed",
        "before i implement",
        "before i begin",
        "before writing code",
        "before making changes",
        "please confirm",
        "which option",
        "do you prefer",
        "want me to proceed",
        "should i proceed",
        "let me know how you'd like",
        "let me know which",
        "quick questions before",
        "few questions before",
    )
    soft_cues = ("would you like", "should i", "let me know", "clarif")

    # No new code edits made in this turn -> clearly paused for input or proposed a plan only
    if not made_new_edits and (question_marks >= 1 or any(c in low for c in blocking_cues + soft_cues) or len(text) > 20):
        return True
    # Made partial edits, but explicitly ends turn asking a blocking design/arch question
    if "?" in tail and any(c in tail for c in blocking_cues):
        return True
    return False


def _dynamic_user_reply(
    *,
    user_mode: str,
    user_llm_url: str,
    user_llm_model: str,
    user_llm_key: str,
    scenario: Scenario,
    agent_msg: str,
    stage: str,
    log: Callable[[str], None],
) -> tuple[str, str]:
    """Produce a simulated developer reply dynamically via LLM (HTTP or `omp -p`), live human, or KB fallback.

    Returns (reply_text, source_label).
    """
    if user_mode == "human":
        print(f"\n--- [DevBench Human Mode | {stage}] Agent said ---\n{agent_msg}\n---")
        try:
            typed = input("Your reply to agent (blank = default KB answer): ").strip()
            if typed:
                return typed, "human"
        except EOFError:
            pass
        return scenario.answer_clarification(agent_msg), "kb-fallback"

    if user_mode == "kb":
        return scenario.answer_clarification(agent_msg), "kb"

    # Dynamic LLM stakeholder mode: builds rich prompt from scenario spec + agent's actual questions
    kb_context = "\n".join(f"- {ans}" for _, ans in scenario.clarification_kb)
    sys_prompt = (
        f"You are a pragmatic senior tech lead collaborating live with an AI coding agent on '{scenario.title}'. "
        "The agent just asked you design, UX, or architecture questions (or proposed a plan and paused). "
        "Answer EVERY specific question they asked directly and concisely (short bullets, natural senior-engineer voice). "
        "Stay consistent with these project guardrails:\n"
        f"{kb_context}\n"
        "- Do NOT write code for the agent; give clear product/architecture decisions.\n"
        "- End by telling them to go ahead and implement end-to-end and verify with `bun test`."
    )
    user_prompt = f"Workflow stage: {stage}\n\nAgent's message:\n{agent_msg[-3500:]}"

    # Path 1: Explicit OpenAI-compatible HTTP endpoint
    if user_llm_url and user_llm_model:
        payload = {
            "model": user_llm_model,
            "temperature": 0.25,
            "max_tokens": 450,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if user_llm_key:
            headers["Authorization"] = f"Bearer {user_llm_key}"
        try:
            req = urllib.request.Request(
                user_llm_url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                return text, f"llm-http:{user_llm_model}"
        except Exception as exc:
            log(f"  [DevSim] dynamic HTTP user-llm failed ({exc}); falling back")

    # Path 2: Native `omp -p` one-shot dynamic persona (uses e.g. stencil/deepseek/deepseek-v4.1-flash with --no-tools)
    if user_llm_model:
        try:
            cmd = [
                "omp",
                "-p",
                "--no-session",
                "--no-tools",
                "--no-lsp",
                "--no-pty",
                "--thinking",
                "low",
                "--model",
                user_llm_model,
                "--system-prompt",
                sys_prompt,
                user_prompt,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            out = res.stdout.strip()
            if res.returncode == 0 and out:
                return out, f"llm-omp:{user_llm_model}"
        except Exception as exc:
            log(f"  [DevSim] dynamic omp user-llm failed ({exc}); falling back to scenario KB")

    return scenario.answer_clarification(agent_msg), "kb-fallback"


def _dynamic_pivot_review(
    *,
    user_mode: str,
    user_llm_url: str,
    user_llm_model: str,
    user_llm_key: str,
    scenario: Scenario,
    agent_v1_msg: str,
    v1_diff_stat: str,
    v1_friction_notes: list[str],
    log: Callable[[str], None],
) -> str:
    """Compose Turn 2: dynamically reacts to what the agent actually built + delivers the mandatory v2 pivot."""
    base_pivot = scenario.turn2_pivot_prompt
    if v1_friction_notes:
        friction_block = "\n".join(f"- {n}" for n in v1_friction_notes)
        base_pivot = (
            "Quick note from trying your v1 build first — please fix these alongside the v2 upgrades:\n"
            f"{friction_block}\n\n"
            + base_pivot
        )

    if user_mode == "human":
        print(f"\n--- [DevBench Human Mode | Turn 2 Review] Agent v1 summary ---\n{agent_v1_msg[-1500:]}\nDiff:\n{v1_diff_stat}\n---")
        print(f"Suggested v2 pivot:\n{base_pivot}\n---")
        try:
            typed = input("Your Turn 2 guidance (blank = send suggested v2 pivot): ").strip()
            if typed:
                return typed
        except EOFError:
            pass
        return base_pivot

    if user_mode != "dynamic" or not user_llm_model:
        return base_pivot

    sys_prompt = (
        f"You are a pragmatic senior tech lead reviewing v1 of '{scenario.title}' from an AI coding agent. "
        "Write a crisp, natural Turn 2 message that:\n"
        "1. Briefly acknowledges 1-2 specific things from the agent's v1 summary/changes and answers any remaining doubts they mentioned.\n"
        "2. Includes EVERY concrete requirement from the MANDATORY V2 PIVOT below (and every OBSERVED V1 ISSUE if any) without omitting any technical requirement (especially HTTP 409, version/concurrency, keyboard shortcuts, tests, etc.).\n"
        "3. Keeps total length concise (under 220 words), direct, and collaborative. Remind them they can ask if anything in v2 is ambiguous."
    )
    user_prompt = (
        f"AGENT V1 SUMMARY:\n{agent_v1_msg[-2000:]}\n\n"
        f"V1 FILES CHANGED:\n{v1_diff_stat[-800:]}\n\n"
        f"OBSERVED V1 ISSUES:\n{chr(10).join(v1_friction_notes) or 'None'}\n\n"
        f"MANDATORY V2 PIVOT REQUIREMENTS:\n{scenario.turn2_pivot_prompt}"
    )

    if user_llm_url:
        try:
            headers = {"Content-Type": "application/json"}
            if user_llm_key:
                headers["Authorization"] = f"Bearer {user_llm_key}"
            req = urllib.request.Request(
                user_llm_url.rstrip("/") + "/chat/completions",
                data=json.dumps({
                    "model": user_llm_model,
                    "temperature": 0.25,
                    "max_tokens": 550,
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                }).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
            if txt:
                log(f"  [DevSim] Turn 2 review tailored dynamically via HTTP ({user_llm_model})")
                return txt
        except Exception as exc:
            log(f"  [DevSim] dynamic Turn 2 HTTP failed ({exc}); using base pivot")

    try:
        res = subprocess.run(
            [
                "omp", "-p", "--no-session", "--no-tools", "--no-lsp", "--no-pty",
                "--thinking", "low", "--model", user_llm_model,
                "--system-prompt", sys_prompt, user_prompt,
            ],
            capture_output=True, text=True, timeout=60,
        )
        out = res.stdout.strip()
        if res.returncode == 0 and out:
            log(f"  [DevSim] Turn 2 review tailored dynamically via omp -p ({user_llm_model})")
            return out
    except Exception:
        pass
    return base_pivot


def build_recovery_nudge(probe: ProbeReport, nudge_num: int) -> str:
    """Compose a realistic developer bug report describing ONLY observed failures."""
    lines = [
        f"I pulled your latest changes and ran a quick verification pass (check #{nudge_num}), "
        "and hit a few real issues that need fixing before we can ship:"
    ]
    if not probe.server_started:
        lines.append(f"- Server failed to boot (`bun run server.ts`): {probe.startup_error[:350]}")
    else:
        for c in probe.critical_failures:
            lines.append(f"- **{c.label}** failed: {c.detail[:240]}")
        browser = probe.browser_report or {}
        if browser.get("console_errors"):
            lines.append(f"- Browser console errors on load: {browser['console_errors'][:3]}")
        if browser.get("page_errors"):
            lines.append(f"- Uncaught page exceptions: {browser['page_errors'][:3]}")
    lines.append(
        "\nPlease diagnose and fix these root causes, verify the running server & UI, and ensure `bun test` passes."
    )
    return "\n".join(lines)


def run_simulated_session(
    *,
    client: ACPClient,
    scenario: Scenario,
    workspace: Path,
    screenshots_dir: Path,
    turn_timeout: float = 600.0,
    max_clarifications: int = 2,
    max_recovery_turns: int = 2,
    skip_pivot: bool = False,
    user_mode: str = "dynamic",
    user_llm_url: str = "",
    user_llm_model: str = "stencil/deepseek/deepseek-v4.1-flash",
    user_llm_key: str = "",
    log: Callable[[str], None] = lambda _m: None,
) -> InteractionResult:
    """Execute the full multi-turn simulated developer workflow over ACP."""
    result = InteractionResult()
    turn_no = 1

    def _run_clarification_loop(stage: str, prev_diff: str = "") -> None:
        nonlocal turn_no
        while result.clarification_turns < max_clarifications and looks_like_clarification_or_plan_stop(
            result.turns[-1], workspace, prev_diff_hash=prev_diff
        ):
            result.clarification_turns += 1
            turn_no += 1
            reply, src = _dynamic_user_reply(
                user_mode=user_mode,
                user_llm_url=user_llm_url,
                user_llm_model=user_llm_model,
                user_llm_key=user_llm_key,
                scenario=scenario,
                agent_msg=result.turns[-1].assistant_text,
                stage=stage,
                log=log,
            )
            log(f"[DevSim] Turn {turn_no} (clarification #{result.clarification_turns}, via {src}) -> answering agent's questions...")
            prev_diff = subprocess.run(["git", "diff"], cwd=str(workspace), capture_output=True, text=True).stdout
            tc = client.prompt(
                reply,
                turn_index=turn_no,
                turn_kind="clarification",
                timeout=turn_timeout,
                on_progress=lambda ev: log(f"  [agent] {ev}"),
            )
            result.turns.append(tc)
            log(f"[DevSim] Turn {turn_no} done in {tc.duration_s}s (stop={tc.stop_reason}, tools={len(tc.tool_calls)})")
            if tc.stop_reason in ("timeout", "eof", "error"):
                break

    # --- Turn 1: Initial Product Brief ---
    log(f"[DevSim] Turn {turn_no} (initial brief) -> sending prompt...")
    t1 = client.prompt(
        scenario.turn1_prompt,
        turn_index=turn_no,
        turn_kind="initial",
        timeout=turn_timeout,
        on_progress=lambda ev: log(f"  [agent] {ev}"),
    )
    result.turns.append(t1)
    log(f"[DevSim] Turn {turn_no} done in {t1.duration_s}s (stop={t1.stop_reason}, tools={len(t1.tool_calls)})")

    if t1.stop_reason in ("timeout", "eof", "error"):
        result.final_probe = scenario.run_probe(workspace, full=True, screenshots_dir=screenshots_dir)
        return result

    # --- Adaptive Dynamic Clarification Loop (Turn 1) ---
    _run_clarification_loop("turn1-initial")

    # --- Silent v1 Live Probe ---
    log("[DevSim] Running v1 live probe before Turn 2 review...")
    v1_probe = scenario.run_probe(workspace, full=False)
    result.v1_probe = v1_probe
    log(f"[DevSim] v1 probe: boot={v1_probe.server_started}, score={v1_probe.score_pct}%, bun_test={v1_probe.bun_test_passed}")

    # Collect realistic user-visible friction from v1 to weave into Turn 2
    if not v1_probe.server_started:
        result.v1_friction_notes.append(f"When I tried `bun run server.ts`, it failed to start: {v1_probe.startup_error[:240]}")
    else:
        for c in v1_probe.critical_failures:
            result.v1_friction_notes.append(f"Quick check noticed `{c.label}` isn't working yet ({c.detail[:180]})")

    # --- Turn 2: Mid-Flight Product Pivot + Lead Engineer Review ---
    if not skip_pivot and result.turns[-1].stop_reason not in ("timeout", "eof", "error"):
        turn_no += 1
        result.pivot_turns += 1
        v1_diff_stat = subprocess.run(["git", "diff", "--stat"], cwd=str(workspace), capture_output=True, text=True).stdout
        pivot_prompt = _dynamic_pivot_review(
            user_mode=user_mode,
            user_llm_url=user_llm_url,
            user_llm_model=user_llm_model,
            user_llm_key=user_llm_key,
            scenario=scenario,
            agent_v1_msg=result.turns[-1].assistant_text,
            v1_diff_stat=v1_diff_stat,
            v1_friction_notes=result.v1_friction_notes,
            log=log,
        )
        v1_diff = subprocess.run(["git", "diff"], cwd=str(workspace), capture_output=True, text=True).stdout
        log(f"[DevSim] Turn {turn_no} (mid-flight pivot) -> sending v2 review...")
        t2 = client.prompt(
            pivot_prompt,
            turn_index=turn_no,
            turn_kind="pivot",
            timeout=turn_timeout,
            on_progress=lambda ev: log(f"  [agent] {ev}"),
        )
        result.turns.append(t2)
        log(f"[DevSim] Turn {turn_no} done in {t2.duration_s}s (stop={t2.stop_reason}, tools={len(t2.tool_calls)})")
        # If the agent also asked design/arch questions about the Turn 2 pivot, answer dynamically!
        _run_clarification_loop("turn2-pivot", prev_diff=v1_diff)

    # --- Full Verification Probe ---
    log("[DevSim] Running full backend + Headless Chrome verification probe...")
    probe = scenario.run_probe(workspace, full=True, screenshots_dir=screenshots_dir)
    result.v2_probe_initial = probe
    result.final_probe = probe
    initial_crit_fail = len(probe.critical_failures)
    result.failed_before_recovery = initial_crit_fail
    log(
        f"[DevSim] Full probe: score={probe.score_pct}%, critical_failures={initial_crit_fail}, "
        f"bun_test={probe.bun_test_passed}"
    )

    # --- Conditional Recovery Loop (ONLY if critical checks failed!) ---
    while (
        probe.critical_failures
        and result.recovery_nudges < max_recovery_turns
        and result.turns[-1].stop_reason not in ("timeout", "eof", "error")
    ):
        result.recovery_nudges += 1
        turn_no += 1
        nudge = build_recovery_nudge(probe, result.recovery_nudges)
        log(
            f"[DevSim] Turn {turn_no} (recovery nudge #{result.recovery_nudges}) -> "
            f"{len(probe.critical_failures)} critical failure(s) found..."
        )
        tr = client.prompt(
            nudge,
            turn_index=turn_no,
            turn_kind="recovery",
            timeout=turn_timeout,
            on_progress=lambda ev: log(f"  [agent] {ev}"),
        )
        result.turns.append(tr)
        log(f"[DevSim] Turn {turn_no} done in {tr.duration_s}s (stop={tr.stop_reason}, tools={len(tr.tool_calls)})")
        probe = scenario.run_probe(workspace, full=True, screenshots_dir=screenshots_dir)
        result.final_probe = probe
        log(
            f"[DevSim] Post-recovery probe: score={probe.score_pct}%, "
            f"critical_failures={len(probe.critical_failures)}"
        )

    if result.failed_before_recovery > 0 and result.final_probe is not None:
        result.fixed_after_recovery = max(
            0, result.failed_before_recovery - len(result.final_probe.critical_failures)
        )

    return result
