#!/usr/bin/env python3
"""deep-eng-v2: full-`omp` agentic workspace benchmark with deterministic hidden graders.

Each task materializes an isolated git repository under `/tmp/deep-eng-v2-<id>-<rand>/`
containing `ISSUE.md`, multi-file starter code and a visible smoke test. The default
runner starts a full-tool `omp` session (`--mode=json`) inside the repository, parses the
JSONL stream, then applies the task's hidden adversarial grader to the resulting
workspace. `--self-test` verifies every task's oracle scores 100% of its points, the
starter fails the visible smoke test and scores < 25% on the hidden checks, and for Go
tasks the hidden grader runs cleanly under `go test -race`.

Usage:
    python3 -B deep_eng_v2_bench.py --list
    python3 -B deep_eng_v2_bench.py --self-test [--tasks name1,name2]
    python3 -B deep_eng_v2_bench.py --model <model> --arm <arm> --out results/x.json
    python3 -B deep_eng_v2_bench.py --runner openai --model <model> --base-url ...

The benchmark is 100% deterministic and zero-judge-bias: every task is graded by
mechanical tests (Go tests / subprocess assertions) with no LLM-as-judge.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep_eng_v2 import ALL_TASKS
from deep_eng_v2.models import (
    DEFAULT_PROMPT,
    CheckResult,
    TaskGrade,
    TaskSpec,
    git_change_summary,
    grade_task,
    parse_omp_stream,
    prepare_git_workspace,
    run_go_visible,
    temp_root,
    verify_jsonl_parser,
    write_files,
)

BENCH_VERSION = "deep-eng-v2"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:g}"


def materialize_oracle(spec: TaskSpec) -> dict[str, str]:
    return spec.full_oracle_files()


def grade_to_dict(grade: TaskGrade) -> dict[str, Any]:
    return {
        "task_id": grade.task_id,
        "tier": grade.tier,
        "score": grade.score,
        "max_score": grade.max_score,
        "perfect": bool(grade.checks) and all(c.passed for c in grade.checks) and not grade.error,
        "error": grade.error,
        "checks": [
            {
                "name": c.name,
                "passed": c.passed,
                "detail": c.detail,
            }
            for c in grade.checks
        ],
        "failed_checks": [c.name for c in grade.checks if not c.passed],
    }


def select_tasks(tasks_arg: str) -> list[TaskSpec]:
    if not tasks_arg.strip():
        return list(ALL_TASKS)
    wanted = [t.strip() for t in tasks_arg.split(",") if t.strip()]
    by_id = {t.id: t for t in ALL_TASKS}
    missing = [w for w in wanted if w not in by_id]
    if missing:
        valid = ", ".join(t.id for t in ALL_TASKS)
        raise SystemExit(f"unknown task(s): {', '.join(missing)}\nvalid tasks: {valid}")
    return [by_id[w] for w in wanted]


def run_visible_smoke(spec: TaskSpec, workdir: Path, timeout: float = 90.0) -> tuple[bool | None, str]:
    """Run the workspace's visible smoke tests. Returns (ok_or_None, output_tail).

    Supported conventions (first match wins):
      * `tests/test_smoke.py`, `smoke_test.py`, `test_smoke.py`, `tests/smoke_test.py`
        executed with `python3 -B` (repo root on PYTHONPATH);
      * a Go module (`go.mod`) via `go test ./...`;
      * `smoke.sh`, `tests/smoke.sh`, `run_smoke.sh` via `sh`.
    """
    workdir = Path(workdir)
    env = dict(os.environ)
    py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(workdir) + (os.pathsep + py_path if py_path else "")
    for rel in ("tests/test_smoke.py", "smoke_test.py", "test_smoke.py", "tests/smoke_test.py"):
        if (workdir / rel).exists():
            try:
                proc = subprocess.run(
                    [sys.executable, "-B", rel],
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return proc.returncode == 0, ((proc.stdout or "") + (proc.stderr or ""))[-3000:]
            except subprocess.TimeoutExpired:
                return False, f"visible smoke timed out after {timeout:.0f}s"
            except Exception as exc:  # noqa: BLE001
                return False, f"{type(exc).__name__}: {exc}"
    if (workdir / "go.mod").exists():
        return run_go_visible(workdir, timeout=timeout, race=False)
    for rel in ("smoke.sh", "tests/smoke.sh", "run_smoke.sh"):
        if (workdir / rel).exists():
            try:
                proc = subprocess.run(
                    ["sh", rel],
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return proc.returncode == 0, ((proc.stdout or "") + (proc.stderr or ""))[-3000:]
            except subprocess.TimeoutExpired:
                return False, f"visible smoke timed out after {timeout:.0f}s"
            except Exception as exc:  # noqa: BLE001
                return False, f"{type(exc).__name__}: {exc}"
    return None, "no visible smoke runner found in workspace"


def print_task_table() -> None:
    total = sum(t.points for t in ALL_TASKS)
    print(f"-- deep-eng-v2 tasks ({len(ALL_TASKS)} tasks, {fmt_num(total)} points) --")
    print(f"{'task_id':28s} {'pts':>5s} {'tier':18s} {'files':>5s}  title")
    for t in ALL_TASKS:
        print(f"{t.id:28s} {fmt_num(t.points):>5s} {t.tier:18s} {len(t.files):>5d}  {t.title}")
    print(f"TOTAL: {fmt_num(total)} points")


# -----------------------------------------------------------------------------
# Self-test (oracle == 100%, starter fails smoke and < 25% hidden)
# -----------------------------------------------------------------------------


def self_test(tasks: list[TaskSpec]) -> int:
    ok = True
    try:
        verify_jsonl_parser()
        print("OK   omp JSONL parser unit check")
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"FAIL omp JSONL parser unit check: {exc}")

    rows: list[dict[str, Any]] = []
    total_oracle = 0.0
    total_starter = 0.0
    total_max = sum(t.points for t in tasks)

    for spec in tasks:
        starter_dir = Path(tempfile.mkdtemp(prefix=f"deep-eng-v2-starter-{spec.id}-", dir=temp_root()))
        oracle_dir = Path(tempfile.mkdtemp(prefix=f"deep-eng-v2-oracle-{spec.id}-", dir=temp_root()))
        try:
            write_files(starter_dir, spec.starter_files())
            write_files(oracle_dir, materialize_oracle(spec))
            starter_smoke, starter_smoke_out = run_visible_smoke(spec, starter_dir)
            oracle_smoke, oracle_smoke_out = run_visible_smoke(spec, oracle_dir)

            t0 = time.monotonic()
            g_starter = grade_task(spec, starter_dir)
            starter_grade_s = time.monotonic() - t0

            t0 = time.monotonic()
            g_oracle = grade_task(spec, oracle_dir)
            oracle_grade_s = time.monotonic() - t0
        finally:
            shutil.rmtree(starter_dir, ignore_errors=True)
            shutil.rmtree(oracle_dir, ignore_errors=True)

        total_oracle += g_oracle.score
        total_starter += g_starter.score

        oracle_passed = sum(1 for c in g_oracle.checks if c.passed)
        starter_passed = sum(1 for c in g_starter.checks if c.passed)
        starter_failed = len(g_starter.checks) - starter_passed

        oracle_ok = (
            not g_oracle.error
            and g_oracle.max_score == spec.points
            and g_oracle.score == spec.points
            and len(g_oracle.checks) > 0
            and oracle_passed == len(g_oracle.checks)
            and oracle_smoke is not False
        )
        starter_under_25 = g_starter.score < 0.25 * spec.points
        starter_failed_smoke = starter_smoke is False
        starter_ok = starter_under_25 and starter_failed_smoke and starter_failed >= 2
        row_ok = oracle_ok and starter_ok
        if not row_ok:
            ok = False

        rows.append(
            {
                "task_id": spec.id,
                "tier": spec.tier,
                "points": spec.points,
                "oracle_score": g_oracle.score,
                "oracle_checks": f"{oracle_passed}/{len(g_oracle.checks)}",
                "starter_score": g_starter.score,
                "starter_checks": f"{starter_passed}/{len(g_starter.checks)}",
                "starter_failed_checks": starter_failed,
                "starter_smoke": starter_smoke,
                "oracle_smoke": oracle_smoke,
                "oracle_grade_s": round(oracle_grade_s, 2),
                "starter_grade_s": round(starter_grade_s, 2),
                "oracle_error": g_oracle.error,
                "starter_error": g_starter.error,
                "oracle_failures": [c.name for c in g_oracle.checks if not c.passed],
                "starter_failures": [c.name for c in g_starter.checks if not c.passed],
                "oracle_failure_details": {
                    c.name: c.detail for c in g_oracle.checks if not c.passed
                },
                "starter_failure_details": {
                    c.name: c.detail for c in g_starter.checks if not c.passed
                },
                "starter_smoke_tail": (starter_smoke_out or "")[-600:],
                "ok": row_ok,
            }
        )

    print("\n-- deep-eng-v2 self-test --")
    print(
        f"{'task_id':28s} {'pts':>4s} {'oracle':>9s} {'checks':>8s} {'grade_s':>8s} "
        f"{'starter':>9s} {'checks':>8s} {'smoke(s/o)':>11s} ok"
    )
    for r in rows:
        smoke_s = "n/a" if r["starter_smoke"] is None else ("ok" if r["starter_smoke"] else "fail")
        smoke_o = "n/a" if r["oracle_smoke"] is None else ("ok" if r["oracle_smoke"] else "FAIL")
        pts = fmt_num(r["points"])
        print(
            f"{r['task_id']:28s} {pts:>4s} "
            f"{fmt_num(r['oracle_score']) + '/' + pts:>9s} {r['oracle_checks']:>8s} "
            f"{r['oracle_grade_s']:>8.2f} "
            f"{fmt_num(r['starter_score']) + '/' + pts:>9s} {r['starter_checks']:>8s} "
            f"{smoke_s + '/' + smoke_o:>11s} {'OK' if r['ok'] else 'FAIL'}"
        )
        if r["oracle_failures"] or r["oracle_error"]:
            print(f"    oracle error={r['oracle_error']!r}")
            for name in r["oracle_failures"]:
                detail = r["oracle_failure_details"].get(name, "")
                print(f"    oracle FAIL {name}: {detail[:400]}")
        if not r["ok"]:
            if r["starter_score"] >= 0.25 * r["points"]:
                print(
                    f"    starter score {fmt_num(r['starter_score'])}/{pts} is not < 25%"
                )
            if r["starter_smoke"] is not False:
                print(f"    starter visible smoke did not fail (got {r['starter_smoke']!r})")
                print(f"    starter smoke tail:\n{r['starter_smoke_tail']}")
            if r["starter_failed_checks"] < 2:
                print(f"    starter hidden failures {r['starter_failed_checks']} < 2")
            print(f"    starter failures: {r['starter_failures']}")
            print(f"    starter error={r['starter_error']!r}")
            if r["oracle_smoke"] is False:
                print("    oracle visible smoke failed")

    if total_oracle != total_max:
        ok = False
        print(f"FAIL oracle total {fmt_num(total_oracle)}/{fmt_num(total_max)}")
    if total_starter >= 0.25 * total_max:
        ok = False
        print(
            f"FAIL starter total {fmt_num(total_starter)}/{fmt_num(total_max)} is not < 25%"
        )

    print(
        f"SELF-TEST {'OK' if ok else 'FAILED'}: oracle {fmt_num(total_oracle)}/{fmt_num(total_max)}, "
        f"starter {fmt_num(total_starter)}/{fmt_num(total_max)} "
        f"(threshold < {fmt_num(0.25 * total_max)})"
    )
    return 0 if ok else 1


# -----------------------------------------------------------------------------
# omp runner
# -----------------------------------------------------------------------------


def run_omp_session(spec: TaskSpec, workdir: Path, model: str, thinking: str | None, timeout: float) -> dict[str, Any]:
    omp = shutil.which("omp") or "omp"
    cmd = [omp, "-p", "--no-session", "--mode=json", "--model", model]
    if thinking:
        cmd += ["--thinking", thinking]
    cmd.append(spec.run_prompt())
    t0 = time.monotonic()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code: int | None = None
    launch_error: str | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            try:
                stdout, stderr = proc.communicate(timeout=30)
            except Exception:  # noqa: BLE001
                stdout, stderr = "", ""
            exit_code = proc.returncode
    except Exception as exc:  # noqa: BLE001
        launch_error = f"{type(exc).__name__}: {exc}"
    wall = time.monotonic() - t0
    parsed = parse_omp_stream(stdout or "")
    return {
        "wall_s": round(wall, 2),
        "timed_out": timed_out,
        "exit_code": exit_code,
        "launch_error": launch_error,
        "command": cmd,
        "stderr_tail": (stderr or "")[-2000:],
        "raw_stdout_chars": len(stdout or ""),
        "final_text": (parsed.get("final_text") or "")[-4000:],
        "turns": int(parsed.get("turns") or 0),
        "assistant_messages": int(parsed.get("assistant_messages") or 0),
        "tool_calls": int(parsed.get("tool_calls") or 0),
        "tool_names": parsed.get("tool_names") or {},
        "input_tokens": int(parsed.get("input_tokens") or 0),
        "output_tokens": int(parsed.get("output_tokens") or 0),
        "cache_read_tokens": int(parsed.get("cache_read_tokens") or 0),
        "reasoning_tokens": int(parsed.get("reasoning_tokens") or 0),
        "parse_errors": int(parsed.get("parse_errors") or 0),
    }


def run_omp_benchmark(tasks: list[TaskSpec], args: argparse.Namespace) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    t_start = time.monotonic()
    task_results: list[dict[str, Any]] = []
    total_score = 0.0
    total_max = sum(t.points for t in tasks)

    for spec in tasks:
        workdir, initial_sha = prepare_git_workspace(spec.starter_files(), spec.id)
        print(f"[{spec.id}] workspace {workdir} (max {fmt_num(spec.points)} pts)", flush=True)
        try:
            sess = run_omp_session(spec, workdir, args.model, args.thinking or None, args.timeout)
            diff_stat, changed = git_change_summary(workdir, initial_sha)
            t0 = time.monotonic()
            smoke_ok, smoke_out = run_visible_smoke(spec, workdir)
            grade = grade_task(spec, workdir)
            grade_wall = time.monotonic() - t0
            grade_dict = grade_to_dict(grade)
            total_score += grade.score
            row = {
                "task_id": spec.id,
                "tier": spec.tier,
                "title": spec.title,
                "prompt": spec.run_prompt(),
                "score": grade.score,
                "max_score": spec.points,
                "perfect": grade_dict["perfect"],
                "error": grade.error,
                "checks": grade_dict["checks"],
                "failed_checks": grade_dict["failed_checks"],
                "visible_smoke": smoke_ok,
                "visible_smoke_tail": (smoke_out or "")[-1500:],
                "grade_wall_s": round(grade_wall, 2),
                "changed_files": changed,
                "diff_stat": diff_stat,
                "session": sess,
            }
            task_results.append(row)
            print(
                f"[{spec.id}] score {fmt_num(grade.score)}/{fmt_num(spec.points)} "
                f"failed={grade_dict['failed_checks']} turns={sess['turns']} "
                f"tools={sess['tool_calls']} wall={sess['wall_s']}s "
                f"grade_wall={row['grade_wall_s']}s",
                flush=True,
            )
        finally:
            if not getattr(args, "keep_workdir", False):
                shutil.rmtree(workdir, ignore_errors=True)
            else:
                print(f"[{spec.id}] kept workspace at {workdir}", flush=True)

    finished = datetime.now(timezone.utc)
    return {
        "benchmark": BENCH_VERSION,
        "runner": "omp",
        "model": args.model,
        "arm": args.arm,
        "thinking": args.thinking or None,
        "timeout_s": args.timeout,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "wall_s": round(time.monotonic() - t_start, 2),
        "score": total_score,
        "max_points": total_max,
        "tasks": task_results,
    }


# -----------------------------------------------------------------------------
# One-shot OpenAI-compatible runner (compatibility mode)
# -----------------------------------------------------------------------------


TAG_BLOCK_RE = re.compile(r"<file\s+path=[\"']([^\"']+)[\"']\s*>(.*?)</file>", re.DOTALL)


def build_oneshot_prompt(spec: TaskSpec) -> list[dict[str, str]]:
    system = (
        "You are a senior Go systems engineer. Implement the task in the repository. "
        "Output every changed or new file inside an XML tag like "
        "`<file path=\"relative/path.go\">` ... `</file>`. Output full file contents, "
        "not patches. Keep the exported API unchanged. Standard library only."
    )
    parts = [f"Complete the following task:\n\n{spec.run_prompt()}\n\nStarter repository files:\n"]
    for rel in sorted(spec.files):
        content = spec.files[rel]
        lang = (
            "json"
            if rel.endswith(".json")
            else "markdown"
            if rel.endswith(".md")
            else "go"
            if rel.endswith(".go")
            else ""
        )
        parts.append(f"### FILE {rel}\n```{lang}\n{content}\n```\n")
    parts.append(
        "Return the complete final contents of every file you create or modify using "
        "`<file path=\"rel/path\">...</file>` blocks."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]


def call_openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return {"content": str(content), "usage": body.get("usage") or {}, "raw": body}


def extract_tagged_files(text: str, allowed: set[str]) -> dict[str, str]:
    files: dict[str, str] = {}
    for m in TAG_BLOCK_RE.finditer(text or ""):
        rel = m.group(1).strip().lstrip("./")
        content = m.group(2)
        if content.startswith("\n"):
            content = content[1:]
        if rel in allowed and ".." not in Path(rel).parts and not Path(rel).is_absolute():
            files[rel] = content
    return files


def run_openai_benchmark(tasks: list[TaskSpec], args: argparse.Namespace) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    t_start = time.monotonic()
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:1234/v1"
    api_key = os.environ.get(args.api_key_env or "OPENAI_API_KEY", "")
    task_results: list[dict[str, Any]] = []
    total_score = 0.0
    total_max = sum(t.points for t in tasks)

    for spec in tasks:
        workdir = Path(tempfile.mkdtemp(prefix=f"deep-eng-v2-{spec.id}-", dir=temp_root()))
        write_files(workdir, spec.starter_files())
        try:
            messages = build_oneshot_prompt(spec)
            t0 = time.monotonic()
            error = None
            content = ""
            usage: dict[str, Any] = {}
            try:
                resp = call_openai_chat(
                    base_url,
                    api_key,
                    args.model,
                    messages,
                    args.temperature,
                    args.max_tokens,
                    args.timeout,
                )
                content = resp["content"]
                usage = resp["usage"]
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            call_wall = time.monotonic() - t0
            allowed = set(spec.files)
            tagged = extract_tagged_files(content, allowed)
            if tagged:
                write_files(workdir, tagged)
            t1 = time.monotonic()
            smoke_ok, smoke_out = run_visible_smoke(spec, workdir)
            grade = grade_task(spec, workdir)
            grade_wall = time.monotonic() - t1
            grade_dict = grade_to_dict(grade)
            total_score += grade.score
            task_results.append(
                {
                    "task_id": spec.id,
                    "tier": spec.tier,
                    "title": spec.title,
                    "score": grade.score,
                    "max_score": spec.points,
                    "perfect": grade_dict["perfect"],
                    "error": grade.error or error,
                    "checks": grade_dict["checks"],
                    "failed_checks": grade_dict["failed_checks"],
                    "visible_smoke": smoke_ok,
                    "visible_smoke_tail": (smoke_out or "")[-1500:],
                    "grade_wall_s": round(grade_wall, 2),
                    "written_files": sorted(tagged),
                    "usage": usage,
                    "call_wall_s": round(call_wall, 2),
                    "final_text": content[-4000:],
                }
            )
            print(
                f"[{spec.id}] score {fmt_num(grade.score)}/{fmt_num(spec.points)} "
                f"written={sorted(tagged)} call_wall={call_wall:.1f}s",
                flush=True,
            )
        finally:
            if not getattr(args, "keep_workdir", False):
                shutil.rmtree(workdir, ignore_errors=True)
            else:
                print(f"[{spec.id}] kept workspace at {workdir}", flush=True)

    finished = datetime.now(timezone.utc)
    return {
        "benchmark": BENCH_VERSION,
        "runner": "openai",
        "model": args.model,
        "arm": args.arm,
        "thinking": args.thinking or None,
        "timeout_s": args.timeout,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "wall_s": round(time.monotonic() - t_start, 2),
        "score": total_score,
        "max_points": total_max,
        "tasks": task_results,
    }


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="deep-eng-v2 agentic workspace benchmark")
    ap.add_argument("--self-test", action="store_true", help="verify oracle=100%%, starter fails smoke and <25%%")
    ap.add_argument("--list", action="store_true", help="list tasks and exit")
    ap.add_argument("--runner", choices=("omp", "openai"), default="omp")
    ap.add_argument("--model", default="stencil/deepseek/deepseek-v4.1-flash")
    ap.add_argument("--arm", default="full-agent", help="label recorded in the result JSON")
    ap.add_argument("--thinking", default="", help="optional omp thinking level")
    ap.add_argument("--timeout", type=float, default=480.0, help="per-task agent timeout in seconds")
    ap.add_argument("--tasks", default="", help="comma-separated task_id filter")
    ap.add_argument("--out", default="results/deep-eng-v2-run.json", help="output JSON path")
    ap.add_argument("--keep-workdir", action="store_true", help="keep per-task temp workspaces")
    # openai compatibility flags
    ap.add_argument("--base-url", "--openai-base-url", dest="base_url", default="")
    ap.add_argument("--api-key-env", "--openai-api-key-env", dest="api_key_env", default="OPENAI_API_KEY")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    args = ap.parse_args()

    tasks = select_tasks(args.tasks)

    if args.list:
        print_task_table()
        return

    if args.self_test:
        raise SystemExit(self_test(tasks))

    if args.runner == "omp":
        summary = run_omp_benchmark(tasks, args)
    else:
        summary = run_openai_benchmark(tasks, args)

    out_path = Path(args.out)
    if out_path.parent and str(out_path.parent) != ".":
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"==> {summary['arm']} [{summary['runner']}] {summary['model']}: "
        f"TOTAL {fmt_num(summary['score'])}/{fmt_num(summary['max_points'])} "
        f"in {summary['wall_s']:.1f}s -> saved {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
