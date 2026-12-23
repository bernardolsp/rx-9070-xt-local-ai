#!/usr/bin/env python3
"""deep-eng-v1: full-`omp` agentic workspace benchmark (deterministic hidden graders).

Default runner materializes each task as an isolated git repository under /tmp, runs a real
full-tool `omp` session (`--mode=json`) inside it, parses the JSONL stream, then applies a
hidden adversarial grader to the resulting workspace. `--self-test` verifies every task's
oracle scores 100% of its points and every starter fails cleanly.

Usage:
    python3 -B scripts/deep_eng_bench.py --model <model> --arm <arm> --out results/x.json
    python3 -B scripts/deep_eng_bench.py --self-test [--tasks name1,name2]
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
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deep_eng import ALL_TASKS, TaskSpec
from deep_eng.models import (
    CheckResult,
    TaskGrade,
    git_change_summary,
    parse_omp_stream,
    prepare_git_workspace,
    verify_jsonl_parser,
    write_files,
)

BENCH_VERSION = "deep-eng-v1"
ROOT = Path(__file__).resolve().parent.parent


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def materialize_oracle(spec: TaskSpec) -> dict[str, str]:
    files = dict(spec.starter_files())
    files.update(spec.oracle_files())
    return files


def grade_dict(grade: TaskGrade) -> dict:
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
                "points": c.points,
                "max_points": c.max_points,
                "detail": c.detail,
            }
            for c in grade.checks
        ],
        "failed_checks": [c.name for c in grade.checks if not c.passed],
    }


def run_visible_smoke(workdir: Path, timeout: float = 75.0) -> bool | None:
    """Run the repo's visible smoke test if present. Returns None when no smoke test exists."""
    py_smoke = workdir / "tests" / "test_smoke.py"
    try:
        if py_smoke.exists():
            proc = subprocess.run(
                [sys.executable, "-B", "tests/test_smoke.py"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return proc.returncode == 0
        if (workdir / "go.mod").exists():
            go = shutil.which("go") or str(Path.home() / ".local/share/mise/shims/go")
            if Path(go).exists():
                proc = subprocess.run(
                    [go, "test", "-race", "-count=1", "-timeout=30s", "./..."],
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env={**os.environ, "GOPROXY": "off", "GOTOOLCHAIN": "local"},
                )
                return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return None
    return None


# -----------------------------------------------------------------------------
# Self-test
# -----------------------------------------------------------------------------


def self_test(tasks: list[TaskSpec]) -> int:
    ok = True
    try:
        verify_jsonl_parser()
        print("OK   omp JSONL parser unit check")
    except Exception as exc:
        ok = False
        print(f"FAIL omp JSONL parser unit check: {exc}")

    rows = []
    total_oracle = 0
    total_starter = 0
    total_max = sum(t.max_score for t in tasks)
    for spec in tasks:
        starter_dir = Path(tempfile.mkdtemp(prefix=f"deepeng-starter-{spec.task_id}-"))
        oracle_dir = Path(tempfile.mkdtemp(prefix=f"deepeng-oracle-{spec.task_id}-"))
        try:
            write_files(starter_dir, spec.starter_files())
            write_files(oracle_dir, materialize_oracle(spec))
            starter_smoke = run_visible_smoke(starter_dir)
            oracle_smoke = run_visible_smoke(oracle_dir)
            g_starter = spec.grade(starter_dir)
            g_oracle = spec.grade(oracle_dir)
        finally:
            shutil.rmtree(starter_dir, ignore_errors=True)
            shutil.rmtree(oracle_dir, ignore_errors=True)

        total_oracle += g_oracle.score
        total_starter += g_starter.score
        oracle_passed_checks = sum(1 for c in g_oracle.checks if c.passed)
        starter_passed_checks = sum(1 for c in g_starter.checks if c.passed)
        oracle_ok = (
            not g_oracle.error
            and g_oracle.max_score == spec.max_score
            and g_oracle.score == spec.max_score
            and oracle_passed_checks == len(g_oracle.checks)
            and oracle_smoke is not False
        )
        starter_failed = len(g_starter.checks) - starter_passed_checks
        starter_ok = g_starter.score < spec.max_score and starter_failed >= 2
        row_ok = oracle_ok and starter_ok
        if not row_ok:
            ok = False
        rows.append(
            {
                "task_id": spec.task_id,
                "tier": spec.tier,
                "max_score": spec.max_score,
                "oracle_score": g_oracle.score,
                "oracle_checks": f"{oracle_passed_checks}/{len(g_oracle.checks)}",
                "starter_score": g_starter.score,
                "starter_checks": f"{starter_passed_checks}/{len(g_starter.checks)}",
                "starter_failed_checks": starter_failed,
                "starter_smoke": starter_smoke,
                "oracle_smoke": oracle_smoke,
                "oracle_error": g_oracle.error,
                "starter_error": g_starter.error,
                "oracle_failures": [c.name for c in g_oracle.checks if not c.passed],
                "starter_failures": [c.name for c in g_starter.checks if not c.passed],
                "ok": row_ok,
            }
        )

    print("\n-- deep-eng-v1 self-test --")
    print(f"{'task_id':24s} {'pts':>4s} {'oracle':>9s} {'checks':>8s} {'starter':>8s} {'checks':>8s} {'smoke(s/o)':>11s} ok")
    for r in rows:
        smoke_s = "n/a" if r["starter_smoke"] is None else ("ok" if r["starter_smoke"] else "fail")
        smoke_o = "n/a" if r["oracle_smoke"] is None else ("ok" if r["oracle_smoke"] else "FAIL")
        print(
            f"{r['task_id']:24s} {r['max_score']:4d} {r['oracle_score']:>4d}/{r['max_score']:<4d} "
            f"{r['oracle_checks']:>8s} {r['starter_score']:>4d}/{r['max_score']:<4d} "
            f"{r['starter_checks']:>8s} {smoke_s + '/' + smoke_o:>11s} {'OK' if r['ok'] else 'FAIL'}"
        )
        if r["oracle_failures"] or r["oracle_error"]:
            print(f"    oracle detail: error={r['oracle_error']!r} failed={r['oracle_failures']}")
        if not r["ok"] and not r["oracle_failures"]:
            print(
                f"    starter score={r['starter_score']}/{r['max_score']} "
                f"failed_checks={r['starter_failed_checks']} starter_failures={r['starter_failures']}"
            )

    full_benchmark = total_max == 100 and len(tasks) == 7
    if total_oracle != total_max:
        ok = False
        print(f"FAIL oracle total {total_oracle}/{total_max}")
    if full_benchmark:
        if total_starter >= 35:
            ok = False
            print(f"FAIL starter total {total_starter}/100 (expected < 35)")
    elif total_max >= 45 and total_starter >= 35:
        ok = False
        print(f"FAIL selected starter total {total_starter}/{total_max} (expected < 35)")
    print(
        f"SELF-TEST {'OK' if ok else 'FAILED'}: oracle {total_oracle}/{total_max}, "
        f"starter {total_starter}/{total_max}"
        + (" (threshold <35)" if full_benchmark or total_max >= 45 else "")
    )
    return 0 if ok else 1


# -----------------------------------------------------------------------------
# omp runner
# -----------------------------------------------------------------------------


def run_omp_session(spec: TaskSpec, workdir: Path, model: str, thinking: str | None, timeout: float) -> dict:
    omp = shutil.which("omp") or "omp"
    cmd = [omp, "-p", "--no-session", "--mode=json", "--model", model]
    if thinking:
        cmd += ["--thinking", thinking]
    cmd.append(spec.prompt)
    t0 = time.monotonic()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code = None
    launch_error = None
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
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                stdout, stderr = proc.communicate(timeout=30)
            except Exception:
                stdout, stderr = "", ""
            exit_code = proc.returncode
    except Exception as exc:
        launch_error = f"{type(exc).__name__}: {exc}"
    wall = time.monotonic() - t0
    return {
        "wall_s": round(wall, 3),
        "timed_out": timed_out,
        "exit_code": exit_code,
        "launch_error": launch_error,
        "stderr_tail": (stderr or "")[-1500:],
        "parsed": parse_omp_stream(stdout or ""),
        "raw_stdout_chars": len(stdout or ""),
        "command": cmd,
    }


def run_omp_benchmark(tasks: list[TaskSpec], args) -> dict:
    rows = []
    for spec in tasks:
        workdir, initial_sha = prepare_git_workspace(spec.starter_files(), args.arm, spec.task_id)
        sess = run_omp_session(spec, workdir, args.model, args.thinking or None, args.timeout)
        diff_stat, changed = git_change_summary(workdir, initial_sha)
        t0 = time.monotonic()
        grade = spec.grade(workdir)
        grade_wall = time.monotonic() - t0
        parsed = sess["parsed"]
        wall = float(sess["wall_s"])
        out_tok = int(parsed.get("output_tokens") or 0)
        g = grade_dict(grade)
        row = {
            "task_id": spec.task_id,
            "tier": spec.tier,
            "title": spec.title,
            "points": spec.max_score,
            "max_score": spec.max_score,
            "score": grade.score,
            "earned": grade.score,
            "perfect": g["perfect"],
            "checks_passed": sum(1 for c in grade.checks if c.passed),
            "checks_total": len(grade.checks),
            "checks": g["checks"],
            "failed_checks": g["failed_checks"],
            "grader_error": grade.error,
            "wall_s": round(wall, 3),
            "grade_wall_s": round(grade_wall, 3),
            "turns": int(parsed.get("turns") or 0),
            "assistant_messages": int(parsed.get("assistant_messages") or 0),
            "tool_calls": int(parsed.get("tool_calls") or 0),
            "tool_breakdown": parsed.get("tool_breakdown") or {},
            "input_tokens": int(parsed.get("input_tokens") or 0),
            "output_tokens": out_tok,
            "cache_read_tokens": int(parsed.get("cache_read_tokens") or 0),
            "cache_write_tokens": int(parsed.get("cache_write_tokens") or 0),
            "reasoning_tokens": int(parsed.get("reasoning_tokens") or 0),
            "decode_tps": round(out_tok / wall, 2) if wall > 0 and out_tok else None,
            "timeout": sess["timed_out"],
            "exit_code": sess["exit_code"],
            "launch_error": sess["launch_error"],
            "error_events": parsed.get("error_events", [])[:5],
            "stderr_tail": sess["stderr_tail"],
            "raw_output_chars": sess["raw_stdout_chars"],
            "final_text_chars": len(parsed.get("final_text") or ""),
            "final_text_excerpt": (parsed.get("final_text") or "")[-2000:],
            "git_diff_stat": diff_stat,
            "changed_files": changed,
            "workspace": str(workdir),
            "command": sess["command"],
        }
        rows.append(row)
        print(
            f"  [{args.arm}] {spec.task_id:24s} {row['checks_passed']:2d}/{row['checks_total']:2d} "
            f"-> {row['score']:2d}/{spec.max_score:2d} | {row['wall_s']:6.1f}s | turns={row['turns']:2d} "
            f"tools={row['tool_calls']:3d} | tok in/out={row['input_tokens']}/{row['output_tokens']}"
            f"{' | TIMEOUT' if row['timeout'] else ''}"
            f"{' | fail=' + ','.join(row['failed_checks'][:4]) if row['failed_checks'] else ''}",
            flush=True,
        )

    total_max = sum(t.max_score for t in tasks)
    total_score = sum(r["score"] for r in rows)
    total_wall = sum(r["wall_s"] for r in rows)
    total_in = sum(r["input_tokens"] for r in rows)
    total_out = sum(r["output_tokens"] for r in rows)
    total_cache = sum(r["cache_read_tokens"] for r in rows)
    total_reason = sum(r["reasoning_tokens"] for r in rows)
    return {
        "benchmark": BENCH_VERSION,
        "runner": "omp",
        "model": args.model,
        "arm": args.arm,
        "thinking": args.thinking or None,
        "timeout_s": args.timeout,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "max_points": total_max,
        "score": total_score,
        "perfect_tasks": sum(1 for r in rows if r["perfect"]),
        "tasks_total": len(rows),
        "tasks": rows,
        "totals": {
            "wall_s": round(total_wall, 3),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "cache_read_tokens": total_cache,
            "reasoning_tokens": total_reason,
            "tool_calls": sum(r["tool_calls"] for r in rows),
            "turns": sum(r["turns"] for r in rows),
            "decode_tps": round(total_out / total_wall, 2) if total_wall > 0 and total_out else None,
        },
    }


# -----------------------------------------------------------------------------
# One-shot OpenAI-compatible runner (compatibility mode)
# -----------------------------------------------------------------------------


TAG_BLOCK_RE = re.compile(r"```([^\n]*)\n(.*?)\n```", re.S)


def extract_tagged_files(text: str, allowed: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in TAG_BLOCK_RE.finditer(text or ""):
        info = m.group(1).strip()
        body = m.group(2)
        fm = re.search(r"(?:filename|file)=[\"']?([^\s\"']+)[\"']?", info)
        if not fm:
            continue
        path = fm.group(1).lstrip("./")
        if path in allowed:
            out[path] = body.rstrip() + "\n"
    return out


def build_oneshot_prompt(spec: TaskSpec) -> str:
    parts = [
        spec.prompt,
        "",
        "The repository starter files are below. Return every changed file as a complete "
        "replacement using tagged fenced blocks: ```<lang> filename=relative/path.py ... ```",
        "",
    ]
    for rel in sorted(spec.starter_files()):
        content = spec.starter_files()[rel]
        lang = (
            "python" if rel.endswith(".py") else
            "go" if rel.endswith((".go", ".mod")) else
            "json" if rel.endswith((".json", ".jsonl")) else
            "yaml" if rel.endswith((".yaml", ".yml")) else
            "markdown" if rel.endswith(".md") else ""
        )
        parts.append(f"### FILE {rel}")
        parts.append(f"```{lang} filename={rel}\n{content.rstrip()}\n```")
        parts.append("")
    return "\n".join(parts)


def call_openai_chat(args, prompt: str) -> dict:
    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = base + "/v1/chat/completions"
    key = args.api_key
    if not key and args.api_key_file:
        key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    if not key and args.api_key_env:
        key = os.environ.get(args.api_key_env, "").strip()
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a senior systems engineer. Follow the output format exactly."},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stream": False,
    }
    if args.top_p is not None:
        body["top_p"] = args.top_p
    if args.top_k is not None:
        body["top_k"] = args.top_k
    if args.min_p is not None:
        body["min_p"] = args.min_p
    if args.seed is not None:
        body["seed"] = args.seed
    if args.effort_mode == "chat_template_kwargs":
        body["chat_template_kwargs"] = {"reasoning_effort": args.effort}
    elif args.effort_mode == "top_level":
        body["reasoning_effort"] = args.effort
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    t0 = time.monotonic()
    error = None
    data = None
    try:
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    wall = time.monotonic() - t0
    content = ""
    finish = None
    usage = {}
    if isinstance(data, dict):
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            c = msg.get("content")
            content = "".join(p.get("text", "") for p in c if isinstance(p, dict)) if isinstance(c, list) else str(c or "")
            finish = choices[0].get("finish_reason")
        usage = data.get("usage") or {}
    return {"content": content, "error": error, "wall_s": round(wall, 3), "finish_reason": finish, "usage": usage}


def run_openai_benchmark(tasks: list[TaskSpec], args) -> dict:
    rows = []
    for spec in tasks:
        prompt = build_oneshot_prompt(spec)
        resp = call_openai_chat(args, prompt)
        allowed = set(spec.starter_files()) | {"root_cause.json"}
        tagged = extract_tagged_files(resp["content"], allowed)
        if not tagged and len(spec.oracle_files()) == 1:
            blocks = TAG_BLOCK_RE.findall(resp["content"])
            if blocks:
                tagged = {next(iter(spec.oracle_files())): blocks[0][1].rstrip() + "\n"}
        workdir = Path(tempfile.mkdtemp(prefix=f"deep-eng-oneshot-{spec.task_id}-"))
        files = dict(spec.starter_files())
        files.update(tagged)
        write_files(workdir, files)
        grade = spec.grade(workdir)
        usage = resp["usage"] or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        g = grade_dict(grade)
        wall = float(resp["wall_s"])
        row = {
            "task_id": spec.task_id,
            "tier": spec.tier,
            "title": spec.title,
            "max_score": spec.max_score,
            "score": grade.score,
            "earned": grade.score,
            "perfect": g["perfect"],
            "checks_passed": sum(1 for c in grade.checks if c.passed),
            "checks_total": len(grade.checks),
            "checks": g["checks"],
            "failed_checks": g["failed_checks"],
            "grader_error": grade.error,
            "wall_s": round(wall, 3),
            "turns": 1,
            "tool_calls": 0,
            "tool_breakdown": {},
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cache_read_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            "reasoning_tokens": int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "decode_tps": round(out_tok / wall, 2) if wall > 0 and out_tok else None,
            "finish_reason": resp["finish_reason"],
            "provider_error": resp["error"],
            "prompt_chars": len(prompt),
            "applied_files": sorted(tagged),
            "workspace": str(workdir),
        }
        rows.append(row)
        print(
            f"  [{args.arm}] {spec.task_id:24s} {row['checks_passed']:2d}/{row['checks_total']:2d} "
            f"-> {row['score']:2d}/{spec.max_score:2d} | {row['wall_s']:6.1f}s | tok in/out={in_tok}/{out_tok}"
            f"{' | ERROR=' + str(resp['error']) if resp['error'] else ''}",
            flush=True,
        )
    total_max = sum(t.max_score for t in tasks)
    total_score = sum(r["score"] for r in rows)
    total_wall = sum(r["wall_s"] for r in rows)
    total_out = sum(r["output_tokens"] for r in rows)
    return {
        "benchmark": BENCH_VERSION,
        "runner": "openai",
        "model": args.model,
        "arm": args.arm,
        "base_url": args.base_url,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "max_points": total_max,
        "score": total_score,
        "perfect_tasks": sum(1 for r in rows if r["perfect"]),
        "tasks_total": len(rows),
        "tasks": rows,
        "totals": {
            "wall_s": round(total_wall, 3),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": total_out,
            "reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
            "decode_tps": round(total_out / total_wall, 2) if total_wall > 0 and total_out else None,
        },
    }


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="deep-eng-v1 agentic workspace benchmark")
    ap.add_argument("--self-test", action="store_true", help="verify oracle=100/100, starter fails, JSONL parser")
    ap.add_argument("--runner", choices=("omp", "openai"), default="omp")
    ap.add_argument("--model", default="glimmer-1.5-30b")
    ap.add_argument("--arm", default="run")
    ap.add_argument("--thinking", default="", help="omp thinking level (off,minimal,low,medium,high,xhigh,max,auto)")
    ap.add_argument("--timeout", type=float, default=420.0, help="per-task agent wall timeout (seconds)")
    ap.add_argument("--tasks", default="", help="comma-separated task_id filter")
    ap.add_argument("--out", default="results/deep-eng-run.json")
    # openai compatibility flags
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--effort-mode", choices=("chat_template_kwargs", "top_level", "server_default"), default="chat_template_kwargs")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    tasks = list(ALL_TASKS)
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        valid = {t.task_id for t in tasks}
        unknown = [w for w in wanted if w not in valid]
        if unknown:
            ap.error(f"unknown task(s): {', '.join(unknown)}; valid: {', '.join(sorted(valid))}")
        tasks = [t for t in tasks if t.task_id in wanted]

    if args.self_test:
        raise SystemExit(self_test(tasks))

    if args.runner == "omp":
        summary = run_omp_benchmark(tasks, args)
    else:
        summary = run_openai_benchmark(tasks, args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"==> {summary['arm']} [{summary['runner']}] {summary['model']}: "
        f"TOTAL {summary['score']}/{summary['max_points']} "
        f"({summary['perfect_tasks']}/{summary['tasks_total']} perfect) | "
        f"{summary['totals']['wall_s']:.1f}s | "
        f"tok in/out={summary['totals']['input_tokens']}/{summary['totals']['output_tokens']} | "
        f"saved {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
