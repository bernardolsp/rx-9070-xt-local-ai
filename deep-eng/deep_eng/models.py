"""Shared contracts and subprocess/workspace helpers for the deep-eng-v1 benchmark."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

PYTHON = sys.executable


@dataclass
class CheckResult:
    name: str
    passed: bool
    points: int
    max_points: int
    detail: str = ""


@dataclass
class TaskGrade:
    task_id: str
    tier: str
    score: int
    max_score: int
    checks: list[CheckResult] = field(default_factory=list)
    error: str = ""


@dataclass
class TaskSpec:
    task_id: str
    tier: str  # "tier1_bughunt" | "tier2_longctx" | "tier3_systems"
    title: str
    max_score: int
    prompt: str  # concise user prompt passed to `omp` inside the repo pointing at ISSUE.md
    starter_files: Callable[[], dict[str, str]]
    oracle_files: Callable[[], dict[str, str]]  # overlay on top of starter_files
    grade: Callable[[Path], TaskGrade]


# -----------------------------------------------------------------------------
# File / workspace helpers
# -----------------------------------------------------------------------------


def write_files(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def copy_workdir(workdir: Path, dst: Path) -> None:
    shutil.copytree(
        workdir,
        dst,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"),
    )


def _sanitize_label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))[:32] or "arm"


def prepare_git_workspace(starter_files: dict[str, str], arm: str, task_id: str) -> tuple[Path, str | None]:
    """Materialize starter files in an isolated temp git repo and return (workdir, initial_sha)."""
    label = _sanitize_label(arm)
    workdir = Path(tempfile.mkdtemp(prefix=f"deep-eng-{label}-{task_id}-{int(time.time())}-"))
    write_files(workdir, starter_files)
    git = shutil.which("git")
    if not git:
        return workdir, None
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "deep-eng-bench",
            "GIT_AUTHOR_EMAIL": "deep-eng-bench@local",
            "GIT_COMMITTER_NAME": "deep-eng-bench",
            "GIT_COMMITTER_EMAIL": "deep-eng-bench@local",
        }
    )
    try:
        for cmd in (
            [git, "init", "-q"],
            [git, "add", "-A"],
            [git, "commit", "-q", "-m", "initial"],
        ):
            subprocess.run(cmd, cwd=str(workdir), env=env, check=True, capture_output=True, text=True, timeout=30)
        sha = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=str(workdir), env=env, check=True, capture_output=True, text=True, timeout=30
        ).stdout.strip()
        return workdir, sha
    except Exception:
        return workdir, None


def git_change_summary(workdir: Path, initial_sha: str | None) -> tuple[str, list[str]]:
    """Stage everything and return (diff --stat, changed file list) against the initial commit."""
    git = shutil.which("git")
    if not git:
        return "", []
    try:
        subprocess.run([git, "add", "-A"], cwd=str(workdir), check=False, capture_output=True, text=True, timeout=20)
        base = initial_sha or "HEAD"
        stat = subprocess.run(
            [git, "diff", "--cached", "--stat", base],
            cwd=str(workdir),
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        names = subprocess.run(
            [git, "diff", "--cached", "--name-only", base],
            cwd=str(workdir),
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        changed = [n for n in names.splitlines() if n.strip()]
        return stat, changed
    except Exception:
        return "", []


# -----------------------------------------------------------------------------
# Hidden grader execution helpers (never place hidden tests inside the agent workspace)
# -----------------------------------------------------------------------------


def _parse_hidden_stdout(stdout: str, check_names: list[str]) -> list[dict]:
    rows: list[dict] = []
    for line in reversed(stdout.splitlines()):
        if line.startswith("__RESULTS__"):
            try:
                rows = json.loads(line[len("__RESULTS__") :])
            except Exception:
                rows = []
            break
    by_name: dict[str, dict] = {}
    for row in rows:
        if isinstance(row, dict) and "name" in row:
            by_name[row["name"]] = row
        elif isinstance(row, (list, tuple)) and len(row) >= 2:
            by_name[str(row[0])] = {"name": row[0], "passed": bool(row[1]), "detail": ""}
    out = []
    for name in check_names:
        row = by_name.get(name)
        if row is None:
            out.append({"name": name, "passed": False, "detail": "check did not report (crash or missing code)"})
        else:
            out.append({"name": name, "passed": bool(row.get("passed")), "detail": str(row.get("detail", ""))[:800]})
    return out


def run_py_hidden_raw(
    workdir: Path,
    harness: str,
    check_names: list[str],
    timeout: float = 60.0,
    extra_files: dict[str, str] | None = None,
    import_subdir: str | None = None,
) -> list[dict]:
    tmp = Path(tempfile.mkdtemp(prefix="deepeng-py-"))
    try:
        eval_dir = tmp / "repo"
        copy_workdir(workdir, eval_dir)
        for rel, content in (extra_files or {}).items():
            p = eval_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        (eval_dir / "_hidden_harness.py").write_text(harness, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp),
            "PYTHONPATH": str(eval_dir)
            + (os.pathsep + str(eval_dir / import_subdir) if import_subdir else ""),
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": "C.UTF-8",
        }
        try:
            proc = subprocess.run(
                [PYTHON, "-B", "_hidden_harness.py"],
                cwd=str(eval_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return [{"name": n, "passed": False, "detail": f"grader timeout after {timeout:.0f}s"} for n in check_names]
        rows = _parse_hidden_stdout(proc.stdout, check_names)
        if all(not r["passed"] for r in rows) and not (proc.stdout or "").strip():
            tail = (proc.stderr or proc.stdout or "no output")[-400:]
            for r in rows:
                r["detail"] = f"harness failed: {tail}"
        return rows
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def find_go() -> str | None:
    for cand in (
        shutil.which("go"),
        str(Path.home() / ".local/share/mise/shims/go"),
    ):
        if cand and Path(cand).exists():
            return cand
    return None


def run_go_hidden_raw(
    workdir: Path,
    test_source: str,
    test_names: list[str],
    timeout: float = 75.0,
) -> list[dict]:
    go = find_go()
    if not go:
        return [{"name": n, "passed": False, "detail": "go toolchain not found"} for n in test_names]
    tmp = Path(tempfile.mkdtemp(prefix="deepeng-go-"))
    try:
        eval_dir = tmp / "repo"
        copy_workdir(workdir, eval_dir)
        for old in eval_dir.glob("*_test.go"):
            old.unlink()
        (eval_dir / "zz_hidden_adversarial_test.go").write_text(test_source, encoding="utf-8")
        env = dict(os.environ)
        env.update({"GOPROXY": "off", "GOTOOLCHAIN": "local", "GOFLAGS": "", "CGO_ENABLED": "1"})
        try:
            proc = subprocess.run(
                [go, "test", "-race", "-count=2", "-timeout=30s", "-v", "-run", "^TestHidden", "."],
                cwd=str(eval_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return [{"name": n, "passed": False, "detail": f"go test timed out after {timeout:.0f}s"} for n in test_names]
        passes: dict[str, int] = {}
        fails: dict[str, int] = {}
        for line in proc.stdout.splitlines():
            m = re.match(r"^--- (PASS|FAIL): (TestHidden\w+)", line)
            if not m:
                continue
            status, name = m.group(1), m.group(2)
            if status == "PASS":
                passes[name] = passes.get(name, 0) + 1
            else:
                fails[name] = fails.get(name, 0) + 1
        tail = (proc.stdout + "\n" + proc.stderr)[-600:].strip()
        out = []
        for name in test_names:
            ok = passes.get(name, 0) >= 2 and fails.get(name, 0) == 0
            detail = "" if ok else f"pass={passes.get(name, 0)} fail={fails.get(name, 0)}; output tail: {tail[-350:]}"
            out.append({"name": name, "passed": ok, "detail": detail})
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_grade(task_id: str, tier: str, max_score: int, rows: list[dict], error: str = "") -> TaskGrade:
    """Distribute max_score across checks deterministically (weights sum to max_score)."""
    n = len(rows)
    checks: list[CheckResult] = []
    if n == 0:
        return TaskGrade(task_id=task_id, tier=tier, score=0, max_score=max_score, checks=[], error=error or "no checks")
    base = max_score // n
    rem = max_score % n
    for idx, row in enumerate(rows):
        weight = base + (1 if idx < rem else 0)
        passed = bool(row.get("passed"))
        checks.append(
            CheckResult(
                name=str(row.get("name", f"check_{idx}")),
                passed=passed,
                points=weight if passed else 0,
                max_points=weight,
                detail=str(row.get("detail", ""))[:800],
            )
        )
    score = sum(c.points for c in checks)
    return TaskGrade(task_id=task_id, tier=tier, score=score, max_score=max_score, checks=checks, error=error)


# -----------------------------------------------------------------------------
# `omp --mode=json` JSONL parser
# -----------------------------------------------------------------------------


def parse_omp_stream(text: str) -> dict:
    """Parse an `omp --mode=json` JSONL stream into benchmark metrics."""
    result = {
        "turns": 0,
        "tool_calls": 0,
        "tool_breakdown": {},
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "assistant_messages": 0,
        "final_text": "",
        "events": 0,
        "error_events": [],
        "agent_end_seen": False,
    }
    messages: list = []
    last_msg_end = None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if not isinstance(ev, dict):
            continue
        result["events"] += 1
        typ = ev.get("type")
        if typ == "turn_start":
            result["turns"] += 1
        elif typ == "tool_execution_start":
            name = str(ev.get("toolName") or ev.get("tool") or ev.get("name") or "unknown")
            result["tool_calls"] += 1
            result["tool_breakdown"][name] = result["tool_breakdown"].get(name, 0) + 1
        elif typ == "message_end":
            msg = ev.get("message") or {}
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                last_msg_end = msg
        elif typ == "agent_end":
            result["agent_end_seen"] = True
            msgs = ev.get("messages")
            if isinstance(msgs, list):
                messages = msgs
        elif typ in ("error", "agent_error"):
            result["error_events"].append(str(ev.get("error") or ev.get("message") or ev)[:300])

    assistants = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    if not assistants and last_msg_end is not None:
        assistants = [last_msg_end]
    result["assistant_messages"] = len(assistants)
    if result["turns"] == 0:
        result["turns"] = len(assistants)

    def _usage_int(usage: dict, *keys) -> int:
        for k in keys:
            val = usage.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return int(val)
        return 0

    for m in assistants:
        usage = m.get("usage") or {}
        if not isinstance(usage, dict):
            continue
        result["input_tokens"] += _usage_int(usage, "input", "prompt_tokens", "input_tokens")
        result["output_tokens"] += _usage_int(usage, "output", "completion_tokens", "output_tokens")
        result["cache_read_tokens"] += _usage_int(usage, "cacheRead", "cache_read_tokens", "cache_read_input_tokens")
        result["cache_write_tokens"] += _usage_int(usage, "cacheWrite", "cache_write_tokens")
        result["reasoning_tokens"] += _usage_int(usage, "reasoningTokens", "reasoning_tokens")

    def _extract_text(content) -> str:
        if isinstance(content, str):
            return content
        parts = []
        for item in content or []:
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)

    if assistants:
        result["final_text"] = _extract_text(assistants[-1].get("content"))
    return result


SYNTHETIC_OMP_STREAM = "\n".join(
    [
        json.dumps({"type": "session", "version": 3, "id": "synthetic"}),
        json.dumps({"type": "agent_start"}),
        json.dumps({"type": "turn_start"}),
        json.dumps({"type": "tool_execution_start", "toolCallId": "c1", "toolName": "read", "args": {"path": "ISSUE.md"}}),
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "reading issue"}],
                    "usage": {"input": 100, "output": 10, "cacheRead": 0, "reasoningTokens": 5},
                },
            }
        ),
        json.dumps({"type": "turn_end"}),
        json.dumps({"type": "turn_start"}),
        json.dumps({"type": "tool_execution_start", "toolCallId": "c2", "toolName": "bash", "args": {"command": "go test ./..."}}),
        json.dumps({"type": "turn_end"}),
        json.dumps(
            {
                "type": "agent_end",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "fix it"}]},
                    {
                        "role": "assistant",
                        "content": [{"type": "toolCall", "name": "read"}],
                        "usage": {"input": 100, "output": 10, "cacheRead": 0, "reasoningTokens": 5},
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": "done"}, {"type": "text", "text": "All tests pass."}],
                        "usage": {"input": 50, "output": 20, "cacheRead": 200, "reasoningTokens": 7},
                    },
                ],
            }
        ),
    ]
)


def verify_jsonl_parser() -> None:
    parsed = parse_omp_stream(SYNTHETIC_OMP_STREAM)
    assert parsed["turns"] == 2, parsed
    assert parsed["tool_calls"] == 2, parsed
    assert parsed["tool_breakdown"] == {"read": 1, "bash": 1}, parsed["tool_breakdown"]
    assert parsed["input_tokens"] == 150, parsed["input_tokens"]
    assert parsed["output_tokens"] == 30, parsed["output_tokens"]
    assert parsed["cache_read_tokens"] == 200, parsed["cache_read_tokens"]
    assert parsed["reasoning_tokens"] == 12, parsed["reasoning_tokens"]
    assert parsed["assistant_messages"] == 2
    assert parsed["final_text"] == "All tests pass.", parsed["final_text"]
    assert parsed["agent_end_seen"] is True
    fallback = parse_omp_stream(
        "\n".join(
            [
                json.dumps({"type": "turn_start"}),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "plain"}],
                            "usage": {"input": 7, "output": 3},
                        },
                    }
                ),
            ]
        )
    )
    assert fallback["final_text"] == "plain" and fallback["input_tokens"] == 7 and fallback["output_tokens"] == 3
    assert fallback["turns"] == 1
