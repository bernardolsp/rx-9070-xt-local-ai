"""Shared contracts, workspace helpers, and hidden-grader plumbing for deep-eng-v2."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

PYTHON = sys.executable

DEFAULT_PROMPT = (
    "Read ISSUE.md in the repository root and complete the task it describes. "
    "Fix the code so every requirement in ISSUE.md is satisfied, keep the public "
    "API compatible, and make the visible tests pass. Do not modify the tests."
)


# -----------------------------------------------------------------------------
# Core data model
# -----------------------------------------------------------------------------


@dataclass
class CheckResult:
    """One hidden check. `points` is optional; when omitted the task's points are split evenly."""

    name: str
    passed: bool
    detail: str = ""
    points: float | None = None


@dataclass
class TaskGrade:
    task_id: str
    tier: str
    score: float
    max_score: float
    checks: list[CheckResult] = field(default_factory=list)
    error: str | None = None


@dataclass
class TaskSpec:
    """A single benchmark task.

    - `id` / `task_id`: unique task identifier
    - `tier`: grouping label
    - `title`: human readable title
    - `points`: maximum possible score
    - `files`: starter workspace files (relative path -> text)
    - `oracle_files`: overlay on top of `files` that produces the reference solution
    - `grade`: callable that runs the hidden adversarial grader in a copy of the
      workspace and returns a list of `CheckResult`
    - `prompt`: optional override for the prompt handed to `omp`
    """

    id: str
    tier: str
    title: str
    points: float
    files: dict[str, str]
    oracle_files: dict[str, str] = field(default_factory=dict)
    grade: Callable[[Path], list[CheckResult]] | None = None
    prompt: str = ""

    @property
    def task_id(self) -> str:
        return self.id

    @property
    def max_score(self) -> float:
        return self.points

    def starter_files(self) -> dict[str, str]:
        return dict(self.files)

    def full_oracle_files(self) -> dict[str, str]:
        merged = dict(self.files)
        merged.update(self.oracle_files)
        return merged

    def run_prompt(self) -> str:
        return self.prompt or DEFAULT_PROMPT


def grade_task(spec: TaskSpec, workdir: Path) -> TaskGrade:
    """Run `spec.grade(workdir)` defensively and compute the weighted score."""
    if spec.grade is None:
        return TaskGrade(
            task_id=spec.id,
            tier=spec.tier,
            score=0.0,
            max_score=spec.points,
            checks=[],
            error="TaskSpec.grade is not set",
        )
    try:
        checks = list(spec.grade(Path(workdir)))
    except Exception as exc:  # noqa: BLE001 - grader must never crash the runner
        return TaskGrade(
            task_id=spec.id,
            tier=spec.tier,
            score=0.0,
            max_score=spec.points,
            checks=[],
            error=f"{type(exc).__name__}: {exc}",
        )
    if not checks:
        return TaskGrade(
            task_id=spec.id,
            tier=spec.tier,
            score=0.0,
            max_score=spec.points,
            checks=[],
            error="grader returned no checks",
        )
    n = len(checks)
    explicit = [c.points for c in checks]
    if all(p is not None for p in explicit):
        weights = [float(p) for p in explicit]  # type: ignore[arg-type]
    else:
        share = spec.points / n
        weights = [share] * n
    score = 0.0
    for c, w in zip(checks, weights):
        if c.passed:
            score += w
    score = min(float(spec.points), round(score, 6))
    return TaskGrade(
        task_id=spec.id,
        tier=spec.tier,
        score=score,
        max_score=spec.points,
        checks=checks,
    )


# -----------------------------------------------------------------------------
# File / workspace helpers
# -----------------------------------------------------------------------------


def temp_root() -> str:
    """Prefer /tmp so workspace paths match /tmp/deep-eng-v2-<id>-<rand>/ on every OS."""
    return "/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir()


def write_files(root: Path, files: dict[str, str]) -> None:
    root = Path(root)
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def git_init_commit(workdir: Path, message: str = "initial commit") -> str | None:
    """Initialize a git repo in `workdir` and commit everything. Returns HEAD sha or None."""
    git = shutil.which("git")
    if not git:
        return None
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Bench",
        "GIT_AUTHOR_EMAIL": "bench@example.invalid",
        "GIT_COMMITTER_NAME": "Bench",
        "GIT_COMMITTER_EMAIL": "bench@example.invalid",
    }
    try:
        if not (workdir / ".git").exists():
            subprocess.run([git, "init", "-q"], cwd=str(workdir), env=env, check=True, timeout=30)
        subprocess.run([git, "add", "-A"], cwd=str(workdir), env=env, check=True, timeout=30)
        subprocess.run(
            [git, "commit", "-q", "--allow-empty", "-m", message],
            cwd=str(workdir),
            env=env,
            check=True,
            timeout=30,
        )
        out = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=str(workdir), env=env, capture_output=True, text=True, timeout=30
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def prepare_git_workspace(files: dict[str, str], task_id: str) -> tuple[Path, str | None]:
    """Materialize starter files in an isolated temp git repo and return (workdir, initial_sha)."""
    workdir = Path(tempfile.mkdtemp(prefix=f"deep-eng-v2-{task_id}-", dir=temp_root()))
    write_files(workdir, files)
    sha = git_init_commit(workdir, f"{task_id}: starter")
    return workdir, sha


def git_change_summary(workdir: Path, initial_sha: str | None) -> tuple[str, list[str]]:
    """Return (short diff stat, list of changed/untracked files) relative to initial_sha."""
    git = shutil.which("git")
    if not git or not (workdir / ".git").exists():
        return "", []
    changed: list[str] = []
    stat = ""
    try:
        if initial_sha:
            out = subprocess.run(
                [git, "diff", "--name-only", initial_sha],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=20,
            )
            changed = [line.strip() for line in out.stdout.splitlines() if line.strip()]
            st = subprocess.run(
                [git, "diff", "--stat", initial_sha],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=20,
            )
            stat = st.stdout.strip()
        untracked = subprocess.run(
            [git, "ls-files", "--others", "--exclude-standard"],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=20,
        )
        for line in untracked.stdout.splitlines():
            line = line.strip()
            if line and line not in changed:
                changed.append(line)
    except Exception:  # noqa: BLE001
        pass
    return stat, changed


# -----------------------------------------------------------------------------
# Subprocess / toolchain helpers
# -----------------------------------------------------------------------------


def run_cmd(
    cmd: Sequence[str],
    cwd: Path | str,
    timeout: float = 60.0,
    env: dict[str, str] | None = None,
    input: str | None = None,
) -> subprocess.CompletedProcess:
    """Run a command in `cwd` and return the CompletedProcess (never raises on non-zero exit).

    On timeout the process (group) is killed and a CompletedProcess with returncode 124 is
    returned. `stdout`/`stderr` are always strings.
    """
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    try:
        return subprocess.run(
            list(cmd),
            cwd=str(cwd),
            env=merged_env,
            input=input,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return subprocess.CompletedProcess(list(cmd), 124, out, err + f"\n[run_cmd] timed out after {timeout}s")


def find_go() -> str | None:
    """Locate a `go` binary portably (PATH, mise shims/installs, Homebrew, /usr/local/go)."""
    cand = shutil.which("go")
    if cand and Path(cand).exists():
        return cand
    home = Path.home()
    candidates: list[Path] = [
        home / ".local" / "share" / "mise" / "shims" / "go",
        home / ".local" / "share" / "mise" / "installs" / "go" / "latest" / "bin" / "go",
        Path("/usr/local/go/bin/go"),
        Path("/opt/homebrew/bin/go"),
        Path("/usr/local/bin/go"),
    ]
    installs = home / ".local" / "share" / "mise" / "installs" / "go"
    if installs.is_dir():
        candidates.extend(sorted(installs.glob("*/bin/go"), reverse=True))
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def go_env() -> dict[str, str]:
    """Environment for hermetic Go builds/tests."""
    env = dict(os.environ)
    env.update({"GOPROXY": "off", "GOTOOLCHAIN": "local", "GOFLAGS": "", "CGO_ENABLED": "1"})
    return env


def run_go_visible(workdir: Path, timeout: float = 90.0, race: bool = False) -> tuple[bool | None, str]:
    """Run the workspace's visible Go test suite. Returns (ok, output)."""
    go = find_go()
    if not go or not (Path(workdir) / "go.mod").exists():
        return None, "no go toolchain or go.mod"
    cmd = [go, "test", "./...", "-count=1", f"-timeout={int(max(5, timeout - 5))}s"]
    if race:
        cmd.insert(2, "-race")
    try:
        proc = run_cmd(cmd, workdir, timeout=timeout, env=go_env())
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, out[-2000:]


def run_go_hidden(
    workdir: Path,
    test_source: str,
    check_names: Iterable[str],
    timeout: float = 90.0,
    race: bool = True,
    test_prefix: str = "TestHidden",
) -> dict[str, tuple[bool, str]]:
    """Run a hidden Go test file against a copy of `workdir`.

    The hidden test file is written as `zz_hidden_adversarial_test.go` inside a temporary copy
    of the workspace (never in the agent's workspace). Each check is expected to be a Go test
    named `TestHidden_<check_name>` (the check's name prefixed with `TestHidden_`). Returns a
    mapping `check_name -> (passed, detail)`.
    """
    check_names = list(check_names)
    results: dict[str, tuple[bool, str]] = {}

    go = find_go()
    if not go:
        for name in check_names:
            results[name] = (False, "go toolchain not found")
        return results

    src = Path(workdir)
    if not (src / "go.mod").exists():
        for name in check_names:
            results[name] = (False, "go.mod missing in workspace")
        return results

    eval_root = Path(tempfile.mkdtemp(prefix="deep-eng-v2-eval-", dir=temp_root()))
    try:
        eval_dir = eval_root / "pkg"
        shutil.copytree(src, eval_dir, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        # Remove every pre-existing test file so a workspace cannot plant, shadow, or break the
        # hidden adversarial tests with its own test helpers.
        for old in list(eval_dir.rglob("*_test.go")):
            try:
                old.unlink()
            except Exception:  # noqa: BLE001
                pass
        (eval_dir / "zz_hidden_adversarial_test.go").write_text(test_source, encoding="utf-8")

        timeout_s = max(10, int(timeout - 5))
        cmd = [go, "test", "-count=1", "-v", f"-timeout={timeout_s}s", "-run", f"^{test_prefix}"]
        if race:
            cmd.insert(2, "-race")
        proc = run_cmd(cmd, eval_dir, timeout=timeout, env=go_env())
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")

        # Parse `--- PASS: TestHidden_name (...)` / `--- FAIL: TestHidden_name (...)`
        pat = re.compile(r"^---\s+(PASS|FAIL|SKIP):\s+(TestHidden\S*)", re.MULTILINE)
        status: dict[str, str] = {}
        for m in pat.finditer(out):
            status[m.group(2).split("/")[0]] = m.group(1)

        compile_failed = proc.returncode not in (0, 1) or ("[build failed]" in out) or ("[setup failed]" in out)
        tail = out.strip()[-1800:]

        for name in check_names:
            tname = f"{test_prefix}_{name}"
            st = status.get(tname)
            if st == "PASS":
                results[name] = (True, "")
            elif st == "FAIL":
                # Extract the failure block for this test if possible.
                detail = _extract_fail_detail(out, tname) or "test failed"
                results[name] = (False, detail[:500])
            else:
                if compile_failed:
                    results[name] = (False, f"go test build/run failed:\n{tail}")
                else:
                    results[name] = (False, f"hidden test {tname} did not run (exit={proc.returncode}):\n{tail}")
    except Exception as exc:  # noqa: BLE001
        for name in check_names:
            results.setdefault(name, (False, f"{type(exc).__name__}: {exc}"))
    finally:
        shutil.rmtree(eval_root, ignore_errors=True)
    return results


def _extract_fail_detail(out: str, test_name: str) -> str:
    lines = out.splitlines()
    collected: list[str] = []
    capturing = False
    for line in lines:
        if re.match(rf"^\s*---\s+FAIL:\s+{re.escape(test_name)}\b", line):
            capturing = False
            break
        if re.match(rf"^=== RUN\s+{re.escape(test_name)}$", line):
            capturing = True
            continue
        if capturing:
            if line.startswith("=== RUN") or line.startswith("--- PASS") or line.startswith("--- FAIL"):
                break
            if line.strip():
                collected.append(line.strip())
    return "\n".join(collected)[-500:]


def grade_with_hidden_go(
    workdir: Path,
    test_source: str,
    checks: list[tuple[str, float | None]],
    timeout: float = 90.0,
    race: bool = True,
) -> list[CheckResult]:
    """Convenience: run hidden Go checks and convert to CheckResult list."""
    names = [c[0] for c in checks]
    res = run_go_hidden(workdir, test_source, names, timeout=timeout, race=race)
    out: list[CheckResult] = []
    for name, pts in checks:
        passed, detail = res.get(name, (False, "missing result"))
        out.append(CheckResult(name=name, passed=bool(passed), detail=detail, points=pts))
    return out


# -----------------------------------------------------------------------------
# `omp --mode=json` JSONL parser and self-check
# -----------------------------------------------------------------------------


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict):
        return str(content.get("text") or "")
    return ""


def parse_omp_stream(text: str) -> dict:
    """Parse an `omp --mode=json` JSONL stream into benchmark metrics."""
    result = {
        "turns": 0,
        "assistant_messages": 0,
        "tool_calls": 0,
        "tool_names": {},
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "reasoning_tokens": 0,
        "final_text": "",
        "parse_errors": 0,
    }
    assistants: list[dict] = []
    tool_names: dict[str, int] = {}

    def bump_tokens(usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        for src_key, dst_key in (
            ("input", "input_tokens"),
            ("inputTokens", "input_tokens"),
            ("prompt_tokens", "input_tokens"),
            ("output", "output_tokens"),
            ("outputTokens", "output_tokens"),
            ("completion_tokens", "output_tokens"),
            ("cacheRead", "cache_read_tokens"),
            ("cacheReadTokens", "cache_read_tokens"),
            ("reasoningTokens", "reasoning_tokens"),
            ("reasoning", "reasoning_tokens"),
        ):
            val = usage.get(src_key)
            if isinstance(val, (int, float)):
                result[dst_key] += int(val)

    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except Exception:  # noqa: BLE001
            result["parse_errors"] += 1
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type") or ev.get("event")
        if etype == "turn_start":
            result["turns"] += 1
        elif etype in ("tool_execution_start", "tool_start", "tool_call"):
            result["tool_calls"] += 1
            tname = str(ev.get("toolName") or ev.get("name") or "unknown")
            tool_names[tname] = tool_names.get(tname, 0) + 1
        elif etype == "message_end":
            msg = ev.get("message") or {}
            if isinstance(msg, dict):
                bump_tokens(msg.get("usage") if isinstance(msg.get("usage"), dict) else ev.get("usage"))
                if msg.get("role") == "assistant":
                    result["assistant_messages"] += 1
                    assistants.append(msg)
        elif etype == "assistant":
            result["assistant_messages"] += 1
            if isinstance(ev.get("message"), dict):
                assistants.append(ev["message"])
            elif isinstance(ev.get("content"), (str, list)):
                assistants.append({"role": "assistant", "content": ev.get("content")})
            bump_tokens(ev.get("usage") if isinstance(ev.get("usage"), dict) else None)
        elif etype == "result":
            if isinstance(ev.get("usage"), dict):
                bump_tokens(ev["usage"])
            if isinstance(ev.get("content"), (str, list)):
                assistants.append({"role": "assistant", "content": ev["content"]})
        elif etype is None and ev.get("role") == "assistant":
            result["assistant_messages"] += 1
            assistants.append(ev)
            if isinstance(ev.get("usage"), dict):
                bump_tokens(ev["usage"])

    result["tool_names"] = tool_names
    if result["turns"] == 0 and (assistants or result["tool_calls"]):
        result["turns"] = 1
    if assistants:
        result["final_text"] = _extract_text(assistants[-1].get("content"))
    return result


_SYNTHETIC_OMP_STREAM = "\n".join(
    [
        json.dumps({"type": "turn_start"}),
        json.dumps(
            {
                "type": "tool_execution_start",
                "toolCallId": "c1",
                "toolName": "read",
                "args": {"path": "ISSUE.md"},
            }
        ),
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
        json.dumps(
            {
                "type": "tool_execution_start",
                "toolCallId": "c2",
                "toolName": "bash",
                "args": {"command": "go test ./..."},
            }
        ),
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "all tests pass"}],
                    "usage": {"input": 200, "output": 20, "cacheRead": 50, "reasoningTokens": 7},
                },
            }
        ),
        json.dumps({"type": "turn_end"}),
    ]
)


def verify_jsonl_parser() -> None:
    parsed = parse_omp_stream(_SYNTHETIC_OMP_STREAM)
    assert parsed["turns"] == 2, parsed
    assert parsed["assistant_messages"] == 2, parsed
    assert parsed["tool_calls"] == 2, parsed
    assert parsed["tool_names"] == {"read": 1, "bash": 1}, parsed
    assert parsed["input_tokens"] == 300, parsed
    assert parsed["output_tokens"] == 30, parsed
    assert parsed["cache_read_tokens"] == 50, parsed
    assert parsed["reasoning_tokens"] == 12, parsed
    assert parsed["final_text"] == "all tests pass", parsed
    assert parsed["parse_errors"] == 0, parsed

    fallback = parse_omp_stream(
        "\n".join(
            [
                json.dumps({"type": "turn_start"}),
                json.dumps(
                    {
                        "type": "assistant",
                        "content": "plain",
                        "usage": {"inputTokens": 7, "outputTokens": 3},
                    }
                ),
            ]
        )
    )
    assert fallback["final_text"] == "plain" and fallback["input_tokens"] == 7 and fallback["output_tokens"] == 3
    assert fallback["turns"] == 1
