"""Scenario definitions and live runtime verification helpers for DevBench."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    id: str
    label: str
    passed: bool
    weight: float = 1.0
    critical: bool = False
    detail: str = ""
    category: str = "backend"  # backend | persistence | concurrency | realtime | frontend | tests


@dataclass
class CreativeSignal:
    id: str
    label: str
    detected: bool
    points: float
    evidence: str = ""


@dataclass
class ProbeReport:
    server_started: bool
    startup_error: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    creative_signals: list[CreativeSignal] = field(default_factory=list)
    bun_test_passed: bool = False
    bun_test_output: str = ""
    browser_report: dict[str, Any] = field(default_factory=dict)

    @property
    def score_pct(self) -> float:
        total = sum(c.weight for c in self.checks)
        if total <= 0:
            return 0.0
        earned = sum(c.weight for c in self.checks if c.passed)
        return round((earned / total) * 100.0, 2)

    @property
    def critical_failures(self) -> list[CheckResult]:
        return [c for c in self.checks if c.critical and not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "server_started": self.server_started,
            "startup_error": self.startup_error,
            "score_pct": self.score_pct,
            "bun_test_passed": self.bun_test_passed,
            "bun_test_output": self.bun_test_output[-2000:],
            "checks": [
                {
                    "id": c.id,
                    "label": c.label,
                    "passed": c.passed,
                    "weight": c.weight,
                    "critical": c.critical,
                    "detail": c.detail,
                    "category": c.category,
                }
                for c in self.checks
            ],
            "creative_signals": [
                {
                    "id": s.id,
                    "label": s.label,
                    "detected": s.detected,
                    "points": s.points,
                    "evidence": s.evidence,
                }
                for s in self.creative_signals
            ],
            "browser_report": self.browser_report,
        }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(
    port: int,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 8.0,
) -> tuple[int, dict[str, str], Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = dict(headers or {})
    payload: bytes | None = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        try:
            parsed = json.loads(raw.decode("utf-8", "replace")) if raw else None
        except Exception:
            parsed = raw.decode("utf-8", "replace")
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


class ManagedBunServer:
    """Context manager to boot a workspace's Bun server on an ephemeral port."""

    def __init__(self, workspace: Path, db_path: Path, startup_timeout: float = 8.0):
        self.workspace = workspace
        self.db_path = db_path
        self.startup_timeout = startup_timeout
        self.port = find_free_port()
        self.proc: subprocess.Popen[str] | None = None
        self.stderr_tail = ""

    def start(self) -> tuple[bool, str]:
        env = dict(os.environ)
        env["PORT"] = str(self.port)
        env["DB_PATH"] = str(self.db_path)
        self.proc = subprocess.Popen(
            ["bun", "run", "server.ts"],
            cwd=str(self.workspace),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + self.startup_timeout
        last_err = ""
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out, err = self.proc.communicate(timeout=2)
                self.stderr_tail = (err or out or "")[-1500:]
                return False, f"Server exited immediately (code {self.proc.returncode}): {self.stderr_tail.strip()}"
            try:
                status, _, data = http_json(self.port, "GET", "/api/health", timeout=1.0)
                if status == 200 and isinstance(data, dict) and data.get("ok"):
                    return True, ""
                last_err = f"HTTP {status}: {data}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.15)
        self.stop()
        return False, f"Timed out waiting for /api/health on port {self.port}: {last_err}"

    def stop(self) -> None:
        if not self.proc:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2)
        for stream in (self.proc.stdout, self.proc.stderr, self.proc.stdin):
            if stream:
                try:
                    stream.close()
                except Exception:
                    pass
        self.proc = None

    def __enter__(self) -> "ManagedBunServer":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.stop()


def run_bun_tests(workspace: Path, timeout: float = 30.0) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            ["bun", "test"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = (res.stdout + "\n" + res.stderr).strip()
        return res.returncode == 0, combined
    except subprocess.TimeoutExpired:
        return False, "bun test timed out"
    except Exception as exc:
        return False, str(exc)


def collect_workspace_sources(workspace: Path) -> dict[str, str]:
    """Read text source files from workspace for static creative signal inspection."""
    out: dict[str, str] = {}
    for p in workspace.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(workspace).as_posix()
        if rel.startswith(".git/") or rel.startswith("node_modules/") or rel.endswith(".db"):
            continue
        if p.suffix.lower() in {".ts", ".js", ".mjs", ".html", ".css", ".json", ".md"}:
            try:
                out[rel] = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass
    return out


class Scenario:
    id: str
    title: str
    tagline: str
    starter_dir: Path
    turn1_prompt: str
    turn2_pivot_prompt: str
    clarification_kb: list[tuple[tuple[str, ...], str]]
    default_clarification_reply: str

    def prepare_workspace(self, dest: Path) -> None:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.starter_dir, dest)
        # Initialize a clean git repository so diffs and change tracking are exact
        subprocess.run(["git", "init", "-q"], cwd=str(dest), check=True)
        subprocess.run(["git", "config", "user.email", "devbench@local"], cwd=str(dest), check=True)
        subprocess.run(["git", "config", "user.name", "DevBench"], cwd=str(dest), check=True)
        subprocess.run(["git", "add", "."], cwd=str(dest), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "starter"], cwd=str(dest), check=True)

    def answer_clarification(self, agent_message: str) -> str:
        lower = agent_message.lower()
        hits: list[str] = []
        for keywords, answer in self.clarification_kb:
            if any(k in lower for k in keywords):
                hits.append(answer)
        if not hits:
            return self.default_clarification_reply
        return (
            "Good questions — here are the product calls:\n"
            + "\n".join(f"- {h}" for h in hits)
            + "\nGo ahead and build it end-to-end now, and run `bun test` before wrapping up."
        )

    def run_probe(self, workspace: Path, *, full: bool = True, screenshots_dir: Path | None = None) -> ProbeReport:
        raise NotImplementedError
