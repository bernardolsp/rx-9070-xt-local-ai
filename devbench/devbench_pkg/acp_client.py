"""Standard JSON-RPC 2.0 Agent Client Protocol (ACP v1) stdio client."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ToolCallRecord:
    tool_call_id: str
    name: str
    title: str = ""
    kind: str = ""
    status: str = "pending"
    raw_input: Any = None
    raw_output_preview: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    failed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "title": self.title,
            "kind": self.kind,
            "status": self.status,
            "raw_input": self.raw_input,
            "raw_output_preview": self.raw_output_preview,
            "duration_s": round(max(0.0, self.finished_at - self.started_at), 3) if self.finished_at else 0.0,
            "failed": self.failed,
        }


@dataclass
class TurnTrace:
    turn_index: int
    turn_kind: str  # initial | clarification | pivot | recovery
    prompt: str
    started_at: float
    finished_at: float = 0.0
    first_event_s: float | None = None
    stop_reason: str = ""
    assistant_text: str = ""
    thought_text: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    permission_requests: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    max_context_used: int = 0
    context_size: int = 0
    error: str = ""

    @property
    def duration_s(self) -> float:
        return round(max(0.0, self.finished_at - self.started_at), 3) if self.finished_at else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "turn_kind": self.turn_kind,
            "prompt": self.prompt,
            "duration_s": self.duration_s,
            "first_event_s": round(self.first_event_s, 3) if self.first_event_s is not None else None,
            "stop_reason": self.stop_reason,
            "assistant_text": self.assistant_text,
            "thought_chars": len(self.thought_text),
            "tool_calls": [t.to_dict() for t in self.tool_calls],
            "permission_requests": self.permission_requests,
            "usage": self.usage,
            "max_context_used": self.max_context_used,
            "context_size": self.context_size,
            "error": self.error,
        }


class ACPClient:
    """Drives any ACP v1 stdio agent (omp --mode=acp, opencode acp, custom ACP servers)."""

    def __init__(
        self,
        cmd: list[str],
        cwd: Path,
        env: dict[str, str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.cmd = cmd
        self.cwd = cwd
        self.env = env
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._rx_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._log_fh = None
        self._lock = threading.Lock()
        self.agent_info: dict[str, Any] = {}
        self.agent_capabilities: dict[str, Any] = {}
        self.session_id: str = ""
        self.config_options: list[dict[str, Any]] = []

    def start(self) -> None:
        merged_env = dict(os.environ)
        if self.env:
            merged_env.update(self.env)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = self.log_path.open("w", encoding="utf-8")

        self.proc = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            env=merged_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _log_wire(self, direction: str, payload: Any) -> None:
        if not self._log_fh:
            return
        with self._lock:
            self._log_fh.write(json.dumps({"ts": round(time.time(), 3), "dir": direction, "msg": payload}) + "\n")
            self._log_fh.flush()

    def _read_stdout(self) -> None:
        assert self.proc and self.proc.stdout
        try:
            for raw in self.proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    self._log_wire("in", msg)
                    self._rx_queue.put(msg)
                except json.JSONDecodeError:
                    self._stderr_lines.append(f"[non-json stdout] {line[:300]}")
        finally:
            self._rx_queue.put(None)

    def _read_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        for raw in self.proc.stderr:
            self._stderr_lines.append(raw.rstrip("\n"))
            if len(self._stderr_lines) > 400:
                self._stderr_lines = self._stderr_lines[-400:]

    def _send(self, obj: dict[str, Any]) -> None:
        assert self.proc and self.proc.stdin
        self._log_wire("out", obj)
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _handle_server_request(self, msg: dict[str, Any], active_turn: TurnTrace | None = None) -> None:
        """Respond to ACP server->client requests such as session/request_permission."""
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "session/request_permission":
            options = params.get("options") or []
            chosen = None
            for opt in options:
                if opt.get("kind") in ("allow_always", "allow_once", "allow"):
                    chosen = opt.get("optionId")
                    break
            if not chosen and options:
                chosen = options[0].get("optionId", "allow")
            if active_turn is not None:
                active_turn.permission_requests.append(
                    {
                        "tool": params.get("toolCall", {}).get("title") or params.get("toolCall", {}).get("name"),
                        "chosen": chosen,
                    }
                )
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"outcome": {"outcome": "selected", "optionId": chosen or "allow"}},
                }
            )
            return

        # Unsupported optional client capability method
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not implemented by devbench client: {method}"},
            }
        )

    def _call(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        rid = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"ACP {method} timed out after {timeout}s")
            try:
                msg = self._rx_queue.get(timeout=min(rem, 1.0))
            except queue.Empty:
                continue
            if msg is None:
                err_tail = "\n".join(self._stderr_lines[-15:])
                raise RuntimeError(f"ACP server exited unexpectedly during {method}. stderr:\n{err_tail}")
            if msg.get("id") == rid and ("result" in msg or "error" in msg):
                if "error" in msg:
                    raise RuntimeError(f"ACP {method} error: {msg['error']}")
                return msg["result"]
            if "method" in msg and "id" in msg:
                self._handle_server_request(msg)

    def initialize(self, timeout: float = 30.0) -> dict[str, Any]:
        res = self._call(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
                "clientInfo": {"name": "devbench", "version": "0.1.0"},
            },
            timeout=timeout,
        )
        self.agent_info = res.get("agentInfo") or {}
        self.agent_capabilities = res.get("agentCapabilities") or {}
        return res

    def new_session(self, cwd: Path, mcp_servers: list[Any] | None = None, timeout: float = 30.0) -> str:
        res = self._call(
            "session/new",
            {"cwd": str(cwd), "mcpServers": mcp_servers or []},
            timeout=timeout,
        )
        self.session_id = str(res["sessionId"])
        self.config_options = res.get("configOptions") or []
        return self.session_id

    def set_config_option(self, config_id: str, value: str, timeout: float = 15.0) -> dict[str, Any] | None:
        try:
            return self._call(
                "session/set_config_option",
                {"sessionId": self.session_id, "configId": config_id, "value": value},
                timeout=timeout,
            )
        except Exception:
            return None

    def prompt(
        self,
        text: str,
        *,
        turn_index: int,
        turn_kind: str,
        timeout: float = 600.0,
        on_progress: Any = None,
    ) -> TurnTrace:
        rid = self._next_id
        self._next_id += 1
        trace = TurnTrace(
            turn_index=turn_index,
            turn_kind=turn_kind,
            prompt=text,
            started_at=time.monotonic(),
        )
        tool_map: dict[str, ToolCallRecord] = {}
        assistant_chunks: list[str] = []
        thought_chunks: list[str] = []

        self._send(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "session/prompt",
                "params": {
                    "sessionId": self.session_id,
                    "prompt": [{"type": "text", "text": text}],
                },
            }
        )

        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                trace.error = f"Turn timed out after {timeout}s"
                trace.stop_reason = "timeout"
                # Attempt clean ACP cancellation
                try:
                    self._send(
                        {
                            "jsonrpc": "2.0",
                            "method": "session/cancel",
                            "params": {"sessionId": self.session_id},
                        }
                    )
                except Exception:
                    pass
                break

            try:
                msg = self._rx_queue.get(timeout=min(rem, 1.0))
            except queue.Empty:
                continue

            if msg is None:
                trace.error = "ACP server closed stdout unexpectedly: " + " | ".join(self._stderr_lines[-5:])
                trace.stop_reason = "eof"
                break

            # Response to our session/prompt request
            if msg.get("id") == rid and ("result" in msg or "error" in msg):
                if "error" in msg:
                    trace.error = json.dumps(msg["error"])
                    trace.stop_reason = "error"
                else:
                    result = msg["result"] or {}
                    trace.stop_reason = str(result.get("stopReason") or "end_turn")
                    if isinstance(result.get("usage"), dict):
                        trace.usage = result["usage"]
                break

            # Server-to-client request (e.g., permission)
            if "method" in msg and "id" in msg:
                self._handle_server_request(msg, active_turn=trace)
                continue

            # session/update notifications
            if msg.get("method") == "session/update":
                upd = (msg.get("params") or {}).get("update") or {}
                utype = upd.get("sessionUpdate", "")
                now = time.monotonic()
                if trace.first_event_s is None and utype in (
                    "agent_thought_chunk",
                    "agent_message_chunk",
                    "tool_call",
                ):
                    trace.first_event_s = now - trace.started_at

                if utype == "agent_message_chunk":
                    content = upd.get("content") or {}
                    if isinstance(content, dict) and content.get("type") == "text":
                        assistant_chunks.append(str(content.get("text", "")))
                elif utype == "agent_thought_chunk":
                    content = upd.get("content") or {}
                    if isinstance(content, dict) and content.get("type") == "text":
                        thought_chunks.append(str(content.get("text", "")))
                elif utype == "tool_call":
                    tc_id = str(upd.get("toolCallId") or f"tc_{len(trace.tool_calls)}")
                    rec = ToolCallRecord(
                        tool_call_id=tc_id,
                        name=str(upd.get("name") or upd.get("title") or "tool"),
                        title=str(upd.get("title") or ""),
                        kind=str(upd.get("kind") or ""),
                        status=str(upd.get("status") or "pending"),
                        raw_input=upd.get("rawInput"),
                        started_at=now,
                    )
                    tool_map[tc_id] = rec
                    trace.tool_calls.append(rec)
                    if on_progress:
                        on_progress(f"tool:{rec.name} ({rec.title[:60]})")
                elif utype == "tool_call_update":
                    tc_id = str(upd.get("toolCallId") or "")
                    rec = tool_map.get(tc_id)
                    if rec:
                        if upd.get("rawInput"):
                            rec.raw_input = upd.get("rawInput")
                        if upd.get("title") and (not rec.title or rec.title == rec.name):
                            rec.title = str(upd.get("title"))
                        st = str(upd.get("status") or rec.status)
                        rec.status = st
                        if st in ("completed", "failed", "error", "cancelled"):
                            rec.finished_at = now
                        if st in ("failed", "error"):
                            rec.failed = True
                        raw_out = upd.get("rawOutput")
                        if raw_out is not None:
                            s = json.dumps(raw_out) if not isinstance(raw_out, str) else raw_out
                            rec.raw_output_preview = s[:300]
                            if isinstance(raw_out, dict) and raw_out.get("isError"):
                                rec.failed = True
                elif utype == "usage_update":
                    used = int(upd.get("used") or 0)
                    size = int(upd.get("size") or 0)
                    if used > trace.max_context_used:
                        trace.max_context_used = used
                    if size > 0:
                        trace.context_size = size

        trace.finished_at = time.monotonic()
        trace.assistant_text = "".join(assistant_chunks)
        trace.thought_text = "".join(thought_chunks)
        return trace

    def close(self) -> None:
        if self.proc:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
            for stream in (self.proc.stdout, self.proc.stderr):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self.proc = None
        if self._log_fh:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines[-30:])
