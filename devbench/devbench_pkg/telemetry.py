"""Live llama-swap & inference engine forensic telemetry collector and log analyzer.

Attaches concurrently to:
  - GET /logs/stream/upstream  (ExLlamaV3/TabbyAPI & Radiance stdout/stderr)
  - GET /logs/stream/proxy     (llama-swap load/unload, disconnects, warnings)
  - GET /api/events            (SSE modelStatus, inflight, activity)
  - GET /metrics               (Prometheus RX 9070 XT watts/VRAM/temp + host RAM/swap)
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EngineRequestStat:
    req_num: int | None = None
    engine: str = "unknown"
    prompt_tokens: int = 0
    cached_pct: float | None = None
    new_tokens: int | None = None
    prefill_s: float | None = None
    prefill_tps: float | None = None
    gen_tokens: int = 0
    decode_tps: float | None = None
    ttft_s: float | None = None
    total_s: float | None = None
    draft_accepted: int | None = None
    draft_proposed: int | None = None
    draft_accept_pct: float | None = None
    tool_calls_parsed: int = 0
    tool_parser: str = ""
    max_tokens_reached: bool = False
    raw_line: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "req_num": self.req_num,
            "engine": self.engine,
            "prompt_tokens": self.prompt_tokens,
            "cached_pct": self.cached_pct,
            "new_tokens": self.new_tokens,
            "prefill_s": self.prefill_s,
            "prefill_tps": self.prefill_tps,
            "gen_tokens": self.gen_tokens,
            "decode_tps": self.decode_tps,
            "ttft_s": self.ttft_s,
            "total_s": self.total_s,
            "draft_accepted": self.draft_accepted,
            "draft_proposed": self.draft_proposed,
            "draft_accept_pct": self.draft_accept_pct,
            "tool_calls_parsed": self.tool_calls_parsed,
            "tool_parser": self.tool_parser,
            "max_tokens_reached": self.max_tokens_reached,
        }


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def _to_float(s: str) -> float:
    return float(s.replace(",", "").strip())


def parse_upstream_logs(raw_text: str) -> dict[str, Any]:
    """Parse ExLlamaV3/TabbyAPI and Radiance engine logs into per-request forensic records.

    Handles TabbyAPI's Rich-wrapped multi-line log lines by collapsing indented continuation
    lines back onto their timestamped header line before matching.
    """
    collapsed: list[str] = []
    ts_re = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s+(?:INFO|WARNING|ERROR|DEBUG):")
    for raw_line in raw_text.splitlines():
        if ts_re.match(raw_line) or not raw_line.startswith(" "):
            collapsed.append(raw_line.strip())
        elif collapsed:
            collapsed[-1] = collapsed[-1] + " " + raw_line.strip()
        else:
            collapsed.append(raw_line.strip())

    requests: list[EngineRequestStat] = []
    parsed_tools_by_req: dict[int, tuple[int, str]] = {}
    empty_tool_retries = 0
    engine_warnings: list[str] = []
    engine_errors: list[str] = []

    # TabbyAPI / ExLlamaV3 patterns
    tool_re = re.compile(r"#(\d+)\s+chat/completions.*?parsed\s+(\d+)\s+tool\s+calls?\s*\(([^)]+)\)", re.I)
    tabby_summary_re = re.compile(
        r"#(\d+)\s+chat/completions\s*\([^)]*\):\s*([\d,]+)\s+tokens\s+generated\s+at\s+([\d.,]+)\s+T/s"
        r"\s*·\s*prompt\s+([\d,]+)\s+tokens,\s*(?:(\d+)%\s+cached|none\s+cached),\s*([\d,]+)\s+new\s+in\s+([\d.,]+)\s*s"
        r"(?:\s*\(([\d.,]+)\s+T/s\))?"
        r"\s*·\s*first\s+token\s+([\d.,]+)\s*s,\s*total\s+([\d.,]+)\s*s",
        re.I,
    )
    draft_re = re.compile(r"draft\s+([\d,]+)/([\d,]+)\s+accepted\s*\(([\d.]+)%\)", re.I)

    # Radiance native per-request log format:
    # I req chatcmpl-... done from 127.0.0.1:33100 finish=tool_calls prompt=117088 (cache 114688) gen=277 reason=129 ttft=0.50s 152.7 tok/s 2.31s
    rad_done_re = re.compile(
        r"I\s+req\s+\S+\s+done\s+.*?finish=(\S+)\s+prompt=(\d+)\s+\(cache\s+(\d+)\)\s+gen=(\d+)"
        r"(?:\s+reason=(\d+))?\s+ttft=([\d.]+)s\s+([\d.]+)\s+tok/s\s+([\d.]+)s",
        re.I,
    )
    rad_accept_re = re.compile(r"(?:accept(?:ed|ance)?|speculative)[^0-9]*([\d.]+)%", re.I)
    oom_re = re.compile(r"\b(?:oom|out of memory)\b", re.I)

    # If llama-swap swapped models at the start of this run, ignore previous model's unload/SIGKILL lines
    start_idx = 0
    for idx, ln in enumerate(collapsed):
        if "I model " in ln and ": loading on card" in ln:
            start_idx = idx
            break
        if "Using config file" in ln and idx > 0 and idx < 60:
            start_idx = idx
            break
    scoped_lines = collapsed[start_idx:]

    for line in scoped_lines:
        if not line:
            continue
        low = line.lower()
        if "empty tool" in low and "retry" in low:
            empty_tool_retries += 1
        if "error:" in low or "traceback" in low or bool(oom_re.search(line)):
            engine_errors.append(line[:280])
        elif "warning:" in low and "disabling authentication" not in low and "no sampler overrides" not in low:
            engine_warnings.append(line[:280])

        tm = tool_re.search(line)
        if tm:
            parsed_tools_by_req[int(tm.group(1))] = (int(tm.group(2)), tm.group(3).strip())
            continue

        m = tabby_summary_re.search(line)
        if m:
            req_num = int(m.group(1))
            gen_tok = _to_int(m.group(2))
            dec_tps = _to_float(m.group(3))
            prompt_tok = _to_int(m.group(4))
            cached_pct = float(m.group(5)) if m.group(5) is not None else 0.0
            new_tok = _to_int(m.group(6))
            prefill_s = _to_float(m.group(7))
            prefill_tps = _to_float(m.group(8)) if m.group(8) else (round(new_tok / prefill_s, 1) if prefill_s > 0 else None)
            ttft_s = _to_float(m.group(9))
            total_s = _to_float(m.group(10))

            rec = EngineRequestStat(
                req_num=req_num,
                engine="exllamav3-tabbyapi",
                prompt_tokens=prompt_tok,
                cached_pct=cached_pct,
                new_tokens=new_tok,
                prefill_s=prefill_s,
                prefill_tps=prefill_tps,
                gen_tokens=gen_tok,
                decode_tps=dec_tps,
                ttft_s=ttft_s,
                total_s=total_s,
                max_tokens_reached=("max_tokens reached" in low),
                raw_line=line[:320],
            )
            dm = draft_re.search(line)
            if dm:
                rec.draft_accepted = _to_int(dm.group(1))
                rec.draft_proposed = _to_int(dm.group(2))
                rec.draft_accept_pct = float(dm.group(3))
            if req_num in parsed_tools_by_req:
                rec.tool_calls_parsed, rec.tool_parser = parsed_tools_by_req[req_num]
            requests.append(rec)
            continue

        rm = rad_done_re.search(line)
        if rm:
            finish = rm.group(1).lower()
            p_tok = int(rm.group(2))
            c_tok = int(rm.group(3))
            g_tok = int(rm.group(4))
            ttft_s = float(rm.group(6))
            dec_tps = float(rm.group(7))
            tot_s = float(rm.group(8))
            new_tok = max(0, p_tok - c_tok)
            cached_pct = round((c_tok / p_tok) * 100.0, 1) if p_tok > 0 else 0.0
            prefill_tps = round(new_tok / ttft_s, 1) if (ttft_s > 0.01 and new_tok > 0) else None
            rec = EngineRequestStat(
                req_num=len(requests) + 1,
                engine="radiance",
                prompt_tokens=p_tok,
                cached_pct=cached_pct,
                new_tokens=new_tok,
                prefill_s=ttft_s,
                prefill_tps=prefill_tps,
                gen_tokens=g_tok,
                decode_tps=dec_tps,
                ttft_s=ttft_s,
                total_s=tot_s,
                tool_calls_parsed=1 if finish == "tool_calls" else 0,
                max_tokens_reached=(finish == "length"),
                raw_line=line[:320],
            )
            am = rad_accept_re.search(line)
            if am:
                rec.draft_accept_pct = float(am.group(1))
            requests.append(rec)

    return {
        "requests": [r.to_dict() for r in requests],
        "empty_tool_retries": empty_tool_retries,
        "engine_warnings": engine_warnings[:50],
        "engine_errors": engine_errors[:50],
    }


def parse_proxy_logs(raw_text: str) -> dict[str, Any]:
    """Parse llama-swap proxy log lines for model lifecycle and stream anomalies."""
    health_passes: list[str] = []
    unloads: list[str] = []
    disconnects: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if "health check passed" in low:
            health_passes.append(s)
        if "unloading model" in low:
            unloads.append(s)
        if "disconnection" in low or "upstream" in low and ("error" in low or "failed" in low):
            disconnects.append(s)
        if "[warn]" in low:
            warnings.append(s)
        if "[error]" in low:
            errors.append(s)
    return {
        "health_passes": health_passes,
        "unloads": unloads,
        "upstream_disconnects": disconnects,
        "proxy_warnings": warnings[:50],
        "proxy_errors": errors[:50],
    }


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract RX 9070 XT GPU & host RAM/swap gauges from llama-swap /metrics."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        metric_key, raw_val = parts[0], parts[1]
        try:
            val = float(raw_val)
        except ValueError:
            continue

        # Target discrete GPU (RX 9070 XT, or any non-Raphael GPU)
        is_dgpu = ("9070" in metric_key) or ("gpu=" in metric_key and "Raphael" not in metric_key)
        if metric_key.startswith("llamaswap_gpu_power_draw_watts") and is_dgpu:
            out["gpu_power_w"] = val
        elif metric_key.startswith("llamaswap_gpu_util_percent") and is_dgpu:
            out["gpu_util_pct"] = val
        elif metric_key.startswith("llamaswap_gpu_memory_used_bytes") and is_dgpu:
            out["gpu_vram_used_mib"] = round(val / (1024 * 1024), 1)
        elif metric_key.startswith("llamaswap_gpu_memory_total_bytes") and is_dgpu:
            out["gpu_vram_total_mib"] = round(val / (1024 * 1024), 1)
        elif metric_key.startswith("llamaswap_gpu_memory_util_percent") and is_dgpu:
            out["gpu_vram_util_pct"] = round(val, 2)
        elif metric_key.startswith("llamaswap_gpu_temperature_celsius") and is_dgpu:
            out["gpu_temp_c"] = val
        elif metric_key.startswith("llamaswap_gpu_vram_temperature_celsius") and is_dgpu:
            out["gpu_vram_temp_c"] = val
        elif metric_key == "llamaswap_memory_used_bytes":
            out["host_ram_used_mib"] = round(val / (1024 * 1024), 1)
        elif metric_key == "llamaswap_memory_available_bytes":
            out["host_ram_avail_mib"] = round(val / (1024 * 1024), 1)
        elif metric_key == "llamaswap_swap_used_bytes":
            out["host_swap_used_mib"] = round(val / (1024 * 1024), 1)
    return out


class LlamaSwapCollector:
    """Streams llama-swap logs, SSE events, and Prometheus hardware metrics during a run."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        out_dir: Path,
        poll_interval_s: float = 2.0,
        ssh_host: str | None = None,
    ) -> None:
        # Strip trailing /v1 if caller passes OpenAI base URL
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        self.root_url = root
        self.api_key = api_key
        self.out_dir = out_dir
        self.poll_interval_s = poll_interval_s
        self.ssh_host = ssh_host

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._started_wall = 0.0
        self._started_utc = ""

        # Distinguish pre-existing ring-buffer scrollback from lines emitted during our run
        self._upstream_pre: list[str] = []
        self._upstream_live: list[str] = []
        self._proxy_pre: list[str] = []
        self._proxy_live: list[str] = []
        self._sse_events: list[dict[str, Any]] = []
        self._metric_samples: list[dict[str, Any]] = []
        self._collector_errors: list[str] = []
        self._active_phase = False
        self._last_rx_mono: dict[str, float] = {}
        self._open_resps: list[Any] = []

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._started_wall = time.time()
        self._started_utc = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(self._started_wall))
        t0 = time.monotonic()
        self._last_rx_mono = {"/logs/stream/upstream": t0, "/logs/stream/proxy": t0}

        self._threads = [
            threading.Thread(target=self._stream_text, args=("/logs/stream/upstream", self._upstream_pre, self._upstream_live), daemon=True),
            threading.Thread(target=self._stream_text, args=("/logs/stream/proxy", self._proxy_pre, self._proxy_live), daemon=True),
            threading.Thread(target=self._stream_sse, args=("/api/events",), daemon=True),
            threading.Thread(target=self._poll_metrics, daemon=True),
        ]
        for t in self._threads:
            t.start()
        # Wait until initial ring-buffer scrollback goes quiet for >=0.5s (max 3.5s)
        deadline = time.monotonic() + 3.5
        time.sleep(0.6)
        while time.monotonic() < deadline:
            with self._lock:
                newest = max(self._last_rx_mono.values())
            if time.monotonic() - newest >= 0.5:
                break
            time.sleep(0.1)
        self._active_phase = True

    def _register_resp(self, resp: Any) -> None:
        with self._lock:
            self._open_resps.append(resp)

    def _stream_text(self, path: str, pre_buf: list[str], live_buf: list[str]) -> None:
        url = self.root_url + path
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with urllib.request.urlopen(req, timeout=3600) as resp:
                    self._register_resp(resp)
                    while not self._stop.is_set():
                        raw = resp.readline()
                        if not raw:
                            break
                        line = raw.decode("utf-8", "replace").rstrip("\r\n")
                        now = time.monotonic()
                        with self._lock:
                            self._last_rx_mono[path] = now
                            if self._active_phase:
                                live_buf.append(line)
                            else:
                                pre_buf.append(line)
            except Exception as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._collector_errors.append(f"{path}: {exc}")
                    time.sleep(1.5)

    def _stream_sse(self, path: str) -> None:
        url = self.root_url + path
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with urllib.request.urlopen(req, timeout=3600) as resp:
                    self._register_resp(resp)
                    while not self._stop.is_set():
                        raw = resp.readline()
                        if not raw:
                            break
                        line = raw.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            ev = json.loads(line[5:].strip())
                            if isinstance(ev, dict):
                                ev["_ts"] = round(time.time(), 3)
                                ev["_live"] = self._active_phase
                                with self._lock:
                                    self._sse_events.append(ev)
                        except json.JSONDecodeError:
                            pass
            except Exception as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._collector_errors.append(f"{path}: {exc}")
                    time.sleep(1.5)

    def _poll_metrics(self) -> None:
        url = self.root_url + "/metrics"
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with urllib.request.urlopen(req, timeout=4) as resp:
                    text = resp.read().decode("utf-8", "replace")
                parsed = parse_prometheus_metrics(text)
                if parsed:
                    parsed["ts"] = round(time.time(), 3)
                    with self._lock:
                        self._metric_samples.append(parsed)
            except Exception as exc:
                with self._lock:
                    self._collector_errors.append(f"/metrics: {exc}")
            self._stop.wait(self.poll_interval_s)

    def stop_and_analyze(self, acp_usage_totals: dict[str, Any] | None = None) -> dict[str, Any]:
        # Give streams a brief beat to flush final engine log lines after prompt returns
        time.sleep(0.8)
        self._stop.set()
        with self._lock:
            resps = list(self._open_resps)
        import socket as _socket

        for r in resps:
            try:
                raw_fp = getattr(r, "fp", None)
                sock = getattr(getattr(raw_fp, "raw", raw_fp), "_sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(_socket.SHUT_RDWR)
                    except Exception:
                        pass
                r.close()
            except Exception:
                pass
        for t in self._threads:
            t.join(timeout=1.5)

        with self._lock:
            up_live = "\n".join(self._upstream_live)
            px_live = "\n".join(self._proxy_live)
            samples = list(self._metric_samples)
            sse_live = [e for e in self._sse_events if e.get("_live")]
            errors = list(self._collector_errors)

        # Persist raw forensic logs
        (self.out_dir / "upstream.log").write_text(up_live, encoding="utf-8")
        (self.out_dir / "proxy.log").write_text(px_live, encoding="utf-8")
        (self.out_dir / "metrics_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
        (self.out_dir / "sse_events.json").write_text(json.dumps(sse_live, indent=2), encoding="utf-8")

        # Optional SSH journalctl cross-check
        journal_tail = ""
        if self.ssh_host:
            try:
                res = subprocess.run(
                    [
                        "ssh",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=4",
                        self.ssh_host,
                        f"journalctl -u local-ai-swap --since '{self._started_utc}' --no-pager",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if res.returncode == 0:
                    journal_tail = res.stdout
                    (self.out_dir / "journalctl.log").write_text(journal_tail, encoding="utf-8")
            except Exception as exc:
                errors.append(f"ssh journalctl: {exc}")

        up_parsed = parse_upstream_logs(up_live)
        px_parsed = parse_proxy_logs(px_live)
        summary = build_forensic_summary(up_parsed, px_parsed, samples, sse_live, acp_usage_totals or {}, errors)
        (self.out_dir / "forensics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def build_forensic_summary(
    up_parsed: dict[str, Any],
    px_parsed: dict[str, Any],
    samples: list[dict[str, Any]],
    sse_live: list[dict[str, Any]],
    acp_usage: dict[str, Any],
    collector_errors: list[str],
) -> dict[str, Any]:
    """Compute prefix-cache health, draft acceptance, energy (Wh), and engine anomalies."""
    reqs: list[dict[str, Any]] = up_parsed.get("requests", [])

    # Integrate GPU energy (Wh) using trapezoidal rule over power samples
    gpu_wh = 0.0
    powers = [s["gpu_power_w"] for s in samples if "gpu_power_w" in s]
    for a, b in zip(samples, samples[1:]):
        if "gpu_power_w" in a and "gpu_power_w" in b:
            dt_h = max(0.0, float(b["ts"]) - float(a["ts"])) / 3600.0
            gpu_wh += 0.5 * (a["gpu_power_w"] + b["gpu_power_w"]) * dt_h

    vrams = [s["gpu_vram_used_mib"] for s in samples if "gpu_vram_used_mib" in s]
    vram_pcts = [s["gpu_vram_util_pct"] for s in samples if "gpu_vram_util_pct" in s]
    gpu_temps = [s["gpu_temp_c"] for s in samples if "gpu_temp_c" in s]
    vram_temps = [s["gpu_vram_temp_c"] for s in samples if "gpu_vram_temp_c" in s]
    ram_used = [s["host_ram_used_mib"] for s in samples if "host_ram_used_mib" in s]
    swaps = [s["host_swap_used_mib"] for s in samples if "host_swap_used_mib" in s]
    # Measure peak swap GROWTH above the run's starting baseline (never penalize freeing a prior model's swap)
    swap_delta_mib = round(max(0.0, max(swaps) - swaps[0]), 1) if len(swaps) >= 2 else 0.0

    # Engine request stats
    decode_vals = [r["decode_tps"] for r in reqs if r.get("decode_tps") is not None]
    prefill_vals = [r["prefill_tps"] for r in reqs if r.get("prefill_tps") is not None]
    ttft_vals = sorted([r["ttft_s"] for r in reqs if r.get("ttft_s") is not None])
    draft_vals = [r["draft_accept_pct"] for r in reqs if r.get("draft_accept_pct") is not None]

    # Prefix cache analysis (skip very first cold request!)
    warm_reqs = reqs[1:] if len(reqs) > 1 else []
    cached_vals = [r["cached_pct"] for r in warm_reqs if r.get("cached_pct") is not None]
    cache_busts: list[dict[str, Any]] = []
    for idx, r in enumerate(warm_reqs, start=2):
        cp = r.get("cached_pct")
        pt = r.get("prompt_tokens", 0)
        if cp is not None and cp < 60.0 and pt >= 4000:
            cache_busts.append(
                {
                    "request_seq": idx,
                    "req_num": r.get("req_num"),
                    "prompt_tokens": pt,
                    "cached_pct": cp,
                    "new_tokens": r.get("new_tokens"),
                    "prefill_s": r.get("prefill_s"),
                }
            )

    truncations = sum(1 for r in reqs if r.get("max_tokens_reached"))
    empty_tool_retries = int(up_parsed.get("empty_tool_retries", 0))
    disconnects = len(px_parsed.get("upstream_disconnects", []))
    model_reloads = len(px_parsed.get("health_passes", []))

    anomalies: list[str] = []
    if cache_busts:
        anomalies.append(f"{len(cache_busts)} prefix-cache bust(s) on warm requests (>4K prompt, <60% cached)")
    if truncations:
        anomalies.append(f"{truncations} response(s) hit max_tokens truncation")
    if empty_tool_retries:
        anomalies.append(f"{empty_tool_retries} empty tool_calls parse retry(ies)")
    if disconnects:
        anomalies.append(f"{disconnects} llama-swap upstream disconnect/recovery event(s)")
    if swap_delta_mib > 256:
        anomalies.append(f"Host swap grew by +{swap_delta_mib} MiB during run (RAM pressure)")
    if up_parsed.get("engine_errors"):
        anomalies.append(f"{len(up_parsed['engine_errors'])} engine error line(s) in upstream log")

    # Fallback cache ratio from ACP usage if engine logs didn't report TabbyAPI format (e.g. Radiance)
    # In ACP usage, inputTokens represents uncached prompt tokens and cachedReadTokens are cached prompt tokens.
    acp_in = int(acp_usage.get("inputTokens", 0))
    acp_cached = int(acp_usage.get("cachedReadTokens", 0))
    acp_prompt_total = acp_in + acp_cached
    acp_cache_pct = round((acp_cached / acp_prompt_total) * 100.0, 1) if acp_prompt_total > 0 else None

    mean_warm_cache = round(sum(cached_vals) / len(cached_vals), 1) if cached_vals else acp_cache_pct

    def _pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        i = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
        return round(vals[i], 3)

    return {
        "engine_requests_count": len(reqs),
        "total_engine_gen_tokens": sum(r.get("gen_tokens", 0) for r in reqs),
        "max_prompt_tokens": max((r.get("prompt_tokens", 0) for r in reqs), default=0),
        "mean_decode_tps": round(sum(decode_vals) / len(decode_vals), 2) if decode_vals else None,
        "peak_decode_tps": round(max(decode_vals), 2) if decode_vals else None,
        "mean_prefill_tps": round(sum(prefill_vals) / len(prefill_vals), 1) if prefill_vals else None,
        "ttft_p50_s": _pct(ttft_vals, 0.50),
        "ttft_p95_s": _pct(ttft_vals, 0.95),
        "mean_warm_cache_pct": mean_warm_cache,
        "acp_reported_cache_pct": acp_cache_pct,
        "cache_busts": cache_busts,
        "mean_draft_accept_pct": round(sum(draft_vals) / len(draft_vals), 1) if draft_vals else None,
        "min_draft_accept_pct": round(min(draft_vals), 1) if draft_vals else None,
        "truncations": truncations,
        "empty_tool_retries": empty_tool_retries,
        "upstream_disconnects": disconnects,
        "model_loads_during_run": model_reloads,
        "gpu_wh": round(gpu_wh, 3),
        "avg_gpu_power_w": round(sum(powers) / len(powers), 1) if powers else None,
        "peak_gpu_power_w": round(max(powers), 1) if powers else None,
        "peak_vram_mib": round(max(vrams), 1) if vrams else None,
        "peak_vram_pct": round(max(vram_pcts), 1) if vram_pcts else None,
        "peak_gpu_temp_c": round(max(gpu_temps), 1) if gpu_temps else None,
        "peak_vram_temp_c": round(max(vram_temps), 1) if vram_temps else None,
        "peak_host_ram_mib": round(max(ram_used), 1) if ram_used else None,
        "swap_delta_mib": swap_delta_mib,
        "sse_activity_events": sum(1 for e in sse_live if e.get("type") == "activity"),
        "anomalies": anomalies,
        "requests": reqs,
        "proxy": px_parsed,
        "engine_errors": up_parsed.get("engine_errors", []),
        "engine_warnings": up_parsed.get("engine_warnings", []),
        "collector_errors": collector_errors[:20],
    }
