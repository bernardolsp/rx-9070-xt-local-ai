#!/usr/bin/env python3
"""Benchmark 1 vs 2 vs 3 concurrent streaming coding agents (plus staggered 8K grep interference)
against llama-swap models on an RX 9070 XT.

Measures per-agent tok/s, aggregate tok/s, TTFT, p95 ITL, staggered prefill stutter,
peak VRAM, host swap delta, and error count.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

# ~3.5K token shared repo context simulating multiple coding agents working on the same codebase
SHARED_SYSTEM = (
    "You are a senior systems engineer working on a TypeScript + Bun + SQLite service.\n"
    "Follow strict type safety, zero dead code, and concise explanations.\n\n"
    "Repository excerpt:\n"
    + "\n".join(
        f"// module_{i:02d}.ts: Handles request pipeline stage {i}, retry backoff, "
        f"optimistic version check (409 Conflict), SSE fan-out, and structured telemetry.\n"
        f"export interface Stage{i}Config {{ id: string; maxRetries: number; timeoutMs: number; version: number; }}\n"
        f"export function runStage{i}(cfg: Stage{i}Config, payload: Record<string, unknown>): boolean {{\n"
        f"  if (!cfg.id || cfg.version < 1) return false;\n"
        f"  return Object.keys(payload).length >= 0 && cfg.timeoutMs > 0;\n"
        f"}}\n"
        for i in range(60)
    )
)

AGENT_PROMPTS = [
    "Implement a complete TypeScript token-bucket rate limiter with burst capacity, per-key sliding expiry, monotonic clock injection, and 5 unit test cases.",
    "Implement a complete TypeScript optimistic-concurrency SQLite repository wrapper with version checks, 409 Conflict payloads, retry helper, and 5 unit test cases.",
    "Implement a complete TypeScript SSE event broker with heartbeat pings, backpressure ring buffer, topic filtering, graceful client teardown, and 5 unit test cases.",
]

STAGGER_GREP_DUMP = (
    "Analyze this fresh 8K-token ripgrep output from a separate subsystem and identify the 3 likeliest race conditions:\n\n"
    + "\n".join(
        f"src/worker/pool_{i:03d}.ts:{10+i}:  async function dispatchBatch{i}(slot: number, items: Job[]) {{ "
        f"if (activeSlots.has(slot)) {{ queue.push(...items); }} else {{ activeSlots.add(slot); await flush(slot, items); }} }}"
        for i in range(210)
    )
)


def ssh_mem_and_vram(ssh_host: str | None) -> dict[str, float]:
    if not ssh_host:
        return {}
    cmd = (
        "free -m | awk '/Mem:/{m=$3;a=$7} /Swap:/{s=$3} END{printf \"ram=%s avail=%s swap=%s\\n\",m,a,s}'; "
        "awk 'BEGIN{m=0} {if($1>m)m=$1} END{printf \"vram_mib=%.1f\\n\", m/1048576}' /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null"
    )
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_host, cmd],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    out: dict[str, float] = {}
    for tok in res.stdout.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


async def stream_one(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    max_tokens: int,
    delay_s: float = 0.0,
) -> dict[str, Any]:
    if delay_s > 0:
        await asyncio.sleep(delay_s)

    url = f"{base_url.rstrip('/')}/chat/completions"
    body = json.dumps({
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SHARED_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunk_times: list[float] = []
    usage: dict[str, Any] = {}
    content_chunks = 0
    error: str | None = None

    def _run_sync() -> None:
        nonlocal first_tok_t, usage, content_chunks, error
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except Exception:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                            now = time.perf_counter()
                            if first_tok_t is None:
                                first_tok_t = now
                            chunk_times.append(now)
                            content_chunks += 1
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    await asyncio.to_thread(_run_sync)
    t_end = time.perf_counter()

    comp_toks = int(usage.get("completion_tokens") or content_chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    gen_dur = max(0.001, t_end - (first_tok_t or t0))
    decode_tps = comp_toks / gen_dur if not error and comp_toks > 0 else 0.0
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    itl_p95 = sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))] if itls_ms else 0.0
    itl_max = max(itls_ms) if itls_ms else 0.0

    return {
        "ok": error is None and comp_toks > 0,
        "error": error,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "wall_s": round(t_end - t0, 3),
        "ttft_s": round(ttft, 3),
        "decode_tps": round(decode_tps, 2),
        "itl_p95_ms": round(itl_p95, 2),
        "itl_max_ms": round(itl_max, 2),
    }


async def bench_model(
    base_url: str,
    api_key: str,
    model: str,
    levels: list[int],
    max_tokens: int,
    ssh_host: str | None,
) -> dict[str, Any]:
    print(f"\n=== Benchmarking {model} (levels={levels}, max_tokens={max_tokens}) ===", flush=True)
    # Warm-up (loads model + caches SHARED_SYSTEM prefix)
    t_warm0 = time.perf_counter()
    warm = await stream_one(base_url, api_key, model, "Reply with OK.", max_tokens=24)
    warm_s = round(time.perf_counter() - t_warm0, 2)
    mem_base = ssh_mem_and_vram(ssh_host)
    print(f"  Warm-up: ok={warm['ok']} ({warm_s}s) mem={mem_base}", flush=True)
    if not warm["ok"]:
        return {"model": model, "error": warm["error"], "levels": {}}

    results: dict[str, Any] = {"model": model, "warmup_s": warm_s, "mem_base": mem_base, "levels": {}}
    solo_agg: float | None = None

    for n in levels:
        t0 = time.perf_counter()
        tasks = [
            stream_one(base_url, api_key, model, AGENT_PROMPTS[i % len(AGENT_PROMPTS)], max_tokens=max_tokens)
            for i in range(n)
        ]
        # Sample VRAM mid-run alongside streaming
        async def _sample_peak() -> dict[str, float]:
            peak_vram = 0.0
            max_swap = 0.0
            await asyncio.sleep(1.5)
            for _ in range(3):
                m = await asyncio.to_thread(ssh_mem_and_vram, ssh_host)
                peak_vram = max(peak_vram, m.get("vram_mib", 0.0))
                max_swap = max(max_swap, m.get("swap", 0.0))
                await asyncio.sleep(1.5)
            return {"peak_vram_mib": peak_vram, "max_swap_mib": max_swap}

        sampler = asyncio.create_task(_sample_peak())
        agent_res = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
        sampler.cancel()
        try:
            peak_mem = await sampler
        except asyncio.CancelledError:
            peak_mem = ssh_mem_and_vram(ssh_host)
            peak_mem = {"peak_vram_mib": peak_mem.get("vram_mib", 0.0), "max_swap_mib": peak_mem.get("swap", 0.0)}

        ok_res = [r for r in agent_res if r["ok"]]
        tot_toks = sum(r["completion_tokens"] for r in ok_res)
        agg_tps = round(tot_toks / max(0.001, wall), 2) if ok_res else 0.0
        if n == 1 and agg_tps > 0:
            solo_agg = agg_tps
        gain_pct = round(((agg_tps / solo_agg) - 1.0) * 100.0, 1) if (solo_agg and agg_tps > 0) else 0.0
        per_agent = [r["decode_tps"] for r in ok_res]
        ttfts = [r["ttft_s"] for r in ok_res]
        itls = [r["itl_p95_ms"] for r in ok_res]
        swap_delta = round(max(0.0, peak_mem.get("max_swap_mib", 0.0) - mem_base.get("swap", 0.0)), 1)

        summary = {
            "n": n,
            "ok_count": len(ok_res),
            "errors": [r["error"] for r in agent_res if r["error"]],
            "wall_s": round(wall, 2),
            "total_completion_tokens": tot_toks,
            "agg_tps": agg_tps,
            "gain_vs_solo_pct": gain_pct,
            "per_agent_tps_mean": round(statistics.mean(per_agent), 2) if per_agent else 0.0,
            "per_agent_tps_min": round(min(per_agent), 2) if per_agent else 0.0,
            "per_agent_tps_max": round(max(per_agent), 2) if per_agent else 0.0,
            "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else 0.0,
            "ttft_max_s": round(max(ttfts), 3) if ttfts else 0.0,
            "itl_p95_ms": round(max(itls), 2) if itls else 0.0,
            "peak_vram_mib": round(peak_mem.get("peak_vram_mib", 0.0), 1),
            "swap_delta_mib": swap_delta,
            "agents": agent_res,
        }
        results["levels"][str(n)] = summary
        print(
            f"  N={n}: ok={len(ok_res)}/{n} | per-agent={summary['per_agent_tps_min']}-{summary['per_agent_tps_max']} t/s "
            f"(mean {summary['per_agent_tps_mean']}) | agg={agg_tps} t/s ({gain_pct:+.1f}%) | "
            f"TTFT p50={summary['ttft_p50_s']}s max={summary['ttft_max_s']}s | ITL p95={summary['itl_p95_ms']}ms | "
            f"VRAM={summary['peak_vram_mib']} MiB | swapΔ={swap_delta} MiB",
            flush=True,
        )

    # Staggered mixed prefill/decode test: Agent A decoding while Agent B drops an 8K grep dump 1.5s later
    t_stg0 = time.perf_counter()
    res_a, res_b = await asyncio.gather(
        stream_one(base_url, api_key, model, AGENT_PROMPTS[0], max_tokens=max_tokens, delay_s=0.0),
        stream_one(base_url, api_key, model, STAGGER_GREP_DUMP, max_tokens=200, delay_s=1.5),
    )
    stg_wall = round(time.perf_counter() - t_stg0, 2)
    results["staggered_8k_grep"] = {
        "wall_s": stg_wall,
        "agent_a_decode_tps": res_a["decode_tps"],
        "agent_a_itl_p95_ms": res_a["itl_p95_ms"],
        "agent_a_itl_max_ms": res_a["itl_max_ms"],
        "agent_b_ttft_s": res_b["ttft_s"],
        "agent_b_prompt_tokens": res_b["prompt_tokens"],
        "ok": res_a["ok"] and res_b["ok"],
    }
    print(
        f"  Staggered 8K grep: ok={results['staggered_8k_grep']['ok']} | "
        f"Agent A decode={res_a['decode_tps']} t/s (ITL p95={res_a['itl_p95_ms']}ms, max_stutter={res_a['itl_max_ms']}ms) | "
        f"Agent B ({res_b['prompt_tokens']} prompt tok) TTFT={res_b['ttft_s']}s",
        flush=True,
    )
    return results


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("DEVBENCH_BASE_URL", "http://127.0.0.1:18081/v1"))
    ap.add_argument("--api-key-file", default=str(Path.home() / ".omp/agent/llama-swap.key"))
    ap.add_argument("--models", default="glimmer-1.5-30b,qwen4-35b-a3b,nemochonk-95b-fast")
    ap.add_argument("--levels", default="1,2,3")
    ap.add_argument("--max-tokens", type=int, default=550)
    ap.add_argument("--ssh-host", default="")
    ap.add_argument("--out", default="devbench/results/concurrency-bench.json")
    args = ap.parse_args()

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    levels = [int(x) for x in args.levels.split(",") if x.strip()]

    all_res = []
    for m in models:
        r = await bench_model(args.base_url, api_key, m, levels, args.max_tokens, args.ssh_host or None)
        all_res.append(r)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved concurrency results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
