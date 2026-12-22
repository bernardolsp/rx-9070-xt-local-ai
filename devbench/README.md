# DevBench — Interactive Multi-ACP Full-Stack Workflow Benchmark

Links: [main overview](../README.md), [agent TL;DR](../TLDR.md), [Openbot evaluation](../openbot-eval/README.md), [raw CSV](runs.csv).

## What this benchmark measures

Single-shot coding tasks and long single-brief autonomous runs do not fully capture how a local model behaves during **interactive daily full-stack development**. DevBench drives coding agents over the standard **Agent Client Protocol (ACP v1)** — tested with both `oh-my-pi` (`omp --mode=acp`) and `OpenCode` (`opencode acp --pure`) — against a local `llama-swap` hotswitch proxy serving one model at a time on a single 16 GB Radeon RX 9070 XT (32 GB system RAM).

Each run executes a realistic, multi-turn full-stack + UI workflow (`incident-warroom`, **PulseDeck** — Bun + `bun:sqlite` + SSE + vanilla HTML/CSS/ESM):

1. **Turn 1 (Open Product Brief)**: Fix 3 seeded backend bugs (missing `?severity`/`?status`/`?q` filtering, loose status transitions, missing timeline/notes persistence and live SSE), and redesign a barebones HTML skeleton into a usable on-call war-room UI. All models are explicitly invited to ask design, UX, or architecture questions if needed.
2. **Dynamic Mid-Flight Pivot (Turn 2)**: After a silent live probe of v1, a dynamic LLM tech lead reviews the agent's v1 build and introduces real v2 requirements: optimistic concurrency (`version` / `If-Match` returning HTTP `409 Conflict` with non-blocking UI reconciliation) and keyboard-first ops ergonomics (`/` search, `n` new, `⌘K` command palette, live SSE status, SLA indicators, postmortem export).
3. **Conditional Recovery (Turn 3+)**: The harness boots the candidate's server on an isolated port, runs live API + SQLite restart persistence + SSE + Headless Chrome audits at Desktop (`1440×900`) and Mobile (`390×844`). If all critical checks pass, the run stops after **2 user inputs (0 recovery nudges)**. Only failing runs receive concise bug-report nudges, measuring both **Input Economy** and **Recovery Elasticity**.
4. **Live Engine Forensics**: Throughout each local run, telemetry streams from `llama-swap` (`/logs/stream/upstream`, `/logs/stream/proxy`, `/api/events`, and Prometheus `/metrics`) measure warm prefix-cache retention, cache busts, decode t/s, speculative draft acceptance, truncations, proxy disconnects, VRAM, host swap growth, and integrated RX 9070 XT energy (Wh).

## Grading rubric

| Dimension | Weight | What is verified |
|---|---:|---|
| Functional Correctness | 30% | `bun test`, filtering, validation, transitions, `409 Conflict`, SQLite restart persistence, live SSE, zero JS errors in Headless Chrome |
| Autonomy & Input Economy | 20% | Total user inputs, recovery nudges, clarification stalls, tool-call loops/errors, proactive self-verification |
| Design Craft & UX Polish | 20% | Desktop (`1440×900`) & Mobile (`390×844`) zero overflow, CSS custom property tokens, typography, palette, responsive queries, semantic landmarks & ARIA |
| Thinking Outside the Box | 15% | Command palette/shortcuts, visual ops telemetry/SLA bars, non-blocking 409 conflict UI, postmortem export, SQLite hygiene & expanded tests |
| Engine & Harness Health | 15% | Warm prefix-cache retention, zero cache busts, zero truncations/disconnects/swap spikes, speculative draft acceptance |

`Workflow` normalizes the 4 model-quality dimensions (excluding local GPU `Engine`) so local RX 9070 XT models and the hosted close-to-frontier reference (`DeepSeek V4.1 Flash`) compare directly.

## Head-to-head results (`incident-warroom`, `medium` effort)

| Rank | Model & Engine | ACP | Overall | Workflow | Func | Auto | Design | Creative | Engine | Inputs | Warm Cache | Decode t/s | Draft % | Peak Ctx | GPU Wh | Swap Δ | Wall |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `omp` | **100.0** | **100.0** | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2 (0 fix) | 98.3% | 150.7 | 42.2% | 71,075 | 25.96 | 0 MiB | 6m 16s |
| 1= | NemoChonk-Nano-95B EXL3 `SC2.60bpw` (256K, fixed proxy + single-stream) | `omp` | **100.0** | **100.0** | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 2 (0 fix) | 98.6% | 78.5 | 64.8% | 109,511 | 47.60 | 0 MiB | 15m 47s |
| 3 | DeepSeek V4.1 Flash (hosted ref) | `omp` | **98.0** | **97.7** | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 3 (1 fix) | — | — | — | — | — | — | 17m 39s |
| 4 | Qwen4-35B-A3B IQ4R-V4 (Radiance 2.11.0) | `omp` | **95.5** | **96.5** | 100.0 | 100.0 | 100.0 | 80.0 | 90.0 | 2 (0 fix) | 93.3% | 191.2 | — | 117,470 | 38.60 | 0 MiB | 10m 57s |
| 5 | Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `opencode` | **94.0** | **92.9** | 100.0 | 70.0 | 100.0 | 100.0 | 100.0 | 3 (1 fix) | 98.7% | 159.4 | 46.7% | 90,740 | 32.66 | 0 MiB | 8m 18s |
| *ref* | *NemoChonk-Nano-95B EXL3 `SC2.60bpw` (pre-fix baseline)* | `omp` | *67.3* | *70.4* | *67.6* | *83.0* | *66.0* | *65.0* | *49.9* | *1 (timeout)* | *89.7%* | *65.3* | *57.8%* | *21,082* | *26.81* | *+5,210 MiB* | *10m 04s* |

## Key takeaways

1. **Both local `Glimmer 1.5 30B` and fixed `NemoChonk-95B` hit `100.0/100`, beating the hosted DeepSeek V4.1 Flash reference (`98.0/100`)**:
   - **Glimmer 1.5 EXL3 (`omp`)** is the clear daily speed/efficiency winner: **6m 16s** (`2.8×` faster than DeepSeek REF), **`25.96 Wh`**, `0` recovery nudges, `98.3%` warm prefix cache, `0` swap.
   - **NemoChonk-Nano-95B EXL3 (`omp`, post-fix)** delivered the richest visual polish of the cohort and still beat DeepSeek REF on both score (`100.0` vs `98.0`), inputs (`2` vs `3`), and wall time (`15m 47s` vs `17m 39s`), scaling cleanly to **`109,511` prompt tokens** at **`98.6%` warm cache**, **`64.8%` MTP draft acceptance**, **`0.51 s` TTFT p50**, and **`0 MiB` swap**.
2. **Qwen4-35B-A3B on Radiance (`omp`) delivered the fastest raw decode (`191.2 tok/s`) and `95.5/100`**: Loaded in `6.2 s`, scaled cleanly to **117,470 prompt tokens** with `0 MiB` swap growth and `0.54 s` median TTFT, finishing in 2 inputs with 0 recovery nudges (only 1 `max_tokens` truncation and no dedicated postmortem export button).
3. **Both ACP harnesses (`omp` and `opencode`) preserved ExLlamaV3 prefix caching**: Running the identical `glimmer-1.5-30b` backend through `omp` vs `opencode acp --pure` achieved **98.3%** vs **98.7%** warm prefix cache with **0 cache busts** on both. `omp` finished 24% faster with 0 recovery nudges because its built-in browser verification caught a first-render DOM edge case before Turn 2 ended (`opencode --pure` fixed it cleanly on the first recovery nudge).
4. **How live `llama-swap` forensics fixed NemoChonk (`67.3 → 100.0`) and eliminated hotswap RAM paging (`+5.1 GiB → 0 MiB`)**:
   - The initial `67.3/100` run was caused by three fixable infra issues: (a) missing `reasoning_budget_tokens=6144` wrap-up on `low`/`medium` effort (two turns hit `13K–16K` tokens and truncated tool-call JSON), (b) spawning a concurrent `task` subagent against a `batch=1` single-GPU server (`159–207 s` queue stalls + KV eviction + 11 proxy disconnects), and (c) Ubuntu's default `vm.swappiness=60` swapping out active MoE expert RAM instead of dropping `21.5 GiB` of stale safetensors file page cache left by the outgoing model.
   - Setting `vm.swappiness = 1` + `vm.vfs_cache_pressure = 150` and calling `posix_fadvise(POSIX_FADV_DONTNEED)` on outgoing model files before container launch kept host swap growth at **`+0 MiB`** across three consecutive `NemoChonk-95B (256K) ↔ Glimmer 1.5 (256K)` hotswaps on 32 GB RAM (`5,913 MiB` RAM still available with NemoChonk loaded).
