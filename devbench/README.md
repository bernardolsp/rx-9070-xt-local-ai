# DevBench — Interactive Multi-ACP Workflow Benchmark & Harness

Links: [main overview](../README.md), [agent TL;DR](../TLDR.md), [Openbot evaluation](../openbot-eval/README.md), [benchmark plan](PLAN.md), [PulseDeck CSV](runs.csv), [ChromaLab CSV](design-studio-runs.csv).

## What DevBench is

DevBench is an open, reproducible **interactive multi-ACP workflow benchmark** built to evaluate local coding models (and hosted frontier references) in realistic multi-turn developer loops — not just single-shot prompts.

Everything needed to run it yourself is included in this folder (`cli.py`, `devbench_pkg/`, `scenarios/`, `scripts/fetch_taste_skill.sh`, `tests/`):

- **Multi-ACP JSON-RPC 2.0 client (`devbench_pkg/acp_client.py` & `adapters.py`)**: Drives `oh-my-pi` (`omp --mode=acp`), `OpenCode` (`opencode acp --pure`), or any custom ACP v1 binary over stdio with isolated zero-cloud-leakage configs.
- **Adaptive Simulated Developer (`devbench_pkg/sim_user.py`)**: Supports `--user-mode dynamic` (a live LLM tech lead that answers the agent's architectural/design questions and tailors Turn 2 pivots to its v1 build), `kb` (offline deterministic), or `human` (you chat live with the model while DevBench records ACP traces and engine telemetry).
- **Live `llama-swap` Engine & GPU Forensics (`devbench_pkg/telemetry.py`)**: Streams `/logs/stream/upstream`, `/logs/stream/proxy`, `/api/events`, and Prometheus `/metrics` concurrently to measure warm prefix-cache retention, cache busts, decode t/s, speculative draft acceptance, truncations, proxy disconnects, VRAM, host swap growth, and integrated RX 9070 XT energy (Wh).
- **Real Headless Chrome Audits (`devbench_pkg/cdp_audit.ts`)**: Renders every build at Desktop (`1440×900`) and Mobile (`390×844`) over CDP, checking JS errors, failed HTTP requests, horizontal overflow, CSS tokens, semantic landmarks, ARIA, and saving PNG screenshots.
- **Isolated Taste Skill v2.6 (`scripts/fetch_taste_skill.sh`)**: Attaches `Leonxlnx/taste-skill` (`v2.6.0`, `design-taste-frontend`) cleanly into each isolated run workspace (`.agents/skills/design-taste-frontend` + `AGENTS.md`) without touching user `~/.omp` or `~/.agents` configs.
- **Vision-Assisted Blind LLM-as-Judge Panel (`devbench_pkg/grader.py`)**: Copies anonymized `desktop.png`, `mobile.png`, DOM audits, and diffs into `Candidate_A`, `Candidate_B`, ... folders (zero model/ACP identifiers) and grades Visual Taste, Creativity, and Architecture side-by-side.

## Benchmark 1: `incident-warroom` (PulseDeck — Full-Stack + Ops UI, `medium` effort)

Bun + `bun:sqlite` + SSE incident console with 3 seeded starter bugs and a dynamic Turn 2 `409 Conflict` optimistic concurrency + keyboard ops pivot. Blind panel judged by `stencil/google/gemini-4-neon`.

| Blind Rank | Model & Engine | ACP | Blended Overall | Workflow | Blind Panel (Taste / Creat / Arch) | Inputs | Warm Cache | Decode t/s | Draft % | Peak Ctx | GPU Wh | Swap Δ | Wall |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | NemoChonk-95B EXL3 `SC2.60bpw` (256K, post-fix) | `omp` | **98.95** | **98.76** | **89** (93 / 86 / 89) | 2 (0 fix) | 98.6% | 78.5\* | 64.8% | 109,511 | 47.60 | 0 MiB | 15m 47s |
| **#2** | Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `omp` | **98.35** | **98.06** | **81** (73 / 78 / 92) | 2 (0 fix) | 98.3% | 150.7 | 42.2% | 71,075 | 25.96 | 0 MiB | 6m 16s |
| **#3** | Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `opencode` | **92.80** | **91.53** | **80** (73 / 84 / 84) | 3 (1 fix) | 98.7% | 159.4 | 46.7% | 90,740 | 32.66 | 0 MiB | 8m 18s |
| **#4** | DeepSeek V4.1 Flash (hosted ref) | `omp` | **97.25** | **96.76** | **79** (89 / 90 / 58) | 3 (1 fix) | — | — | — | — | — | — | 17m 39s |
| **#5** | Qwen4-35B-A3B IQ4R-V4 (Radiance 2.11.0) | `omp` | **94.60** | **95.41** | **72** (74 / 68 / 75) | 2 (0 fix) | 93.3% | 191.2 | — | 117,470 | 38.60 | 0 MiB | 10m 57s |
| *#6* | *NemoChonk-95B EXL3 (pre-fix timeout baseline)* | `omp` | *64.55* | *67.14* | *27 (12 / 28 / 42)* | *1 (timeout)* | *89.7%* | *65.3* | *57.8%* | *21,082* | *26.81* | *+5,210 MiB* | *10m 04s* |

*\*Predated the `expert_stats` cache-mount fix; in Benchmark 2 below, the same 256K container averaged `106.6 tok/s` (`+35.8%`).*

## Benchmark 2: `design-studio` (ChromaLab + Taste Skill v2.6, `medium` effort)

Design-heavy WCAG 2.1 contrast & token studio with isolated Taste Skill `v2.6.0` attached to every workspace, plus a dynamic Turn 2 color-vision deficiency (CVD) simulator + preset diff + undo/redo pivot.

| Blind Rank | Model & Engine | ACP | Blended Overall | Workflow | Blind Panel (Taste / Creat / Arch) | Inputs | Warm Cache | Decode t/s | Draft % | Peak Ctx | GPU Wh | Swap Δ | Wall |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | DeepSeek V4.1 Flash (hosted ref) | `omp` | **97.80** | **97.41** | **88** (93 / 92 / 78) | 2 (0 fix) | — | — | — | — | — | — | 23m 57s |
| **#2** | NemoChonk-95B EXL3 `SC2.60bpw` (256K, balanced `expert_stats`) | `omp` | **95.10** | **96.00** | **87** (83 / 84 / 93) | 2 (0 fix) | 98.1% | 106.6 | 61.0% | 131,022 | 57.19 | 0 MiB | 17m 14s |
| **#3** | Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `omp` | **96.65** | **96.06** | **69** (61 / 82 / 64) | 3 (1 fix) | 98.7% | 146.2 | 41.2% | 80,435 | 32.94 | 0 MiB | 8m 31s |
| **#4** | Qwen4-35B-A3B IQ4R-V4 (Radiance 2.11.0, `24K` cap) | `omp` | **82.75** | **86.41** | **66** (70 / 52 / 76) | 1 (timeout) | 92.6% | 174.2 | — | 173,958 | 60.84 | 0 MiB | 15m 04s |

## Multi-Agent Continuous Batching (`N = 1, 2, 3` + Live Parallel ACP)

Unlocking continuous batching on a single 16 GB RX 9070 XT (`Qwen4` Radiance: `max-num-seqs: 3`, `long-prefill-token-threshold: 512`, `mixed-step-target-ms: 80`; `Glimmer` EXL3: `max_batch_size: 2`, `192K` ctx, `shared_chunk_size: 512`, `prefill_cooldown: 4`, `output_chunking: true`; `NemoChonk-Fast` EXL3: `BATCH=2`, `128K`, `SPLIT=360`) scales cleanly across 2–3 concurrent coding agents with **`0 MiB` host swap** ([`concurrency-runs.csv`](concurrency-runs.csv)):

| Model & Engine | Slots | N=1 Solo | N=2 Per-Agent | N=2 Agg (Gain) | N=3 Agg (Gain) | 20K Grep Stutter (Agent A / max ITL) | Peak VRAM | Swap Δ |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Qwen4-35B-A3B** (Radiance 2.11) | `3` | 175.7 t/s | **136.7–183.5 t/s** | **231.1 t/s (`+54.5%`)** | **178.8 t/s (`+19.5%`)** | **149.9 t/s / `144 ms`** | 15,965 MiB | 0 MiB |
| **NemoChonk-95B-Fast** (EXL3 128K) | `2` | 94.9 t/s | **61.8–62.8 t/s** | **110.6 t/s (`+39.1%`)** | 107.2 t/s (`+34.9%`, 2+1q) | 36.7 t/s / `1,621 ms` | 15,504 MiB | 0 MiB |
| **Glimmer 1.5 30B** (EXL3 192K, 1800t) | `2` | 94.7 t/s | **63.8–77.1 t/s** | **118.9 t/s (`+27.7%`)** | 106.1 t/s (`+13.9%`, 2+1q) | **70.0 t/s / `437 ms`** | 15,628 MiB | 0 MiB |

**Real 2-agent parallel ACP proof (`glimmer-1.5-30b`, `max_batch_size: 2`)**: Running two independent `omp --mode=acp` agents simultaneously on the same RX 9070 XT — Agent A building **PulseDeck** (`incident-warroom`) and Agent B building **ChromaLab** (`design-studio` + Taste Skill v2.6) — finished **both** at **`100.0` Functional & `100.0` Autonomy (`2` inputs, `0` recovery nudges each)** in **`8m 52s` (`532 s`) vs `14m 47s` (`886.7 s`) sequential (`1.67×` real end-to-end speedup)**, using **`-30.8%` less total GPU energy** (`40.76 Wh` vs `58.90 Wh`), **`98.0–98.3%` shared prefix cache**, **`15,672 MiB` peak VRAM**, and **`0 MiB` swap**.

## Key takeaways across both benchmarks

1. **Daily speed & engineering economy winner — `Glimmer 1.5 30B` (`omp`)**: Fastest on both benchmarks (`6m 16s` / `25.96 Wh` on PulseDeck; `8m 31s` / `32.94 Wh` on ChromaLab), `98.3–98.7%` warm prefix cache, `146–151 t/s`, `0` engine anomalies, and #1 architecture restraint on PulseDeck (`708` LOC).
2. **Local visual taste & architecture winner — `NemoChonk-95B` (`omp`, post-fix)**: Ranked **#1 Blind Panel (`89`) on PulseDeck** (beating DeepSeek REF `79`) and **#2 Blind Panel (`87`) on ChromaLab** (1 point behind DeepSeek REF `88`, with `3.7×` leaner code: `1,898` vs `7,074` LOC and `6m 43s` faster wall time).
3. **Fastest long-context engine — `Qwen4-35B-A3B` on Radiance**: Averaged `191.2 t/s` (`117K` ctx) and `174.2 t/s` (`174K` ctx) with `0 MiB` swap; on ChromaLab it got caught looping Taste Skill's `look.mjs` script until the 900s Turn 1 cap.
4. **Multi-ACP parity (`omp` vs `opencode`)**: Both harnesses kept ExLlamaV3 prefix caching rock-solid (`98.3%` vs `98.7%`, `0` cache busts). `omp` finished 24% faster with 0 recovery nudges because its built-in browser tool let Glimmer visually catch a first-render DOM bug during Turn 2.
5. **Production engine wins uncovered by DevBench forensics**:
   - **Fixed `expert_stats` container cache mount (`+35.8%` to `+41.1%` free decode speedup)**: Mounting the directory holding `exllamav3/expert_stats/6cd1c94766a48822.json` enabled heterogeneous per-layer placement (`EXL3_MOE_SPLIT_BALANCE=1`), lifting `nemochonk-95b-fast` (`128K`) from **`75.5 → 106.5 tok/s`** and full 17-minute `256K` DevBench decode from **`78.5 → 106.6 tok/s`**.
   - **Zero-swap hotswitching on 32 GB RAM (`+5.1 GiB → 0 MiB`)**: Setting `vm.swappiness = 1` + `vm.vfs_cache_pressure = 150` and calling `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on outgoing model files before container launch kept swap growth at **`+0 MiB`** across back-to-back `NemoChonk-95B ↔ Glimmer 1.5 ↔ Qwen4` hotswaps (`5.9–6.8 GiB` RAM free with NemoChonk loaded).
   - **NemoChonk proxy & `batch=1` guardrails**: Applying `reasoning_budget_tokens=6144` wrap-up across all efforts + catching `BrokenPipeError` + avoiding concurrent `task` subagents on `batch=1` lifted NemoChonk from `64.55` (timeout) to **`98.95`** (#1 Blind Panel).

## Running DevBench yourself

Requirements: Python 3.10+, Bun, Google Chrome/Chromium, `omp` and/or `opencode`, and an OpenAI-compatible `llama-swap` endpoint (default `http://127.0.0.1:18081/v1`, override with `--base-url`).

```bash
# 1. Check dependencies & live llama-swap models
./devbench/cli.py --base-url http://127.0.0.1:18081/v1 doctor
./devbench/cli.py --base-url http://127.0.0.1:18081/v1 list

# 2. (Optional) Fetch isolated Taste Skill v2.6.0 for design-studio runs
./devbench/scripts/fetch_taste_skill.sh

# 3. Run PulseDeck (full-stack + ops UI) or ChromaLab (design-studio + Taste Skill v2.6)
./devbench/cli.py --base-url http://127.0.0.1:18081/v1 run \
  --models glimmer-1.5-30b,nemochonk-95b,qwen4-35b-a3b \
  --acps omp \
  --scenario incident-warroom \
  --thinking medium

./devbench/cli.py --base-url http://127.0.0.1:18081/v1 run \
  --models glimmer-1.5-30b,nemochonk-95b,qwen4-35b-a3b \
  --acps omp \
  --scenario design-studio \
  --taste-skill \
  --thinking medium

# 4. Run anonymized vision-assisted blind judge panel across a scenario
./devbench/cli.py judge --panel-scenario design-studio --apply

# 5. Run the harness self-test suite (offline mock ACP + telemetry + starter probes)
python3 -m unittest discover -s devbench/tests -v
```
