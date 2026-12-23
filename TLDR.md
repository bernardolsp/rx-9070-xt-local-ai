# Agent TL;DR

Hardware: Ryzen 5 7600X, 32 GB DDR5-6000 (two 16 GB sticks), Radeon RX 9070 XT 16 GB (`gfx1201`), Ubuntu 26.04.1.
Goal: fast, reliable local coding agents on a single 16 GB GPU. One model runs at a time.

## Best-Effort Runs (Headline)

| Model & Engine | Effort / Cap | Context | Decode t/s | Prefill t/s | `infra-code-v1` | Notes |
|---|---|---:|---:|---:|---|---|
| **Glimmer 1.5 `IQ4R-S-V4 i8head`** (Radiance `v2.13.0` Turbo + `i6r`/`i4r`, **3× parallel**) | **`medium`** · `low` | **624K (`i6r`) · 925K (`i4r`, ~1M)** | **216–266** (**218–286 3-seq** · **81–94 @ 600K–750K!**) | **969** (120K · `0.15–0.39s` warm) | **100/100 (`medium`, 86.0 s)** | **Default + `~1M` profile:** `3.5s` load, **3× parallel**, **350K `3/3` exact**, `0` swap |
| **NemoChonk-Nano-95B `IQ2R-XL`** (Radiance `v2.13.0` `#1561`/`#1685`) | **`low` / `6K` budget** | **384K (`393K` Full `FP8` KV)** | **127.7** (`122.7–161.9`) | **4,234–4,964** (**`28s` @ 120K**, `2.3×` EXL3) | **100/100** (`10/10` perfect) | **Primary 95B MoE:** `12s` load, **100% `120K`+`245K` exact**, `6.45 GiB` RAM free, `0` swap |
| **NemoChonk-Nano-95B EXL3 `SC2.60bpw`** (ExLlamaV3 fallback) | `low` / `16K` | 128K–256K (`Q4` KV) | **106.7–127.9** (139.6 peak) | **2,321** (39K) | **100/100 (241.7 s)** | **Openbot #1 (76.5/100, 27m 53s)**; 50/50 Infra; 144/144 coding |
| **Glimmer 1.5 EXL3-KFC `3.35bpw`** (ExLlamaV3 fallback) | **`medium`** · `low` | **256K** | **126.8–154.4** (269 peak) | **1,471** (120K) | **100/100 (`medium`, 135.2 s)** | EXL3 fallback (`batch=2`, **4/4 exact 120K & 245K**, Tree-16) |
| **Glimmer 1.5 Abliterated `3.50bpw-KV8`** (ExLlamaV3) | `low` · `medium` | **256K** | **134.5–152.8** (292 peak) | **1,467** (120K) | **99/100 (`65.5 s` @ `low`)** | Workday **8/8** (`168/168`) · `0/6` refusals |
| **Qwen4-35B-A3B IQ4R-V4** (Radiance) | `low` / `16K` | 307K–400K | **254.3** (271.5 short) | **8,435** (16K) | **99/100 (96.3 s)** | Openbot 72.5/100 (23m 42s); 400K cold 67.2 s |

## Preferred setup

Based on the [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (`DeepSWE-113` + `Terminal-Bench 2.1` @ `262K`) and our **128K–307K** agentic coding usage, we recommend hotswitching all three top fitting families behind `llama-swap v286`:

```yaml
# 1. Default daily driver (624K i6r / 925K i4r, 3x parallel, unified Radiance v2.13.0)
default_model: dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance (i8head, 12.07 GiB static VRAM)
default_engine: Radiance v2.13.0 + patches/radiance-2.13.0-glimmer-turbo.patch + patches/radiance-2.13.0-glimmer-rotkv.patch
default_results: 100/100 infra-code-v1 (86.0 s, 216.2 t/s), 218-286 t/s 3-seq parallel, 100% 350K exact, 81-94 t/s @ 600K-750K, 0 swap

# 2. Heavy reasoning, Infra/SRE & UI craft (384K full FP8 KV, unified Radiance v2.13.0)
heavy_model: danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance (nemochonk-nano-iq2r-xl-mtp.rad, mm-max-patches: 0, CPU_TAIL=0)
heavy_results: 100/100 infra-code-v1 (thinking-token-budget: 6144), 127.7 decode t/s, 100% 120K+245K Fieldpost (28-29s, 2.3x faster prefill), 0 swap (EXL3 SC2.60bpw kept as Openbot #1 76.5/100 fallback)

# 3. Ultra-long 256K-307K+ context & fastest prefill (Radiance v2.13.0)
recommended_model: Qwen4-35B-A3B
recommended_engine: Radiance v2.13.0 (Linux HIP, RDNA4 gfx1201; +33.4% prose, +39.9% 26K decode, #1573 high fixed)
switches: none needed on v2.13.0 (chain-room caps removed upstream; drop removed YAML keys long-prefill-token-threshold & mixed-step-target-ms)
weights: rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4 (qwen4-35b-a3b-iq4r-v4-df2.rad, 43.49 GB)
draft: bundled DFlash2 (depth 3, 51.03% accepted on Openbot)
memory: INT8 KV, expert_tiered, 12 GiB host pool, disk n-grams, 32 checkpoints, batch 4096, 256 MiB headroom
openbot_score: 72.5/100 (tied #1)
openbot_wall_tps: 103.0
openbot_decode_tps: 157.8
openbot_time: 23m 42s
openbot_gpu_wh: 87.55
openbot_closed_phone: 30/30
openbot_owner_desktop_roundtrip: pass
openbot_key_scenario: fail (pinned chat visible, previews leak, desktop/browser alerts leak)
cold_lookup_400k_ttft_s: 67.24 (vs Strata 140.97)
cold_lookup_labels: "250K: 2/3, 300K: 3/3, 400K: 2/3 (all wrapped JSON in Markdown fences)"

# Optional max-speed short sessions (<=65,536 ctx): shares unified Radiance v2.13.0 binary
focused_model: Muse-Glimmer-1.5-30B (IQ4R target + U3/U4 DFlash2, host-mapped BF16 selector tables)
focused_engine: Radiance v2.13.0 + patches/radiance-2.13.0-glimmer-turbo.patch (644 lines: selector-gtt + 15-node masked tree, batch=64)
focused_workday_8_requests: 8/8 (168/168 checks) in 85.17 s at 210.65 decode t/s (Uncensored IQ4R: 8/8 in 83.77 s at 215.80 t/s, 41.22% accept)
focused_infra_code_v1: 99/100 in 49.0 s stock / 43.6 s uncensored (low/4K); 100/100 in 250.6 s (high/16K)
focused_60k_cold: 435.5 decode t/s (2.19x baseline 199.2), 1,044.6 prefill t/s (+63.4% vs 639.3), bit-identical tokens

# Fast 95B MoE (128K-256K Q4 KV, ExLlamaV3 RDNA4 rootless Podman)
large_moe_model: NemoChonk-Nano-95B-A7B-EXL3-SC2.60bpw (34.1 GB, KLD 0.0376) + MTP dyn3 (EXL3_MOE_HOST_CORES=0, EXL3_MOE_SPLIT_BALANCE=1)
large_moe_fast_128k: 106.7-127.9 t/s solo (139.6 peak), 2,321 t/s 39K prefill, 15,576 MiB VRAM, 6,846 MiB RAM free, 0 swap
large_moe_quality: 144/144 Python coding (61.7 s, 98.3 wall t/s); 100/100 infra-code-v1 (low/16K, 241.7 s, 127.9 decode t/s; 50/50 Infra across all arms)
```

## Reasoning Levels & Long-Term Goals

- **Reasoning levels (verified across active models):** `Glimmer` defaults to **`medium`** (`100/100`), with `low` (`99/100`, sub-minute), `high`, and `xhigh` available; `NemoChonk` defaults to **`low`** (`100/100`, `#1` Openbot), with `high` (`100/100`) and `max` available (Mistral's template has no `medium` tier; pair all tiers with a `6K` graceful TabbyAPI wrap-up budget); `Qwen4` defaults to **`low`** (`99/100`), and **`high` is now clean on Radiance `v2.13.0`** (`#1573` fixed, `220.2 t/s`). Never pair `enable_thinking: false` with `reasoning_effort: low`, and never use DRY or presence penalties inside thinking.
- **Two long-term goals & active watchlist (16 GB VRAM / 32 GB RAM):**
  1. **Stronger long-context NemoChonk (`128K–256K+`):** waiting on Strata `GSQ-2.75` (`31.71 GiB`) + HIP port of `#11037` (`NCX_IDX_I8=1` INT8 DSA indexer), ExLlamaV3 `#837`/`#816`/`#813`/`#791` (`EXL3_MOE_BATCH_RECON=1` 4× smaller VRAM scratch) + compact lower-KLD `~2.45–2.52 bpw` quants, or a `~30–33 GB` IQR-V4 `.rad` quant for Radiance `#1685`/`#1561`/`#1552`/`#1630`.
  2. **Super-long-context Glimmer (`512K–1M`):** waiting on split SWA (`Q4`) vs. global (`Q8`) KV precision in ExLlamaV3 (like `llama.cpp` `#35154`), low-KLD `~2.7–3.0 bpw` dynamic/QAD quant + `3.0 bpw` DFlash-2 assistant holding `4/4` recall, ROCm ports of ExLlamaV3 `#821`/`#819`, or a `~11–12 GB` Radiance `.rad` quant + SculptAttention (`#1650`).

## Full Openbot benchmark (one run per setup, base `001533df`)

| Model | Quant | Engine | Score | Wall t/s | Decode t/s | Time | Output tokens | GPU Wh | Closed phone | Owner desktop | Management API |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| NemoChonk-Nano-95B | EXL3 `SC2.60bpw` + MTP | ExLlamaV3 RDNA4 (256K, `low`) | **76.5** | 64.4 | 110.9 | 27m 53s | 107,712 | 95.98 | 30/30 | pass | pass |
| Qwen4-35B-A3B | IQ4R-V4 + DFlash2 | Radiance 2.11.0 HIP | 72.5 | 103.0 | 157.8 | 23m 42s | 146,540 | 87.55 | 30/30 | pass | pass |
| Inkling 2 Mini | GSQ IQ3_S + DFlash2 | Nib HIP | 72.5 | 73.1 | 91.6 | 62m 16s | 273,009 | 296.34 | 30/30 | pass | pass |
| Qwen4-35B-A3B | GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 70.0 | 81.0 | 100.8 | 46m 10s | 224,482 | 172.00 | 24/30 | fresh read only | pass |
| Muse Glimmer 1.5 30B | UD-Q3_K_XL + adaptive DF2 | Vulkan split KV | 70.5 | 46.5 | 77.2 | 17m 47s | 49,665 | 76.21 | 30/30 | signed-in reads pass | pass |
| Muse Glimmer 1.5 30B | UD-Q3_K_XL + adaptive DF2 | llama.cpp Vulkan (local) | 64.5 | 45.9 | 76.9 | 16m 12s | 44,578 | 67.36 | 30/30 | diverged | pass |
| Muse Glimmer 1.5 30B | undisclosed (hosted) | Stencil | 61.0 | 40.8 | — | 27m 40s | 67,654 | — | 30/30 | pass | fail (404) |

All six completed submissions failed the full end-to-end personal-hiding scenario. [Split KV](models/split-kv.md) did not improve first-try recall or consistently raise throughput. The separate Inkling split run stalled without a patch.

## Short repo repairs (two isolated Python repos, 34 hidden + 6 visible tests)

| Run | Profile / Engine | Cap | Effort | Pass | Agent t/s | Decode t/s | Seconds | Output tokens | GPU Wh |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `nib-low-1` | Inkling 2 Mini (Nib HIP, DF2) | 307,200 | low | 2/2 | 114.8 | 136.5 | 30.08 | 3,453 | 2.35 |
| `code-long-r1` | Glimmer 1.5 30B (Vulkan, adaptive DF2) | 65,536 | low | 2/2 | 58.4 | 84.8 | 36.17 | 2,113 | 2.59 |
| `qwen-high-r1` | Qwen4-35B-A3B (Vulkan, MTP2) | 65,536 | high | 2/2 | 125.8 | 145.7 | 58.38 | 7,344 | 3.46 |
| `nib-high-1` | Inkling 2 Mini (Nib HIP, DF2) | 307,200 | high | 2/2 | 122.9 | 136.1 | 67.13 | 8,250 | 5.38 |
| `qwen-code-r1` | Qwen4-35B-A3B (Vulkan, MTP2) | 65,536 | low | 2/2 | 138.7 | 157.5 | 72.44 | 10,046 | 4.42 |
| `maya-stage65-r2` | NemoChonk 95B (Maya-S HIP) | 65,536 | high | 2/2 | 46.1 | 51.7 | 120.66 | 5,565 | 5.84 |
| `nemo-low-1` | NemoChonk 95B (Strata Compact) | 65,536 | low | 2/2 | 30.6 | 45.0 | 134.28 | 4,107 | 6.30 |
| `inkling-high-r1` | Inkling 2 Mini (ROCm) | 65,536 | high | 2/2 | 56.6 | 62.0 | 141.12 | 7,987 | 9.33 |
| `nemo-high-2` | NemoChonk 95B (Strata Compact) | 65,536 | high | 2/2 | 39.8 | 46.7 | 183.16 | 7,292 | 9.69 |
| `cascade-1` | Cascade 3 30B (Vulkan) | 65,536 | thinking | 1/2 (14-call cap) | 71.7 | 83.9 | 372.22 | 26,674 | 9.32 |
| `nemo-long-high-1` | NemoChonk 95B (Strata Compact) | 307,200 | high | 2/2 | 30.6 | 33.4 | 420.17 | 12,870 | 15.69 |

Earlier thinking-disabled controls (excluded from coding recommendations): `qwen-direct-r1` finished in 27.63 s (2,598 tokens, 1.02 Wh) and `nib-none-1` finished in 35.34 s (4,135 tokens, 2.75 Wh).

## Cold long-context lookup (Qwen4-35B-A3B, exact JSON labels)

| Input tokens | Cap | Radiance TTFT | Radiance prompt t/s | Radiance labels | Strata TTFT | Strata labels |
|---:|---:|---:|---:|---:|---:|---:|
| 36,864 | 65,536 | 4.16 s | 8,874 | 1/1 | 11.45 s | 1/1 |
| 250,094 | 262,144 | 34.26 s | 7,305 | 2/3 | — | — |
| 300,078 | 307,200 | 43.51 s | 6,902 | 3/3 | 105.53 s | 0/3 |
| 400,090 | 458,752 | 67.24 s | 5,952 | 2/3 | 140.97 s | 0/3 |

Keep exact ID lookups backed by a search tool. Every long Radiance reply wrapped JSON in Markdown fences.

## Interactive Multi-ACP Benchmarks + Vision Blind Judge ([DevBench](devbench/README.md), `medium` effort)

**PulseDeck (`incident-warroom`) — Full-Stack + Ops UI ([CSV](devbench/runs.csv)):**

| Model & Engine | ACP | Blended | Blind Panel | Inputs | Warm Cache | Decode t/s | GPU Wh | Wall |
|---|---|---:|---:|---|---:|---:|---:|---:|
| NemoChonk-95B EXL3 `SC2.60bpw` (256K, post-fix) | `omp` | 98.95 | #1 (89) | 2 (0 fix) | 98.6% | 78.5 | 47.60 | 15m 47s |
| Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `omp` | 98.35 | #2 (81) | 2 (0 fix) | 98.3% | 150.7 | 25.96 | 6m 16s |
| Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `opencode` | 92.80 | #3 (80) | 3 (1 fix) | 98.7% | 159.4 | 32.66 | 8m 18s |
| DeepSeek V4.1 Flash (hosted ref) | `omp` | 97.25 | #4 (79) | 3 (1 fix) | — | — | — | 17m 39s |
| Qwen4-35B-A3B IQ4R-V4 (Radiance 2.11.0) | `omp` | 94.60 | #5 (72) | 2 (0 fix) | 93.3% | 191.2 | 38.60 | 10m 57s |

**ChromaLab (`design-studio` + Taste Skill v2.6) — WCAG & Design Craft ([CSV](devbench/design-studio-runs.csv)):**

| Model & Engine | ACP | Blended | Blind Panel | Inputs | Warm Cache | Decode t/s | GPU Wh | Wall |
|---|---|---:|---:|---|---:|---:|---:|---:|
| DeepSeek V4.1 Flash (hosted ref) | `omp` | 97.80 | #1 (88) | 2 (0 fix) | — | — | — | 23m 57s |
| NemoChonk-95B EXL3 `SC2.60bpw` (256K, balanced) | `omp` | 95.10 | #2 (87) | 2 (0 fix) | 98.1% | 106.6 | 57.19 | 17m 14s |
| Glimmer 1.5 30B EXL3-KFC `3.35bpw` (ExLlamaV3) | `omp` | 96.65 | #3 (69) | 3 (1 fix) | 98.7% | 146.2 | 32.94 | 8m 31s |
| Qwen4-35B-A3B IQ4R-V4 (Radiance 2.11.0, `24K` cap) | `omp` | 82.75 | #4 (66) | 1 (timeout) | 92.6% | 174.2 | 60.84 | 15m 04s |

Both `omp` and `opencode` preserved ExLlamaV3 prefix caching (`98.3%` / `98.7%`, 0 cache busts). Fixing NemoChonk's `expert_stats` container cache mount lifted real decode from `78.5 → 106.6 tok/s` (`+35.8%`, `106.5 tok/s` on `128K` fast profile), and `vm.swappiness=1` + `posix_fadvise(POSIX_FADV_DONTNEED)` kept host swap growth at **`+0 MiB`** across live hotswaps on 32 GB RAM.

**Multi-agent continuous batching (`1.67×` real parallel ACP speedup, [CSV](devbench/concurrency-runs.csv)):** Unlocking 2–3 concurrent slots on one 16 GB RX 9070 XT lifted **Qwen4 Radiance to `231.1 t/s` agg (`+54.5%` at N=2, `144 ms` max stutter under 20K grep)**, **NemoChonk-Fast to `110.6 t/s` (`+39.1%`)**, and **Glimmer EXL3 to `118.9 t/s` (`+27.7%`)** with `0 MiB` swap. Two real `omp` ACP agents building PulseDeck + ChromaLab simultaneously on `glimmer-1.5-30b` completed both at `100/100` functional (`0` recovery nudges) in **`8m 52s` vs `14m 47s` sequential (`1.67×` faster, `-30.8%` GPU Wh)**.

## Per-model folders

- [models/README.md](models/README.md)
- [models/qwen4-35b-a3b/README.md](models/qwen4-35b-a3b/README.md)
- [models/inkling-2-mini/README.md](models/inkling-2-mini/README.md)
- [models/muse-glimmer-1.5-30b/README.md](models/muse-glimmer-1.5-30b/README.md)
- [models/nemochonk-nano-95b/README.md](models/nemochonk-nano-95b/README.md)
- [models/nemotron-cascade-3-30b/README.md](models/nemotron-cascade-3-30b/README.md)

## Known dead ends

- Strata v0.2.36 on NemoChonk 95B: default 8K prefill jumped (`513 → 1,248 t/s`), but 307K decode fell (`37.4 → 23.4 t/s`) and both default and CPU6+pageable0 (`66.9 t/s` at 307K) regressed on 65K repository repairs (no tool calls under CPU6). Keep v0.2.35 active; see [STRATA-NEMO.md](STRATA-NEMO.md).
- Glimmer Vulkan QSA: exceeded 0.05 log-probability tolerance (`0.053–0.073`); keep disabled.
- Glimmer 300K cold retrieval: passed 12/12 through 120K; PR #35234 + `Q5_0 K / IQ4_NL V` + `medium` effort improved 250K–300K combined from 2/6 to **4/6** (still below reliable exact lookup without a search tool).
- `chonk.cpp` v1.2.1 on Qwen4, `tqllm` v3.5.0 on Glimmer/Inkling IQ2_XS, `NoTensorStrata` KV streaming at 36K, and Meta `muse-inference` ROCm DFlash-2 (OOM on 16 GB).
