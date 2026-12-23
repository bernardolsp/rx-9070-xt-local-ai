# Muse Glimmer 1.5 30B: Radiance IQ4R (Turbo) and Packed Vulkan Q4

> **Update (23 Dec 2026 — `458K` `i8` → `655K` `i6r` → `976K / ~1M` `i4r` full-VRAM on 16 GB!):** Using `dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance` (`16.61 GiB`, `12.07 GiB` static VRAM) on unified **Radiance `v2.13.0` + [`radiance-2.13.0-glimmer-turbo.patch` & `radiance-2.13.0-glimmer-rotkv.patch`](../../patches/README.md)** breaks the old 65K ceiling completely (`3.51 s` boot, `0` swap): **`i8` (`458K`)** scored **`100/100` `infra-code-v1` (`216.2 t/s`)**; **`i6r` (`655,408` ctx, default)** matches `i8` needle-for-needle through `350K` (`100%` `3/3` exact) and runs `82–94 t/s` @ `600K`; **`i4r` (`976,240` ctx / `~1M`)** hits `247–266 t/s` short, `100%` `3/3` exact @ `350K`, and **`81.2–93.9 t/s` @ `750,845` live tokens** (`0.39 s` warm TTFT). Below is the original `65K` BF16-head `IQ4R` study for reference.

For focused coding within **65,536 tokens** on a single 16 GB Radeon RX 9070 XT (`gfx1201`), **Muse Glimmer 1.5 30B IQ4R on Radiance** is our strongest interactive coding setup. With our December 21 Turbo patch stack, it finished all eight multi-turn interactive coding requests in **85.17 seconds** at **210.65 decode tokens/s** — matching Qwen4-35B-A3B's wall time (85.6 s) while passing **8/8 requests (168/168 checks)** against Qwen4's **5/8 (159/168)**.

## Fitting IQ4R + DFlash2 + 65K KV on 16 GB VRAM

The community Radiance release (`Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance`) needs **16,739 MiB** for target + 8-bit DFlash2 weights alone even with vision disabled and the input embedding in host RAM, exceeding the 16,304 MiB card budget. Two changes make a full 65,536-token INT8 KV slot fit with headroom:

1. **Smaller DFlash2 assistant**: keep the IQ4R target untouched and convert the BF16 assistant (`meta-models/Muse-Glimmer-1.5-30B-assistant`) to 3-bit feed-forward / 4-bit attention while preserving the 2-bit draft head (`3,367 → 1,869 MB`, 1,185 copied target tensors verified byte-exact).
2. **Host-mapped BF16 selector tables**: move `dflash.sel_pred` and `dflash.sel_succ` (`206.9 MB`, `197.3 MiB`) into pinned host memory (`HostPinned` / `DeviceZeroCopy`) alongside the RAM-resident token embedding. That leaves **484.8 MiB** for a full 65,536-token INT8 KV pool with **41.1 MiB** unusable slack and **96 MiB** GPU headroom at `max-num-batched-tokens: 64`.

## Turbo patch stack on Radiance 2.11.0 (21 December 2026)

Baseline Radiance 2.11.0 ran Muse Glimmer 1.5 with chained launches disabled, 1,220 dispatches per 16-token verify step, unsplit 1-WGP full-attention verification above 8 rows, and `batch=48`. Combining seven validated improvements on top of v2.11.0 + host selector tables cut long-context decode latency by more than half and raised real coding throughput by 56%:

- **15-node masked DFlash2 tree decode** (`attn_tree_decode_h128_gqa16_i8`, chained via `r4dchain_attn_decode`; GPU parity verified: 72 cases, 4,808,704 values, max relative L2 `0.002063`).
- **32-WGP parallel split prefill** (adapted from Radiance PR #1433 / commit `31926ae8`, enabled orthogonally alongside masked-tree decode; GPU parity verified: 14 cases, 2,666,496 values, max relative L2 `0.001692`).
- **Radiance PR #1517**: fused weightless `qkv_norm_rope_kv_store` (YaRN + NoPE) and `sigmoid act_mul`, cutting pass-0 dispatches from **1,220 → 999** (`libgeneric` op bands `646 → 412`; GPU selftest byte-identical).
- **Chained launches without occupancy caps**: PR #1565 `kChained[]` entries for `h128/gqa16` attention + `RADIANCE_AQL_CHAIN_ROOM=0` + `RADIANCE_I8_CHAIN_ALL=1`. Removing the chain-room caps is required: with default caps enabled, chaining slowed `batch=64` to `36.25 ms/step` (reproducing published single-card chaining regressions), whereas uncapped chaining with PR #1517 cut step time to **32.39 ms/step**.
- **Correctness and stability PRs**: PR #1503 (unified `g_spare` pool fixing the `gfx1201` HQD 2× decode latch), PR #1533 (cap full-group block-table pitch at `max_ctx`), PR #1532 (honor Muse thinking budgets and `reasoning_tokens`), PR #1562 (drop Muse tool-channel headers in Think/Text), and PR #1497 (O_DIRECT partial-block EOF fix).
- **Batch size `48 → 64`**: maximum batch before Radiance's >64-row workspace jump (`31.9 → 284.0 MiB`), retaining a full 65,536-token slot.

| Benchmark (65K slot, INT8 KV, RX 9070 XT) | Baseline IQ4R (`batch=48`) | Turbo IQ4R (`tree + split + #1517 + chain0, batch=64`) | Change | Token hash |
|---|---:|---:|---:|---|
| Short Python code (512 tok, greedy) | 197.1 t/s (`34.57 ms`) | **242.8 t/s (`32.39 ms`)** | **+23.2%** | — |
| 4,096 cold prefill / decode (greedy) | 976.3 / 386.6 t/s (`41.22 ms`) | **1,204.6 / 471.7 t/s (`33.79 ms`)** | **+23.4% / +22.0%** | Identical |
| 32,768 cold prefill / decode (greedy) | 743.4 / 252.4 t/s (`63.13 ms`) | **1,099.8 / 450.1 t/s (`35.40 ms`)** | **+47.9% / +78.3%** | Identical |
| 60,000 cold prefill / decode (greedy) | 639.3 / 199.2 t/s (`80.01 ms`) | **1,044.6 / 435.5 t/s (`36.60 ms`)** | **+63.4% / +118.6% (2.19×)** | Identical |
| Sampled code (`T=1, p=0.95, k=64`, 3 seeds) | 104.4 t/s (linear `verify16`) | **129.7 t/s** (masked tree) | **+24.2%** | — |

## Multi-turn interactive coding comparison (8 requests across 4 Python projects)

Four purpose-built Python repositories each required an initial bug fix (with product decision via `ask_user`, offline doc reading, edits, and tests) followed by a requirement-change follow-up in the same checkout and conversation (168 total public + hidden checks per profile, low effort, greedy `seed=42`).

| Profile | Requests passed | Workflow | Checks | Wall time | Decode t/s | Draft accept |
|---|---:|---:|---:|---:|---:|---:|
| **Glimmer Uncensored IQ4R Turbo (Radiance HIP)** | **8/8** | **8/8** | **168/168** | **83.8 s** | **215.8** | **41.2%** |
| **Glimmer IQ4R Turbo (Radiance HIP)** | **8/8** | **8/8** | **168/168** | **85.2 s** | **210.7** | **40.3%** |
| Glimmer IQ4R baseline (Radiance HIP) | 8/8 | 8/8 | 168/168 | 126.2 s | 134.8 | 30.9% |
| [NemoChonk 95B EXL3 (`256k`, `low`)](../nemochonk-nano-95b/exllamav3-rdna4.md) | 6/8 | 6/8 | 156/168 | 311.7 s | 75.3 (wall) | MTP dyn3 |
| Qwen4-35B-A3B IQ4R-V4 (Radiance HIP) | 5/8 | 5/8 | 159/168 | 85.6 s | 217.7 | 63.5% |
| Glimmer CHiPS Q3 (Vulkan, Q8 KV) | 8/8 | 8/8 | 168/168 | 161.6 s | 92.2 | 56.4% |
| Glimmer Stock Q3 (Vulkan, Q8 KV) | 8/8 | 7/8 | 168/168 | 189.5 s | 91.4 | 55.4% |
| Glimmer Stock Q4 packed (Vulkan, F16 KV) | 8/8 | 5/8 | 168/168 | 127.6 s | 136.1 | 58.0% |
| Glimmer CHiPS Q4 packed (Vulkan, F16 KV) | 6/8 | 5/8 | 164/168 | 124.1 s | 129.3 | 56.5% |

Both Glimmer IQ4R and Qwen4 passed all 35 visible checks. Qwen4 missed nine hidden checks across three phases (pagination header whitespace and book catalog matching/editions).

## Standalone reasoning, HumanEval+, and knowledge benchmarks

| Benchmark (one pass per prompt) | Glimmer IQ4R (Radiance, pre-Turbo) | Packed Q4 (Vulkan, Q8/F16 KV) | Qwen4-35B-A3B (Radiance) |
|---|---:|---:|---:|
| 20 reasoning + 6 held-out tasks (low effort) | **25/26 in 94.4 s** (`170.9 t/s`) | 22/26 in 125.8 s (`132.7 t/s`) | 17/26 in 93.3 s (`286.6 t/s`) |
| 20 reasoning + 6 held-out tasks (high effort) | **26/26 in 367.8 s** (`157.0 t/s`) | **26/26 in 459.1 s** (`128.9 t/s`) | 19/26 in 170.0 s |
| HumanEval+ (164 tasks, low effort) | 142/164 in 208.4 s | **143/164 in 321.1 s** | 139/164 in 181.2 s |
| HumanEval+ (with import reminder) | 153/164 in 208.7 s | **156/164 in 317.8 s** | 148/164 in 191.2 s |
| MMLU-Pro 100-question sample (low effort) | **90/100 in 135.4 s** | 86/100 in 167.0 s | 88/100 in 54.0 s |

On the low-effort reasoning/coding set, Glimmer IQ4R generated **43% fewer tokens** than Qwen4 (14,825 vs 26,084), finishing in nearly identical wall time even before the Turbo build while solving eight more tasks.

## Packed Vulkan Q4, vision, variants, and long-context limits

- **Packed Vulkan Q4 + F16 KV**: on the two short repository repairs (`credit` and `shuttle`, 40 checks), packed Q4 cut repair time from `37.06 s` (Q3, `82.8 t/s`, `2.56 Wh`) to **`24.83 s` (`123.8 t/s`, `1.70 Wh`)**, and experimental 32-row Vulkan tree verification cut it further to **`20.43–20.93 s` (`1.46–1.49 Wh`)**. Radiance IQ4R pre-Turbo completed the same repair pair in **`23.05 s`** (40/40).
- **Vision with host-mapped (GTT) projector**: keeping the Q8 image encoder (`1,960 MiB`) in host-visible RAM while running compute on the RX 9070 XT cut two image questions from `21.4–21.8 s` (CPU) to **`3.86–3.93 s`** (~5.4× faster) with byte-identical embeddings and <0.2% effect on text generation (`167.3 vs 166.5 t/s`).
- **Abliterated IQ4R parity (`Danielkgr/Muse-Glimmer-1.5-30B-Uncensored-IQ4R-Radiance`)**: applying our compact DFlash2 conversion (`22,598,598,656` bytes, same layout) and running on the Turbo build matched stock accuracy (**8/8 Workday, 168/168 checks**) while running slightly faster (**83.77 s vs 85.17 s**, **215.80 vs 210.65 decode t/s**, **41.22% vs 40.26% accept**, 15 vs 16 parser recoveries). On the [100-check Coding + Infra benchmark](../infra-code-bench.md), Uncensored IQ4R Turbo scored **99/100 in 43.6 s (`229.7 decode t/s`)** vs stock **99/100 in 49.0 s (`215.8 decode t/s`)**, and answered all 6 benign mechanical/security prompts cleanly (stock stalled with `0` content chars on a pin-tumbler lock explanation).
- **CHiPS and Bolt R5 audits**: weight audits confirmed Bolt R5 edits 128/731 tensors and CHiPS edits 13/731 tensors; neither showed a consistent DFlash2 acceptance advantage over its unedited starting quantization.
- **KV paging and QSA audits**: local Vulkan and Radiance buffers match expected tensor bytes without vLLM's 85.9% paging loss (Radiance 65K i8 pool = `484.97 MiB`). Experimental Vulkan QSA exceeded its 0.05 log-probability tolerance (`0.053`–`0.073`) and stays disabled.
- **300K context limit and mitigation matrix**: even with bounded scratch and updated Vulkan kernels (-27.4% elapsed time at 307K), baseline `low`-effort Glimmer retrieved 12/12 through 120K but only **2/6** at 250K–300K combined. Follow-up controlled tests on 307,200 context combining `llama.cpp` PR #35234 (Cody-Waite 2π range reduction in `rope_yarn.glsl`), asymmetric **`Q5_0` keys + `IQ4_NL` values** with `F16` SWA (fits all 307K in `16,262 MiB` VRAM), and raising reasoning effort doubled combined score from **2/6 → 4/6**:

| 307,200-token Vulkan Arm | Global KV / SWA | Effort | 250K `call` | 250K `crosscheck` | 300K `call` | 300K `crosscheck` | Combined / 6 | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline (`shared`) | `q4_0` / `f16` | `low` | Fail | Fail | Fail | Fail | 2/6 | 16,118 MiB |
| PR #35234 (`stripe-rope`) | `q5_0` K / `iq4_nl` V / `f16` | `low` | Fail | Fail | Fail | Fail | 2/6 | 16,257 MiB |
| Unpatched (`shared`) | `q4_0` / `f16` | `medium` | Fail | Fail | **Pass** | Fail | 3/6 | 16,142 MiB |
| **PR #35234 (`stripe-rope`)** | **`q5_0` K / `iq4_nl` V / `f16`** | **`medium`** | Fail | **Pass** | **Pass** | Fail | **4/6** | **16,262 MiB** |
| PR #35234 (`stripe-rope`) | `q5_0` K / `iq4_nl` V / `f16` | `high` | Fail | Fail | **Pass** | Fail | 3/6 | 16,262 MiB |

The remaining 2/4 label misses confirm an intrinsic dense-attention precision limit among ~20,000 repetitive 5-digit rows. Use [Qwen4 on Radiance](../qwen4-35b-a3b/radiance-iq4r-v4.md) or [NemoChonk EXL3](../nemochonk-nano-95b/exllamav3-rdna4.md) for long sessions, and always back exact ID lookups with a search tool.

## Radiance `v2.13.0` Unified 644-Line Turbo Port (23 December 2026)

Radiance `v2.12.0–v2.13.0` upstreamed ~70% of the `v2.11.0` Turbo stack (`#1517`, `#1565`, `#1490` split-KV prefill, `#1485` fused sandwich norms, `#1481`/`#1486` uncapped AQL chaining, `#1588` `tool_choice`/`parallel_tool_calls`, `#1597` tool headers). Porting only the two remaining local features (`RADIANCE_GLIMMER_SELECTOR_GTT=1` + `GLIMMER_RAD_TREE=1` 15-node masked tree) onto `v2.13.0` yields a single 644-line patch ([`patches/radiance-2.13.0-glimmer-turbo.patch`](../../patches/radiance-2.13.0-glimmer-turbo.patch), build steps in [`patches/README.md`](../../patches/README.md)) that serves both Glimmer 65K Turbo and Qwen4 307K from one binary:

| Metric (`glimmer-draft-only.rad`, RX 9070 XT) | `v2.11.0` Turbo | `v2.13.0` Stock | `v2.13.0` Turbo Port |
|---|---:|---:|---:|
| Load / Backed KV | `5.51 s` / `65,536` tok | `4.01 s` / `41,136` tok | **`5.42 s` / `65,648` tok** (`15,959 MiB`) |
| Short code (`512` tok, greedy) | `225.9 t/s` (`43.4%` acc) | `165.6 t/s` (`30.2%` acc) | **`226.5 t/s`** (`43.4%` acc, bit-identical) |
| `5.5K` prompt (greedy) | `259.5 t/s` (`51.2%` acc) | `189.7 t/s` (`41.6%` acc) | **`260.1 t/s`** (`51.2%` acc, bit-identical) |

## Breakthrough: `dannybastos` `IQ4R-S-V4` + INT8 `lm_head` (`458K–500K` Full `INT8` KV on 16 GB, 23 December 2026)

Replacing the `22.44 GiB` BF16-head `.rad` with [`dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance) (`muse15-iq4r-s-v4-i8head.rad`, `16.61 GiB`: `IQR-S-V4` `fwht128` trellis + INT8 `lm_head` + U3/U2 DFlash-2) on the exact same `Radiance v2.13.0` + 644-line Turbo binary drops static GPU weights from `14.76 → 12.07 GiB` and opens **`3.18 GiB` VRAM for `~500K` tokens of full `INT8` KV** (`458,752` in production):

| Metric (RX 9070 XT 16 GB, `i8` KV, 15-node tree) | Result |
|---|---|
| Load time / Static VRAM / Peak VRAM | **`3.52 s`** / `12.07 GiB` / `16,123 MiB` (`0` swap growth) |
| `infra-code-v1` (`medium`, 16K cap, `T=0`) | **`100/100`** (`50/50` Coding, `50/50` Infra, `10/10` perfect) in `86.0 s` — **`216.2 decode t/s`** (`341.5` peak SQL) |
| Fieldpost `120K` (cold prefill `969 t/s`, warm TTFT `0.12 s`) | **`169.5 – 228.1 tok/s`** (`call` `3/3` exact, `receipt` OK) |
| Fieldpost `245K` (warm TTFT `0.17 s`) | **`138.3 – 160.3 tok/s`** (**`2.3×–2.6×` faster than EXL3 `Q4`**, `call` `3/3` exact) |
| Fieldpost `350K` (warm TTFT `0.15 s`) | **`130.9 – 142.1 tok/s`** (**`3/3` exact on BOTH `call` and `crosscheck`!**) |
