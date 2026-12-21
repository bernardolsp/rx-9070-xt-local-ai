# NemoChonk Nano 95B: ExLlamaV3 RDNA4 (`SC2.60bpw`, 128K–256K)

Using the RDNA4 + Zen 5/4 patch stack from [parth-thakre/exl3-rdna4-recipes](https://github.com/parth-thakre/exl3-rdna4-recipes) (`b057b79`, ExLlamaV3 v1.7.5 + 28 commits, ROCm 7.2.4 inside a rootless Podman container) with turboderp's self-calibrated **EXL3 `SC2.60bpw`** quantization (`34.1 GB` / `31.8 GiB`, KLD `0.0376`), **NemoChonk-Nano-95B-A7B** fits cleanly in **16 GB VRAM + 32 GB RAM** with **zero swap growth** and runs **2.1–2.4× faster on decode** and **4.5× faster on prefill** than our earlier Maya-S and Strata Compact setups.

## Hardware tuning on Ryzen 5 7600X (6-core Zen 4) + RX 9070 XT

1. **6-thread AVX-512 VBMI CPU MoE**: `exl3_moe_cpu_benchmark_tiers` measured our 6-core Zen 4 CPU (double-pumped 256-bit AVX-512) peaking at **6 physical threads (`29.83 GB/s` `avx512-vbmi`)** vs the default 5 threads (`27.32 GB/s` with `EXL3_MOE_HOST_CORES=1`, `+9.2%`). Setting `EXL3_MOE_HOST_CORES=0` unlocks all 6 cores.
2. **Heterogeneous per-layer GPU/CPU expert split**: running one warmup session with `EXL3_MOE_CPU_SWAP=1` saves per-layer expert frequency histograms to persistent `XDG_CACHE_HOME`. Subsequent runs with `EXL3_MOE_SPLIT_BALANCE=1` and `SPLIT=352` (at `128K`, `VISION=0`, `BATCH=1`) place the hottest 160/512 experts per layer on the 585 GB/s RX 9070 XT, jumping solo decode from `67.6–70.1` (cold uniform split) to **`93.7–139.6 tok/s`**.
3. **Container shared memory**: rootless Podman defaults `/dev/shm` to `64 MiB`, while ExLlamaV3's CPU MoE handoff segment requires `65.5 MiB`. Pass `--shm-size=1g` and mount a persistent cache directory at `/tmp/.cache` (`XDG_CACHE_HOME=/tmp/.cache`).
4. **Low reasoning effort default (`nemochonk-low-default.jinja`)**: upstream Mistral defaults to `high`, which overthinks and hits output caps. Use `effort="low"` with a generous `max_tokens` cap (`>= 16384`).

## Throughput benchmarks (RX 9070 XT 16 GB + Ryzen 5 7600X + 32 GB DDR5)

| Profile | Context | Solo decode (3×768t) | 2-slot agg | 39.4K prefill | Peak VRAM | RAM free | Swap delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fast` (`SPLIT=352`, `CHUNK=4096`, MTP dyn3, warm `expert_stats`)** | **128K** | **108.6 / 117.9 / 93.7 t/s (`106.7` mean)** | — | **2,321 t/s (`17.0 s`)** | `15,576 MiB` | `6,846 MiB` | `0 MiB` |
| **`256k` (`SPLIT=368`, `CHUNK=2048`, MTP dyn3, cold uniform)** | **256K** | `67.6 / 70.1 / 68.6 t/s` | **89.1 t/s** | **1,872 t/s (`21.1 s`)** | `15,205 MiB` | `6,257 MiB` | `0 MiB` |
| `dflash2` (`SPLIT=368`, locally quantized EXL3 `4.0 bpw` DFlash2, `634 MB`) | 128K | `66.9 / 56.8 / 86.3 t/s` | — | — | `14,532 MiB` | `6,063 MiB` | `0 MiB` |
| Prior best local: [Maya-S IQ2_M](maya-s-iq2-m.md) / [Strata Compact](strata-compact.md) | 65K | `51.7` / `45.0–46.7 t/s` | — | `513 t/s` (Strata) | ~15.8 GiB | — | — |

## Verified coding, infra, and long-context quality

- **4-function Python algorithmic suite (144 isolated test cases, `fast` profile, `low` effort)**: **144/144 cases (4/4 tasks)** in **61.72 s** (`98.3 wall t/s`):
  - `free_slots`: 36/36 (`687` tok, `12.66 s`, `54.3 t/s`)
  - `fields`: 36/36 (`462` tok, `7.75 s`, `59.6 t/s`)
  - `cache_reads` (O(n log n) TTL+LRU): 36/36 (`2,651` tok, `21.74 s`, **`121.9 t/s`**)
  - `best_jobs` (800-job DP): 36/36 (`2,265` tok, `19.57 s`, **`115.8 t/s`**)
- **[Coding + Infra/SRE benchmark (`infra-code-v1`, 10 tasks / 100 checks)](../infra-code-bench.md)**:
  - **`low` + `16K` cap**: **`100/100`** (`50/50` Coding, `50/50` Infra, `10/10` perfect) in `241.7 s` at **`127.9 decode t/s`** (peaking at `132.4 t/s`), outpacing Glimmer `high` (`250.6 s`, `100/100`).
  - **`low` + `4K` cap**: `80/100` (`50/50` Infra, `30/50` Coding — two hard coding tasks hit the `4096` output cap while thinking).
  - **`high` + `16K` cap**: `90/100` (`50/50` Infra, `40/50` Coding — `py_unified_patch` overthought past `16,384` tokens; peak decode **`139.6 t/s`**).
- **8-request multi-turn Workday suite (`256k` cold uniform, `low` effort, `4096` cap)**: **6/8 requests (`156/168` checks)** in `311.74 s` at `75.3 wall t/s` (`23,471` tokens; beat Qwen4's `5/8`; `links 2` hit the `4096` output cap and `capacity 2` scored `23/24`).
- **108K synthetic ledger 3-needle tool-call retrieval (`fast` profile, 7,400 rows)**: cold 108,714-token prefill + call finished in **47.32 s** (~2,385 t/s prefill; 2/3 labels, missed the 6% row); warm-cache reverse crosscheck passed **3/3 exact labels in 1.87 s** (`92.5 t/s`).

## Openbot autonomous trial

### Scored retry (`nemoexl3-2` — **76.5/100**, #1 in cohort)

After adding an empty-tool-call gateway retry and native TabbyAPI `reasoning_budget_tokens=6144` (with wrap-up message), a fresh checkout at `001533df` completed cleanly (`exit 0`, zero retries needed) in **27m 53s** (`1,673.0 s`) across `327` requests (`3` compactions at `196K–198K`):

- **Throughput & energy:** **`110.9` decode tok/s** (`112.5 t/s` at 50–100K, `109.0 t/s` at 100–150K, **`111.9 t/s` at 150–200K**), **`64.4` wall tok/s**, **`65.36%`** MTP draft acceptance, **`95.98 Wh`** GPU energy, `16,294 MiB` peak VRAM, `1.96 GiB` NVMe reads.
- **Verification & score (`76.5/100` — +4.0 over Qwen4 Radiance and Inkling 2 Mini):** passed **all 7/7 project checks**, **0 mobile TypeScript 6.0.3 errors** across all 7 modified mobile files, **`30/30` closed-phone push delivery** (owner & admin, rules off & on), **`8/8` live change identities**, **bidirectional owner desktop IPC round trip**, **all 4/4 sidebar selectors (including pinned)**, and **server live-activity exclusion (`liveExcluded: true`)**. Key scenario still failed because desktop/browser question & approval alerts, notification sounds, and hidden-row previews when hidden agents still work can leak.

### First attempt (`nemoexl3-long`, unscored)

The earlier attempt on the `256K` Q4 KV profile (`SPLIT=368`, `CHUNK=2048`, `BATCH=1`, `VISION=0`, MTP dyn3, 6 Zen 4 AVX-512 VBMI threads, warm `expert_stats`, Mistral official sampling `T=1.0, top_p=1.0, min_p=0.005`, `reasoning_effort="low"`, `16K` cap, `compact_at=196,000`):

- **Engine & memory performance (major win over Strata):** completed **298 requests up to 196,918 prompt tokens (1 clean compaction in 31.9 s) in 18m 10s** (`1,090.3 s`) with **0 HTTP errors** and **0 16K cap hits**, averaging **`107.9` decode tok/s** (`74,619` output tokens, **`65.49%`** MTP draft acceptance), **`68.4` wall tok/s** (**5.0× faster** than Strata Compact's `13.6` wall tok/s), **`64.78 Wh`** GPU energy (lowest of any Openbot run), `16,283 MiB` peak VRAM, **`3,502 MiB` minimum free RAM**, **`0.0 MiB` swap delta**, and `14.5 GiB` NVMe reads (vs `170.6 GiB` in 7 minutes on Strata).
- **Why it is unscored (frozen check & audit):** on request 298 (`183,581` tokens, with >100 minutes left), TabbyAPI's Mistral streaming parser logged `Failed to parse tool call arguments` and emitted `finish_reason="tool_calls"` with zero parsed tool calls, causing `oh-my-pi` to exit `0` mid-debug before the agent ever ran `type-checker` or existing E2E suites. The frozen 44-file (`+1,094 / -109`) patch omits one `packages/contracts/package.json` export (`1/7` project checks passed; key scenario: fail). A zero-credit read-only export mount passes all four existing E2E suites (`team`, `desktop`, `remote`, `mobile`). Code audit found clean implementations of hidden-row preview scrubbing, web notification/activity filtering, mobile live-activity filtering, and closed-phone push wiring — alongside blocking bugs where `GET /v1/agents` and the `agents` sync list filtered out personally hidden agents (breaking fresh-client restore), local desktop IPC used `"local-owner"` without mapping to the server owner UUID, and desktop alerts / pinned sidebar selectors were left untouched.
