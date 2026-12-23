# Coding on a single Radeon RX 9070 XT

Local coding and DevOps/SRE benchmarks on **one 16 GB Radeon RX 9070 XT (`gfx1201`) + Ryzen 5 7600X + 32 GB DDR5-6000** (Ubuntu 26.04.1, one model active at a time).

![Single 16 GB AMD RX 9070 XT Local AI Stack — Measured Benchmarks](assets/rx9070xt-summary.png)

## TL;DR — Best-Effort Runs

| Model & Engine | Best Effort / Cap | Context | Decode t/s | Prefill t/s | [Coding + Infra (`infra-code-v1`)](models/infra-code-bench.md) | Headline Benchmarks |
|---|---|---:|---:|---:|---|---|
| [**Glimmer 1.5 30B `IQ4R-S-V4 i8head`**](models/muse-glimmer-1.5-30b/radiance-iq4r.md) (Radiance `v2.13.0` + `rotkv`, **3× parallel**) | **`medium`** · `low` | **624K (`i6r`) · 925K (`i4r`, ~1M)** | **189–271** (**218–286** 3-seq · **92–98** prose · **81–94 @ 600K–750K**) | **969** (`120K`) | **100/100 (`medium`, 86.0 s)** | **Default + `~1M`:** **100% 350K** exact, `3.5 s` load, `0` swap |
| [**NemoChonk-Nano-95B `IQ2R-XL`**](patches/recipes/nemochonk-radiance-384k-fp8.yaml) (Radiance `v2.13.0` `#1561`/`#1685`) | **`low` / `6K` budget** | **384K** `FP8` (**512K–768K** `kv-stream`) | **108–128** (**98.3** prose · **45 @ 500K**) | **4,234–4,964** (`28s` @ `120K`) | **100/100** (`10/10` perfect) | **100% `120K` & `245K`** exact (`2.3×` faster prefill), `0` swap |
| [**NemoChonk-Nano-95B EXL3 `SC2.60bpw`**](models/nemochonk-nano-95b/exllamav3-rdna4.md) (ExLlamaV3 RDNA4) | `low` / `16K` · `high` / `6K` | 128K–256K | **106.7–127.9** (139.6 peak) | **2,321** (39K) | **100/100 in 241.7 s** (**50/50** Infra) | **Openbot #1 (76.5/100, 27m 53s)** · **DevBench 87–89** |
| [**Glimmer 1.5 30B EXL3-KFC `3.35bpw`**](models/muse-glimmer-1.5-30b/exl3-256k.md) (ExLlamaV3 RDNA4) | **`medium`** · `low` | **256K** | **126.8–154.4** (269 peak) | **1,471** (120K) | **100/100 (`medium`)** · 99/100 (`low`) | EXL3 fallback (`batch=2`, **4/4 exact 120K & 245K**, Tree-16) |
| [**Glimmer 1.5 30B Abliterated `3.50bpw-KV8`**](models/muse-glimmer-1.5-30b/exl3-256k.md) (ExLlamaV3 RDNA4) | `low` · `medium` | **256K** | **134.5–152.8** (292 peak) | **1,467** (120K) | **99/100** (`65.5 s` @ `low`) | Workday **8/8** (`168/168`) · **0/6** refusals |
| [**Qwen4-35B-A3B IQ4R-V4**](models/qwen4-35b-a3b/radiance-iq4r-v4.md) (Radiance `v2.13.0`) | `low` / `high` | 307K–400K | **222–254** (**172–207** prose) | **8,435** (16K) | **99/100 in 96.3 s** | Openbot **72.5/100** · `#1573` `high` fixed (`220 t/s`) |

> **Key rule on thinking budgets:** for **Glimmer 1.5**, **`medium` (`strength=32`, no hard cap)** hits **`100/100` in `83.9 s`** (`3.0×` faster than unbounded `high`). For **NemoChonk**, keep `low` + `16K` uncapped (`100/100`, `241.7 s`), or pair `high` with TabbyAPI `reasoning_budget_tokens=6144` + wrap-up (`100/100`, `-20.5%` s). For **Qwen4**, upgrading to **Radiance `v2.13.0`** fixes the `#1573` `high`-effort loop (`220.2 t/s` clean); on older `v2.11.0`, stay on `low` + `16K` (`99/100`, `96.3 s`). See [SAMPLING.md](SAMPLING.md).

Links: [agent TL;DR](TLDR.md), [**reproducible RDNA4 kernel patches**](patches/README.md), [**`deep-eng-v1` open-source benchmark**](deep-eng/README.md), [Coding + Infra benchmark](models/infra-code-bench.md), [DevBench interactive ACP workflow](devbench/README.md), [per-model results](models/README.md), [choosing a setup](GUIDE.md), [Openbot results](openbot-eval/README.md), and [benchmark tables](BENCHMARKS.md).

## Not "Naive Q2" — What Is Actually Quantized Here?

Before jumping into the numbers, a quick clarification on precision because `IQ2R-XL` in a filename often gets misread as a lobotomized 2-bit GGUF:

- **Muse Glimmer 1.5 30B (`548K–925K`) is NOT Q2 at all** — it is **`IQ4R-S-V4`** (`~4.0 bpw` FWHT-128 trellis weights, **`INT8` `lm_head`**, **`INT8` KV** on all 39 SWA layers, **`1.65 GiB` `INT8` Vision** in host RAM, and **`6-bit` (`i6r`) / `4-bit` (`i4r`) Hadamard-rotated KV** on the 13 global layers).
- **NemoChonk-Nano 95B `IQ2R-XL` (`320K–768K`) is heavily asymmetric, not uniform Q2** — every attention projection, SDSA sparse indexer, latent layer, shared expert, and `lm_head` is **full `INT8`** (`fwht128`) with a **full `FP8` KV cache** (`3.11 GiB` Pixtral BF16 Vision optional in host RAM, `0 B` VRAM). Only the 512 routed MoE experts are 2-bit FWHT-128 trellis (`0.0494` KLD).

Both run through **full `omp` tool-using agentic benchmarks** below — not cherry-picked `t/s` demos.

## Hard Agentic Benchmark ([`deep-eng-v1`](deep-eng/README.md)): Local 16 GB vs. Cloud Frontier

To test real multi-file debugging beyond saturated single-turn suites, we ran **7 hard systems tasks (`100` pts, `49` hidden adversarial checks)** inside isolated git repos with **full `omp` tools (`read`/`grep`/`edit`/`bash`)** — covering WAL torn-write crash recovery, `go test -race` deadlock/goroutine-leak debugging, MVCC SSI write-skew, two multi-file monorepo incident hunts, a 30-seed Raft §5.4.2 Figure-8 election simulator, and an incremental content-hashed build DAG:

![deep-eng-v1 4-Model Full-omp Scoreboard](assets/deep-eng-v1-scoreboard.png)

| Model (Full `omp` Harness) | Hardware | Score | Perfect | Wall Time | Output Tokens |
|---|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5 30B** (`IQ4R-S-V4 i8head`, `548K i6r` + Vision) | **Local 16 GB RX 9070 XT** | **`100 / 100`** | **`7 / 7`** | **`418.4 s`** (`7.0m`) | **`46,805`** (`1.0×`) |
| **Gemini 4 Neon** (`medium`) | Cloud Frontier | **`100 / 100`** | **`7 / 7`** | `1,327.1 s` (`22.1m`) | `137,081` (`2.9×`) |
| **NemoChonk-Nano 95B** (`IQ2R-XL` `INT8` trunk + `u2` exp, `320K` + Vision) | **Local 16 GB RX 9070 XT** | **`97 / 100`** | **`6 / 7`** | `1,470.4 s` (`24.5m`) | `165,254` (`3.5×`) |
| **DeepSeek v4.1 Flash** (`medium`) | Cloud Fast/Mid MoE | **`96 / 100`** | **`6 / 7`** | `382.4 s` (`6.4m`) | `115,093` (`2.5×`) |

## What we prefer

Based on the [Hugging Face Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (`DeepSWE-113` + `Terminal-Bench 2.1` at `262K` context — where **Muse-Glimmer-1.5-30B** leads every family that fits a 16 GB GPU + 32 GB RAM box, followed by **NemoChonk-Nano-95B** and **Qwen4-35B-A3B**) and our own **128K–307K** multi-turn coding workloads, we run all three behind one `llama-swap v286` endpoint with zero-swap hotswitching:

- **Default daily driver (`548K` + Vision / `624K` text-only `i6r`, and `812K` + Vision / `925K` `i4r` — 3× parallel full-VRAM on 16 GB!):** [Muse Glimmer 1.5 30B `IQ4R-S-V4 i8head` (`dannybastos`, `16.61 GiB`) on Radiance `v2.13.0` Turbo + `rotkv`](models/muse-glimmer-1.5-30b/radiance-iq4r.md) (`12.07 GiB` static VRAM + our [`radiance-2.13.0-glimmer-turbo.patch` & `radiance-2.13.0-glimmer-rotkv.patch`](patches/README.md)). Boots in **`3.51 s`**, `0` swap: **`i8` (`458K`)** hits **`100/100` on [infra-code-v1](models/infra-code-bench.md) in `86.0 s` (`216.2 t/s`)**; **`i6r` (`655,408` ctx, default)** runs `232–253 t/s` short, **`100%` `3/3` exact @ `350K`** (`110–134 t/s`), and `82–94 t/s` @ `600K`; **`i4r` (`976,240` ctx / `~1M`)** runs `247–266 t/s` short, `100%` `3/3` exact @ `350K`, and **`81–94 t/s` @ `750,845` live tokens** (`0.39 s` warm TTFT). *(Keep [EXL3-KFC `3.35bpw` / abliterated `mrv777` `3.50bpw-KV8`](models/muse-glimmer-1.5-30b/exl3-256k.md) + our [`gfx1201` WMMA + Tree-16 patches](patches/README.md) for `batch=2`, `1,471 t/s` cold prefill, or abliterated use.)*
- **Heavy multi-file reasoning, Infra/SRE & UI craft (`320K` + Vision / `384K` text-only `FP8` KV, up to `768K` w/ `kv-streaming: on`):** **NemoChonk-Nano-95B `IQ2R-XL` (`danielcherubini`) on Radiance `v2.13.0` (`#1561`/`#1685`)** (`127.7 t/s`, `4.2–5.0K t/s` prefill, **`97/100` `deep-eng-v1`**, `100/100` `infra-code`, `0` swap — see [`patches/recipes/nemochonk-radiance-384k-fp8.yaml`](patches/recipes/nemochonk-radiance-384k-fp8.yaml)), with [ExLlamaV3 RDNA4 (`SC2.60bpw`, `256K`)](models/nemochonk-nano-95b/exllamav3-rdna4.md) as the proven `2×` parallel fallback. With 6 Zen 4 AVX-512 VBMI CPU threads (`EXL3_MOE_HOST_CORES=0`) and warm heterogeneous expert placement (`SPLIT=352–368`), it is **`#1` local on Openbot (`76.5/100`, `27m 53s`)**, **`#1` local on DevBench blind judge (`87–89`, 1 pt behind frontier)**, and **`100/100` (`50/50` Infra)** on [infra-code-v1](models/infra-code-bench.md) at **`106.6–127.9 tok/s`** with zero swap.
- **Ultra-long context (`256K–307K+`) & fastest prefill:** [Qwen4-35B-A3B on Radiance `v2.13.0`](models/qwen4-35b-a3b/radiance-iq4r-v4.md) (`99/100` on [infra-code-v1](models/infra-code-bench.md), `8.4K` prefill, **`+33.4%` prose `206.7 t/s`** and **`+39.9%` 26K decode `138.6 t/s`** vs `v2.11.0`, with `#1573` `high`-effort looping fixed at `220.2 t/s`).
- **Optional max-speed short sessions (`<= 65K`):** [Muse Glimmer 1.5 30B IQ4R Turbo on Radiance `v2.13.0`](models/muse-glimmer-1.5-30b/radiance-iq4r.md) with our unified 644-line [`radiance-2.13.0-glimmer-turbo.patch`](patches/README.md) (**8/8 Workday / 168/168 checks in `83.8–85.2 s` at `210.7–215.8 t/s`**, `226.5–260.1 t/s` greedy, `435.5 t/s` @ `60K`).

Radiance ([`v2.13.0`](https://codeberg.org/StillDeadcode/radiance), upgraded from `v2.11.0`) is a standalone local inference engine with Linux HIP kernels tuned for AMD RDNA4 (`gfx1201`) and Strix Halo GPUs. Instead of GGUF, it loads `.rad` containers (`rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`, 43.49 GB, bundled DFlash2 depth 3) with INT8 KV, a 12 GiB host RAM expert pool, disk n-grams, 32 checkpoint slots, and 4,096-token batches. `v2.13.0` natively includes the uncapped AQL chaining from [issue #1481](https://codeberg.org/StillDeadcode/radiance/issues/1481) (see [the Radiance page](models/qwen4-35b-a3b/radiance-iq4r-v4.md#decode-switches-on-2.11.0) for the `v2.11.0` baseline vs. `v2.13.0`).

On our full [Openbot coding test](openbot-eval/README.md), Qwen4 on Radiance tied Inkling 2 Mini on Nib for the highest score (72.5/100) while finishing in 23m 42s instead of 62m 16s and using 87.55 Wh of GPU energy instead of 296 Wh. On [cold long-context lookups](BENCHMARKS.md#qwen4-on-radiance), it read 400,090 tokens in 67.24 s (compared to 140.97 s on Strata) and found more labels than Strata at both 300K and 400K.

Two limits matter. First, none of the six Openbot patches passed the full two-person privacy scenario, because desktop and browser alerts can still leak and pinned chats can stay visible. Second, every long Radiance JSON reply included Markdown fences that broke strict JSON parsing. Do not trust exact ID lookups from long prompts without a search tool.

[Split KV on Glimmer and Inkling](models/split-kv.md) fit 307,200 tokens on this card. Keeping sliding windows in FP16 did not improve first-try recall or consistently raise throughput over uniform Q4_0. Glimmer scored 70.5/100 on Openbot but still leaked alerts. Inkling repeated two reads and produced no patch. We kept our defaults.

## What the Openbot test asks

[Openbot](https://github.com/openbot-hub/openbot) lets several people share a server and work with AI agents in one place. At the version we tested, hiding an agent changed the list for everyone, and muting it kept the chat in your list.

The ["Hide for me" issue](https://github.com/openbot-hub/openbot/issues/11831#issuecomment-7849948145) asks for a personal hide setting. We turned that request into a coding test. Six setups completed it: Qwen4 on Radiance and Vulkan, Inkling 2 Mini on Nib, two local Glimmer cache configurations, and hosted Glimmer via Stencil. Each started from the same copy of Openbot. We reviewed and tested every patch independently.

Five patches picked the right recipients in all 30 simulated phone tests. None got the full end-to-end scenario right.

## Which setup to pick

Keep thinking enabled for feature work. For our typical **128K–300K** coding sessions, start with **Glimmer 1.5 `EXL3-KFC-3.35bpw`** (`256K`, `medium` effort) as the daily driver, switch to **NemoChonk 95B `EXL3`** (`128K–256K`) for heavy multi-file/Infra/UI tasks, and use **Qwen4 on Radiance `v2.13.0`** when you need `307K+` context or maximum prefill speed. For shorter tasks, [compare low and high effort](GUIDE.md#choosing-a-reasoning-level) on your own workload.

| If you want to... | Start with | What happened here |
|---|---|---|
| Everyday `128K–256K` agentic coding (default) | [Glimmer 1.5 EXL3-KFC `3.35bpw` + `gfx12` QAttn](models/muse-glimmer-1.5-30b/exl3-256k.md) | **100/100** [infra-code-v1](models/infra-code-bench.md) (`medium`), **100/100 in 6m 16s** on [DevBench](devbench/README.md), **4/4** exact 120K & 245K Fieldpost, `+11.9%` warm 244K decode w/ [`exl3-pr836-gfx12.patch`](patches/README.md). |
| Heavy `128K–256K` Infra/SRE, multi-file & UI craft | [NemoChonk 95B EXL3 on ExLlamaV3 RDNA4](models/nemochonk-nano-95b/exllamav3-rdna4.md) | **#1 local Openbot (`76.5/100`)**, **#1 local DevBench blind judge (`87–89`)**, **100/100** (`50/50` Infra), **106.6–127.9 t/s**, `0` swap. |
| Ultra-long `256K–307K+` sessions & fastest prefill | [Qwen4 on Radiance `v2.13.0`](models/qwen4-35b-a3b/radiance-iq4r-v4.md) | `72.5/100` Openbot (23m 42s); `v2.13.0` adds `+33.4%` prose, `+39.9%` 26K decode, and fixes `#1573` `high` effort (`220.2 t/s`). |
| Max-speed focused coding under `65K` | [Glimmer 1.5 IQ4R Turbo on Radiance `v2.13.0`](models/muse-glimmer-1.5-30b/radiance-iq4r.md) | Passed 8/8 Workday requests in 83.8–85.2 s at 210.7–215.8 t/s, `435.5 t/s` @ 60K, 644-line [`turbo-2.13.patch`](patches/README.md). |
| Get a first Openbot patch back fast | [Local Glimmer 1.5 30B](GUIDE.md#how-to-run-a-guided-retry) | Finished first in 16m 12s and scored 64.5/100 (70.5 with split KV). Desktop and server disagreed on what was hidden. |
| Fix a small bug with tools | [Inkling on Nib, low effort](openbot-eval/REPAIRS.md) | Fixed two repos in 30.08 s and passed all 40 tests. |
| Revise a function in chat | [Glimmer, low effort](openbot-eval/DIALOGUE.md) | Passed all three rounds in 13.72 s total. |

Radiance and Nib are the engines that run the models. Changing the engine also changes how weights are compressed and how tokens are drafted. Five completed Openbot runs used this PC. One used a hosted service for comparison.

## Why tokens per second can mislead

Qwen4 on Radiance averaged 103 tokens/s over the entire Openbot run. Local Glimmer averaged 45.9 tokens/s and still finished 7m 30s sooner. The reason is output length: Glimmer wrote 44,578 tokens (including reasoning), and Qwen4 wrote 146,540.

Even summarizing a long chat takes time. Inkling spent 13m 51s on three automatic summaries. For coding tasks, look at [time to a patch and what still needs fixing](GUIDE.md) first.

## Long logs and exact lookups

We hid three labels inside a synthetic build log. [Qwen4 on Radiance](BENCHMARKS.md#qwen4-on-radiance) found all three at 300,078 tokens and two at 400,090 tokens, but it wrapped all three long replies in Markdown code fences so strict JSON parsing failed.

For exact IDs, use a search tool. In a [separate Glimmer test](BENCHMARKS.md#read-only-lookup-control), the client kept the log outside the model and fetched only the requested rows. Glimmer got every label right across logs up to 499,996 tokens.

## Test system and methods

Hardware: Radeon RX 9070 XT (16 GB VRAM), Ryzen 5 7600X, 32 GB DDR5-6000 (two 16 GB sticks), Ubuntu 26.04.1, Mesa RADV 26.2.4, and HIP builds for `gfx1201`. We ran one GPU workload at a time. Some builds included experimental patches.

[oh-my-pi 19.8.4](results/omp-release.tsv) gave each agent isolated tools to read, edit, and test code. A separate grader scored the submitted patch. The [Openbot rubric](openbot-eval/RUBRIC.md) explains how a patch can score over 70 and still fail the end-to-end test.

## Explore the data

- Quick copy-paste summary for agents: [TLDR.md](TLDR.md).
- Reproducible RDNA4 (`gfx1201`) kernel patches, YAML/Containerfile recipes & upstream credits (`655K` `i6r` & `976K / ~1M` `i4r` Glimmer Radiance, ExLlamaV3 `gfx1201` WMMA + Tree-16 + FP64 RoPE, NemoChonk `#837/#791/#816/#813`): [patches/README.md](patches/README.md).
- Results grouped by model, quantization, and engine: [models/](models/README.md).
- Request examples and checksums: [SAMPLING.md](SAMPLING.md), [results/models.txt](results/models.txt), and [results/engines.tsv](results/engines.tsv).
- Interactive multi-ACP full-stack benchmark (`omp` & `opencode` via `llama-swap`): [devbench/README.md](devbench/README.md) and [devbench/runs.csv](devbench/runs.csv).
- Full tables: [BENCHMARKS.md](BENCHMARKS.md), [small repairs](openbot-eval/REPAIRS.md), and [long tool sessions](BENCHMARKS.md#agent-sessions).
- Memory and speed experiments: [STRATA-NEMO.md](STRATA-NEMO.md) and [openbot-eval/SPEED.md](openbot-eval/SPEED.md#maya-s-on-hip).
- Raw CSV files: [163 benchmark records](results/overview.csv), [Openbot runs](openbot-eval/runs.csv), and [requests by prompt size](openbot-eval/depth.csv).

Run `python3 verify.py` with Python 3.10 or newer to check tables, scores, and local links using the standard library only.

## Credits & upstream projects

All measurements, patches, and recipes in this repo build on the work of the upstream maintainers, PR contributors, and quantizers:

- **Engines & tooling:** [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes), [`theroyallab/tabbyAPI`](https://github.com/theroyallab/tabbyAPI), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap), [`Niko1221/Strata`](https://github.com/Niko1221/Strata), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).
- **Ported / cherry-picked PR authors:** `@lazm0` (ExLlamaV3 `#836`), `@dev-gvs` (ExLlamaV3 `#821`), `@Scorpoon` (ExLlamaV3 `#791`, `#813`, `#816`), `@LINCOLN-LCL` (ExLlamaV3 `#837`).
- **Quantizers:** [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-Abliterated-EXL3-SC-3.50bpw-KV8), [`turboderp`](https://huggingface.co/turboderp), [`aktor-lab`](https://huggingface.co/aktor-lab), and [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw). See [patches/README.md](patches/README.md) for full per-patch attribution.

These results cover December 2026. The public repository holds reviewed measurements and settings only. Raw conversations, credentials, host configuration, and internal launchers stay private.
