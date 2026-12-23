# Coding on a single Radeon RX 9070 XT

Local coding and DevOps/SRE benchmarks on **one 16 GB Radeon RX 9070 XT (`gfx1201`) + Ryzen 5 7600X + 32 GB DDR5-6000** (Ubuntu 26.04.1, one model active at a time).

## TL;DR — Best-Effort Runs

| Model & Engine | Best Effort / Cap | Context | Decode t/s | Prefill t/s | [Coding + Infra (`infra-code-v1`)](models/infra-code-bench.md) | Headline Benchmarks |
|---|---|---:|---:|---:|---|---|
| [**Glimmer 1.5 30B EXL3-KFC `3.35bpw`**](models/muse-glimmer-1.5-30b/exl3-256k.md) (ExLlamaV3 RDNA4) | **`medium`** · `low` | **256K** | **126.8–154.4** (269 peak) | **1,471** (120K) | **100/100 (`medium`)** · 99/100 (`low`) | **4/4 exact 120K & 245K Fieldpost** |
| [**Glimmer 1.5 30B Abliterated `3.50bpw-KV8`**](models/muse-glimmer-1.5-30b/exl3-256k.md) (ExLlamaV3 RDNA4) | `low` · `medium` | **256K** | **134.5–152.8** (292 peak) | **1,467** (120K) | **99/100** (`65.5 s` @ `low`) | Workday **8/8** (`168/168`) · **0/6** refusals |
| [**Glimmer 1.5 30B IQ4R Turbo**](models/muse-glimmer-1.5-30b/radiance-iq4r.md) (Radiance HIP, Stock/Uncens.) | **`medium`** · `low` / `4K` | 65K | **206.6–229.7** (435.5 @ 60K) | **1,045–1,123** | **100/100 (`medium`, 83.9 s)** · 99/100 (`43.6 s`) | Workday **8/8** (`168/168`) in **83.8–85.2 s** |
| [**NemoChonk-Nano-95B EXL3 `SC2.60bpw`**](models/nemochonk-nano-95b/exllamav3-rdna4.md) (ExLlamaV3 RDNA4) | `low` / `16K` · `high` / `6K` | 128K–256K | **106.7–127.9** (139.6 peak) | **2,321** (39K) | **100/100 in 241.7 s** (**50/50** Infra) | **Openbot #1 (76.5/100, 27m 53s)** · **144/144** coding |
| [**Qwen4-35B-A3B IQ4R-V4**](models/qwen4-35b-a3b/radiance-iq4r-v4.md) (Radiance HIP) | `low` / `16K` | 307K–400K | **254.3** (271.5 short) | **8,435** (16K) | **99/100 in 96.3 s** (`2.2×` slower wall than Glimmer) | Openbot **72.5/100** (23m 42s) · **400K** in 67.2 s |

> **Key rule on thinking budgets:** for **Glimmer 1.5**, **`medium` (`strength=32`, no hard cap)** hits **`100/100` in `83.9 s`** (`3.0×` faster than unbounded `high`). For **NemoChonk**, keep `low` + `16K` uncapped (`100/100`, `241.7 s`), or pair `high` with TabbyAPI `reasoning_budget_tokens=6144` + wrap-up (`100/100`, `-20.5%` s). For **Qwen4** on Radiance 2.11.0, keep `low` + `16K` (`99/100`, `96.3 s`) — hard caps did not rescue `high` (`78/100`, issue `#1573`). See [SAMPLING.md](SAMPLING.md).

Links: [agent TL;DR](TLDR.md), [**reproducible RDNA4 kernel patches**](patches/README.md), [Coding + Infra benchmark](models/infra-code-bench.md), [DevBench interactive ACP workflow](devbench/README.md), [per-model results](models/README.md), [choosing a setup](GUIDE.md), [Openbot results](openbot-eval/README.md), and [benchmark tables](BENCHMARKS.md).

## What we prefer

We split our recommendation by context size:

- **Focused coding within 65,536 tokens:** [Muse Glimmer 1.5 30B IQ4R Turbo on Radiance](models/muse-glimmer-1.5-30b/radiance-iq4r.md) (stock or Danielkgr Uncensored IQ4R). With 15-node masked-tree decode, 32-WGP split prefill, PR #1517 op fusions, uncapped chained launches (`RADIANCE_AQL_CHAIN_ROOM=0`), PRs #1503/#1532/#1533/#1562/#1497, host-mapped BF16 selector tables, and `batch=64`, stock passed **8/8 multi-turn coding requests (168/168 checks) in 85.17 s at 210.65 decode t/s** and Uncensored passed **8/8 (168/168) in 83.77 s at 215.80 t/s**, scoring **99/100 in 43.6–49.0 s** (`100/100` at `high`) on our [Coding + Infra/SRE benchmark](models/infra-code-bench.md) and reaching **435.5 decode t/s (2.19× baseline)** at 60K context.
- **Large 95B MoE for Infra/SRE and 128K–256K coding:** [NemoChonk-Nano-95B on ExLlamaV3 RDNA4 (`SC2.60bpw`)](models/nemochonk-nano-95b/exllamav3-rdna4.md). With 6 Zen 4 AVX-512 VBMI CPU threads (`EXL3_MOE_HOST_CORES=0`) and warm heterogeneous expert placement (`SPLIT=352`, `CHUNK=4096`), it hits **106.7–127.9 tok/s solo decode (139.6 peak)** and **2,321 tok/s 39K prefill** with zero swap growth, passing **144/144** Python coding cases in `61.7 s` and scoring **`100/100` (`50/50` Infra across all arms)** on [infra-code-v1](models/infra-code-bench.md) at `low` effort with a `16K` cap.
- **Long autonomous coding (65K–307K) and 300K–400K prompts:** [Qwen4-35B-A3B on Radiance](models/qwen4-35b-a3b/radiance-iq4r-v4.md) (`99/100` on [infra-code-v1](models/infra-code-bench.md) at `low`/`16K` in `96.3 s` at `254.3 decode t/s`).

Radiance (v2.11.0, on [Codeberg](https://codeberg.org/StillDeadcode/radiance)) is a standalone local inference engine, separate from llama.cpp and Strata. It provides Linux HIP kernels tuned for AMD RDNA4 (`gfx1201`) and Strix Halo GPUs. Instead of reading GGUF files, it loads its own `.rad` container format. Here we run `rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4`, a 43.49 GB file that bundles Qwen4-35B-A3B in IQ4R-V4 quantization with a DFlash2 speculative drafter (draft depth 3). To fit on a 16 GB card, Radiance uses an INT8 KV cache, keeps a 12 GiB pool of experts in host RAM, reads the n-gram table from disk, keeps 32 checkpoint slots, and processes 4,096 tokens per batch. We run a patched build with the two chain-room decode switches from [issue #1481](https://codeberg.org/StillDeadcode/radiance/issues/1481); see [the Radiance page](models/qwen4-35b-a3b/radiance-iq4r-v4.md#decode-switches-on-2.11.0) for the +15% decode measurement.

On our full [Openbot coding test](openbot-eval/README.md), Qwen4 on Radiance tied Inkling 2 Mini on Nib for the highest score (72.5/100) while finishing in 23m 42s instead of 62m 16s and using 87.55 Wh of GPU energy instead of 296 Wh. On [cold long-context lookups](BENCHMARKS.md#qwen4-on-radiance), it read 400,090 tokens in 67.24 s (compared to 140.97 s on Strata) and found more labels than Strata at both 300K and 400K.

Two limits matter. First, none of the six Openbot patches passed the full two-person privacy scenario, because desktop and browser alerts can still leak and pinned chats can stay visible. Second, every long Radiance JSON reply included Markdown fences that broke strict JSON parsing. Do not trust exact ID lookups from long prompts without a search tool.

[Split KV on Glimmer and Inkling](models/split-kv.md) fit 307,200 tokens on this card. Keeping sliding windows in FP16 did not improve first-try recall or consistently raise throughput over uniform Q4_0. Glimmer scored 70.5/100 on Openbot but still leaked alerts. Inkling repeated two reads and produced no patch. We kept our defaults.

## What the Openbot test asks

[Openbot](https://github.com/openbot-hub/openbot) lets several people share a server and work with AI agents in one place. At the version we tested, hiding an agent changed the list for everyone, and muting it kept the chat in your list.

The ["Hide for me" issue](https://github.com/openbot-hub/openbot/issues/11831#issuecomment-7849948145) asks for a personal hide setting. We turned that request into a coding test. Six setups completed it: Qwen4 on Radiance and Vulkan, Inkling 2 Mini on Nib, two local Glimmer cache configurations, and hosted Glimmer via Stencil. Each started from the same copy of Openbot. We reviewed and tested every patch independently.

Five patches picked the right recipients in all 30 simulated phone tests. None got the full end-to-end scenario right.

## Which setup to pick

Keep thinking enabled for feature work. Start with Qwen4 on Radiance at high effort. For shorter tasks, [compare low and high effort](GUIDE.md#choosing-a-reasoning-level) on your own workload.

| If you want to... | Start with | What happened here |
|---|---|---|
| Focused multi-turn coding & infra within 65K | [Glimmer 1.5 IQ4R Turbo on Radiance](models/muse-glimmer-1.5-30b/radiance-iq4r.md) | Passed 8/8 interactive requests in 83.8–85.2 s at 210.7–215.8 t/s and 99/100 [infra-code-v1](models/infra-code-bench.md) in 43.6–49.0 s. |
| Large 95B MoE for Infra/SRE & 128K–256K tasks | [NemoChonk 95B EXL3 on ExLlamaV3 RDNA4](models/nemochonk-nano-95b/exllamav3-rdna4.md) | **100/100** [infra-code-v1](models/infra-code-bench.md) (`50/50` Infra), 144/144 coding (61.7 s), **106.7–127.9 t/s** decode, **2,321 t/s** prefill. |
| Hand off a feature across several apps (307K) | [Qwen4 on Radiance](openbot-eval/README.md#what-broke) | Tied Inkling at 72.5/100 in 23m 42s; 99/100 [infra-code-v1](models/infra-code-bench.md) at `low`/`16K` in 96.3 s. |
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
- Reproducible RDNA4 (`gfx1201`) kernel patches & build steps (ExLlamaV3 HIP WMMA Q4/Q8 KV Flash-Decoding + `q_len=16` DFlash-2, Radiance `v2.13.0` Glimmer Turbo): [patches/README.md](patches/README.md).
- Results grouped by model, quantization, and engine: [models/](models/README.md).
- Request examples and checksums: [SAMPLING.md](SAMPLING.md), [results/models.txt](results/models.txt), and [results/engines.tsv](results/engines.tsv).
- Interactive multi-ACP full-stack benchmark (`omp` & `opencode` via `llama-swap`): [devbench/README.md](devbench/README.md) and [devbench/runs.csv](devbench/runs.csv).
- Full tables: [BENCHMARKS.md](BENCHMARKS.md), [small repairs](openbot-eval/REPAIRS.md), and [long tool sessions](BENCHMARKS.md#agent-sessions).
- Memory and speed experiments: [STRATA-NEMO.md](STRATA-NEMO.md) and [openbot-eval/SPEED.md](openbot-eval/SPEED.md#maya-s-on-hip).
- Raw CSV files: [163 benchmark records](results/overview.csv), [Openbot runs](openbot-eval/runs.csv), and [requests by prompt size](openbot-eval/depth.csv).

Run `python3 verify.py` with Python 3.10 or newer to check tables, scores, and local links using the standard library only.

These results cover December 2026. The public repository holds reviewed measurements and settings only. Raw conversations, generated patches, credentials, host configuration, and internal launchers stay private.
