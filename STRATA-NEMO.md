# Can a 95B model run on a 16 GB Radeon?

**Yes, with help from system memory and an SSD.** On a 9070 XT with 32 GB of RAM, Mistral’s NemoChonk Nano 95B passed all 40 tests on our two small repairs. With the Compact model and a 65,536-token window, the pair took **2m 14s at low effort** and **3m 03s at high effort**, excluding startup.

For this machine, we’d start with the Compact file and give it 20 GiB of system RAM for experts. We’d still watch memory use. Even a successful run moved data to swap, and the short tests ended with a resource warning.

[Repair results](#oh-my-pi-on-strata) · [Memory and disk use](#when-to-use-the-ssd-tier) · [Ubuntu build](#what-ran-on-ubuntu) · [All benchmarks](BENCHMARKS.md)

## How it fits

NemoChonk splits part of its work across groups of weights called **experts**. Each token needs only some of them. Strata keeps frequently used experts on the GPU, holds others in main memory and can read the rest from the model file on disk. That’s how a file larger than the card’s memory can run.

These are the publisher’s figures for Strata 0.2.35. We tested Compact on Linux on 19 December 2026.

| [Published packs](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/tree/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36) | File size | Bits per routed expert weight | Recommended VRAM + RAM | Golden-36 top-1 / mean KL |
| --- | ---: | ---: | --- | ---: |
| Compact | 35.53 GiB | 2.92 | 12 + 32 GB | 94.58% / 0.0418 |
| Ultra | 47.22 GiB | 4.02 | 16 + 48 GB | 98.25% / 0.0097 |

**Why Compact?** Ultra would fill the available RAM and video memory before we made room for the conversation or temporary calculations. Reading missing experts from disk can take much of the time. The [publisher](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/blob/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36/README.md) suggests a window of 32K to 65K tokens on this class of card.

Even the conversation itself takes a significant share. The [NCX runtime](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_main.cu) budgets 10,240 bytes per token for eight BF16 attention layers and their index keys. That’s 2.93 GiB at 307,200 tokens or 4.88 GiB at 512,000. The [control panel estimate](https://github.com/Niko1221/Strata/blob/v0.2.35/terminal/strata_control/nemochonk_family.py) assumes FP8.

<details>
<summary>What the publisher’s quality and speed numbers mean</summary>

Golden-36 checks whether the compressed model picks the same most likely token as the original at 5,760 fixed positions. Mean KL measures how much their predicted probability distributions differ. Coding tests ask a different question, as do the task evaluations in the [Artificial Analysis index](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5-1).

In a separate ten-prompt release test on a Windows R9700 with 32 GB of video memory, Compact scored 91.95%. The release gave no Ultra quality score for that test. With DMTP-5 drafting, greedy generation rose from 78.4 to 90.5 tokens/s for Compact and from 64.0 to 76.9 for Ultra. Our Linux results follow.

</details>

## What ran on Ubuntu

We built Strata’s NemoChonk engine, NCX, from source for this card. The [0.2.35 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) lists Linux packages for RX 6000 and RX 7000. Its Windows package includes our GPU target, gfx1201.

<details>
<summary>Build settings, skipped tests and file formats</summary>

The [HIP build](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/hip/CMakeLists.txt) defines two NemoChonk binaries. The Qwen4 executable serves a different architecture. The [device table](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_arch.hpp) recognizes gfx1201 as RDNA4. Check the runtime device log because the HIP build still says CUDA in its version string.

We used [source revision `1503ce9`](https://github.com/Niko1221/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2), Ubuntu ROCm 7.1 user-space packages, Clang 21, CMake and Ninja. The first link selected GCC 16 headers with unresolved atomic wait symbols. Selecting the GCC 15 install directory consistently for the C++ and HIP targets fixed the link.

The unmodified unit suite timed out twice, at 30 and 160 seconds, immediately after the tiled attention cases.

The next test waits on a GPU peer signal. The [timer implementation](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/nc_kernels.cu#L4972) returns zero on AMD, leaving a large loop limit in effect. A separate test executable omitted that peer test. The remaining checks passed with the engine's own elastic VMM test also skipped as unsupported. The production engine source stayed unchanged.

The separate GGUF loader refused the Unsloth UD-IQ2_XXS file on tensor type 23. Its [type map](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/nc_gguf.hpp#L49) has no IQ types. Keep the original GGUF for llama.cpp. The native pack already quantizes the 95B model for consumers and takes the separate NCX path. Cutting arbitrary layers or bytes would invalidate its architecture or offsets.

</details>

### Local speed and correctness

The fixed run read 4,096 prompt tokens at 456.3 tokens/s and generated 128 tokens at 48.95 tokens/s. In a separate paired greedy run, DMTP-5 increased aggregate generation from 39.6 to 60.2 tokens/s. The two paths produced identical tokens on all four prompts. Code and prose each reached the 128-token limit.

Using Mistral sampling without drafting, both low-effort questions passed. The high-effort `free_slots` repair passed **36/36** isolated cases. It took 1.34 s to process the prompt and 29.51 s to generate 1,404 tokens at 47.57 tokens/s. The full process took 53.61 s including model load and the two short checks. Peak GPU power was 201 W. This checks one function through the engine’s text protocol. The separate oh-my-pi tests below use the OpenAI-compatible server and real repository tools.

**Check the warning before running a long session.** The benchmark, chat, DMTP-5 and sampled logs all end with a HIP `SharedSignalPool` resource leak warning. All four exited successfully. These short jobs cannot establish whether usage grows over time.

## oh-my-pi on Strata

**Low effort finished 48.88 seconds sooner.** Both settings passed all 40 tests without a failed tool call or a cut-off response. At high effort the model wrote 3,185 more tokens. It spent 5,991 tokens on reasoning alone. Writing them slightly faster didn’t make up for the extra work.

We used [oh-my-pi](results/omp-release.tsv) to run the [invoice and shuttle repairs](openbot-eval/REPAIRS.md) through Strata’s OpenAI-compatible server. Each pair started with a fresh server and one 65,536-token conversation window. The second task could reuse text from the first. The hidden tests stayed outside the agent.

| Effort | Invoice | Shuttle | Output | Reasoning | Decode t/s | Agent time | GPU Wh | NVMe reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 54.09 s | 80.19 s | 4,107 | 2,606 | 45.0 | 134.28 s | 6.30 | 46.22 GiB |
| High | 71.57 s | 111.59 s | 7,292 | 5,991 | 46.7 | 183.16 s | 9.69 | 33.73 GiB |

The high-effort run kept at least 6,273 MiB available and wrote only 0.24 MiB to swap. The low-effort run kept at least 7,344 MiB available but wrote about 805 MiB to swap, mostly during the first task.

<details>
<summary>Why we limited experts to 20 GiB and how we configured the server</summary>

We used a local HIP binary, verified the tokenizer by hash and used the native Tekken v15 tool format. Both effort levels got the same prompts, tools and starting files as the other models.

**Sampling.** Each call requests at most 16,384 new tokens, temperature 1, top P 1, min P 0.005, top K off and seed 42, with no penalties or speculation.

Both the low and high effort protocol checks verified the rendered setting, the engine's generation command and streaming tool argument types. This CPU-only check uses Strata's test fixture. All scores in the [repository table](BENCHMARKS.md#oh-my-pi-repository-tasks) came from live inference. The native engine defaults to top P 1 and top K 0, so those neutral options are absent from its command header.

**Initial high-effort control.** The invoice and shuttle sessions both passed. Strata's automatic placement selected 24.56 GiB for host experts. Its default answer reserve limited reasoning to 12,288 tokens per response. The longest response used 3,042 total tokens, well below that threshold. The pair took 215.54 seconds, generated 8,096 tokens, including 6,535 reasoning tokens, and used 10.11 Wh of GPU energy.

During the invoice job, live checks showed about 2.9 GiB of swap in use and swap-in activity. The last invoice response slowed to 21.1 tokens/s. These observations motivated the 20 GiB limit in the launcher.

The current launcher sets `answer_room=false` and `reasoning_budget_tokens=0` to match the shared output allowance of the other agents. The [I/O table](BENCHMARKS.md#strata-repository-timing-and-memory) reports total swap traffic and physical drive reads during each job. The 20 GiB and automatic controls differ in both RAM policy and answer reserve. These small runs cannot isolate a causal speedup.

</details>

## When to use the SSD tier

The SSD helps when the model is too large for memory. **Disk reads can continue after the first answer starts.** We measured 4.35 GiB of reads in the next 35.80 seconds, which included reading two more prompts.

[NCX](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_main.cu#L1616) uses GPU expert slots, a pinned RAM buffer and a [memory-mapped pack](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_pack.cpp#L286). The OS page cache may satisfy a file-backed lookup without a physical drive read.

The engine's fixed run reported 3,399 hot expert slots, 23.94 GiB pinned, 624 mapped fetches during generation, 14.28 GiB fetched across tiers and an 80.4% GPU hit fraction. The process reported 14.63 GiB GPU allocation and 24.35 GiB resident host memory.

The 8,192-token tests used automatic placement. The model file lives on the local NVMe drive. The monitor sampled Linux process read bytes and drive sectors every 250 ms during the sampled run. The first sample with generated output already had seven tokens. The later interval includes the next two prefills. Drive totals include all processes.

| Observed interval | Elapsed | NCX process reads | Whole NVMe reads |
| --- | ---: | ---: | ---: |
| Monitoring start through first observed output | 14.77 s | 30.44 GiB | 30.44 GiB |
| First observed output through completion of all three requests | 35.80 s | 4.35 GiB | 4.35 GiB |

The drive averaged **124.5 MiB/s** over the second interval. The process and drive counters differed by less than 5 MiB. This confirms disk reads continued during inference. The sampled run pinned 23.91 GiB, left at least 3,604 MiB available and showed zero increase in swap use. The earlier fixed benchmark briefly used 941 MiB more swap.

**Use the 20 GiB expert limit for agent sessions.** The short benchmark harness defaults to automatic placement with a 4 GiB reserve. To reproduce the agent's RAM policy there, add `--ram 20`. This sets `--ram-gib 20` on NCX and frees roughly 4 GiB for other work at the cost of potentially more disk reads.

Watch available RAM and the `si` and `so` columns of `vmstat 1` for swap traffic. The SSD tier is automatic and separate from OS swap. It helps fit the model but cannot guarantee fast access to every expert or accurate long-context recall.

## Strata 0.2.36 trial (20 December 2026)

We tested the shipped [0.2.36 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.36) (`strata-nemochonk 0.1.87` Linux rx9070 HIP package and `strata-control 0.1.87`) against the 35.53 GiB Compact pack v3.1. **Keep v0.2.35 active.** The 0.1.87 control/server only changed tool-argument escaping (`</`, PR #10394) and did not fix the regressions below.

### Fixed benchmark (8,192 context, `--vram-gib 15 --ram-gib 20`)

| Run | PP512 t/s | PP4096 t/s | TG128 t/s | Expert hit | SSD reads | Peak VRAM MiB | Min available MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.35 | 86.4 | 513.2 | 47.42 | 0.8041 | 1,435 | 15,125 | 7,647 |
| v0.2.36 default | 285.1 | 1,247.5 | 41.11 | 0.9218 | 334 | 15,292 | 3,506 |
| v0.2.36 CPU6 + pageable 0 | 334.7 | 826.9 | 49.81 | 0.7927 | 2,271 | 15,296 | 7,269 |

### Long-context probe (307,200 context)

Three Openbot source prompts (4,096 / 6,144 / 8,192 tokens, 128 output tokens each, chunk 2,048, deferred copies, `--ram-gib 20`):

| Engine | Inference s | Decode t/s | Warm reads GiB | Drive reads GiB | Min available MiB | Decode reads GiB (4K / 6K / 8K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.35 tuned profile | 30.45 | 37.38 | 5.23 | 36.94 | 7,453 | 0.44 / 0.54 / 0.58 |
| v0.2.36 default | 31.11 | 23.36 | 25.12 | 64.92 | 3,554 | 2.67 / 5.17 / 2.71 |
| v0.2.36 CPU6 + pageable 0 | 19.23 | 66.87 | 3.35 | 38.64 | 7,256 | 0.34 / 0.01 / 0.00 |

Default 0.2.36 auto-allocated a 3.7 GiB pageable RAM tier (leaving ~3.5 GiB free); disabling only that tier left decode at 27.66 t/s and warm reads at 20.23 GiB. Forcing `NCX_CPU_EXPERTS=6` with `NCX_PAGEABLE_RAM_GIB=0` reached 66.87 t/s at 307K and passed 36/36 `free_slots` (`57.77 t/s`), but failed tool calling on agent repairs.

### Short repository repairs (65,536 context, high effort, seed 42, Mistral sampling)

| Run | Credit hidden / visible | Shuttle hidden / visible | Tools | Agent s | NVMe reads GiB | GPU Wh |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| v0.2.35 `nemo-high-2` | 18/18 · 3/3 | 16/16 · 3/3 | 6 + 6 | 183.16 | 33.73 | 9.69 |
| v0.2.36 default `nemo-236-high` | 18/18 · 3/3 (exit 1, 14-call cap) | 4/16 · 2/3 (no tool call) | 20 + 0 | 289.08 | 229.75 | 9.59 |
| v0.2.36 CPU6 + pageable 0 `nemo-236cpu-high` | 7/18 · 0/3 | 4/16 · 2/3 | 0 + 0 | 56.53 | 7.46 | 2.33 |
| 0.1.87 control, CPU6 + pageable 0 `nemo-236ctrl-high` | 7/18 · 0/3 | 4/16 · 2/3 | 0 + 0 | 43.14 | 5.13 | 2.33 |

Under the CPU-expert override both repairs produced direct text without tool calls, deterministically across repeats and under the matching 0.1.87 control/server.
