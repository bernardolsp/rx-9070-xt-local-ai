# Strata 0.2.35 and NemoChonk Nano 95B · 19 December 2026

**Compact ran on this 9070 XT with an 8,192-token context for short benchmarks and a 65,536-token allocation for oh-my-pi.** The [release](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) lists AMD Linux packages for RX 6000 and RX 7000. Its Windows HIP package includes gfx1201. On Linux this card needs a source build. The existing Qwen4 `strata` executable serves a different architecture. [HIP CMake](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/hip/CMakeLists.txt) defines two binaries for NemoChonk, and the [NCX device table](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_arch.hpp) explicitly recognizes gfx1201 as RDNA4. The NCX version string says CUDA even in the HIP build. Check the runtime device log.

| [Published packs](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/tree/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36) | File size | Bits per routed expert weight | Recommended VRAM + RAM | Golden-36 top-1 / mean KL |
| --- | ---: | ---: | --- | ---: |
| Compact | 35.53 GiB | 2.92 | 12 + 32 GB | 94.58% / 0.0418 |
| Ultra | 47.22 GiB | 4.02 | 16 + 48 GB | 98.25% / 0.0097 |

Ultra exceeds this machine’s usable RAM plus VRAM before cache and scratch space. It can read missing experts from NVMe, which can dominate latency. Compact leaves a plausible short-context budget. The [pack card](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/blob/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36/README.md) suggests 32K–65K on cards this size. The [NCX runtime](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_main.cu) budgets 10,240 bytes/token for eight BF16 attention layers including their index keys. At 307,200 and 512,000 tokens, that alone costs 2.93 and 4.88 GiB. The [Control estimate](https://github.com/Niko1221/Strata/blob/v0.2.35/terminal/strata_control/nemochonk_family.py) assumes FP8.

**Quality caveat.** Golden-36 measures whether the most likely token matches the original model at 5,760 fixed positions. The separate release test on a Windows R9700 32 GB reports 91.95% for Compact on ten prompts, with no Ultra quality value. Its greedy decode results are 78.4 → 90.5 tokens/s for Compact and 64.0 → 76.9 for Ultra with DMTP-5. These figures cannot predict this Linux machine’s throughput or [Artificial Analysis scores](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5-1), which combine task evaluations. Check exact tool arguments at depth.

## What ran on Ubuntu

The build script uses the release's exact source commit 1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2, Ubuntu ROCm 7.1 user-space packages, Clang 21, CMake and Ninja. The first link selected GCC 16 headers with unresolved atomic wait symbols. Selecting the GCC 15 install directory consistently for the C++ and HIP targets fixed the link. Compiler and component versions · binary hashes

The unmodified unit suite timed out twice, at 30 and 160 seconds, immediately after the tiled attention cases. The next test waits on a GPU peer signal. The [timer implementation](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/nc_kernels.cu#L4972) returns zero on AMD, leaving a large loop limit in effect. A separate test executable omitted that peer test. The remaining checks passed with the engine's own elastic VMM test also skipped as unsupported. The production engine source stayed unchanged.

The separate GGUF loader refused the Unsloth UD-IQ2_XXS file on tensor type 23. Its [type map](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/nc_gguf.hpp#L49) has no IQ types. Keep the original GGUF for llama.cpp. The native pack already quantizes the 95B model for consumers and takes the separate NCX path. Cutting arbitrary layers or bytes would invalidate its architecture or offsets.

### Local speed and correctness

The fixed run read 4,096 prompt tokens at 456.3 tokens/s and generated 128 tokens at 48.95 tokens/s. In a separate paired greedy run, DMTP-5 increased aggregate generation from 39.6 to 60.2 tokens/s. The two paths produced identical tokens on all four prompts. Code and prose each reached the 128-token limit.

Using Mistral sampling without drafting, both low-effort questions passed. The high-effort `free_slots` repair passed **36/36** isolated cases. It took 1.34 s to process the prompt and 29.51 s to generate 1,404 tokens at 47.57 tokens/s. The full process took 53.61 s including model load and the two short checks. Peak GPU power was 201 W. This checks one function through the engine’s text protocol. The separate oh-my-pi tests below use the OpenAI-compatible server and real repository tools.

**Keep NCX experimental.** The benchmark, chat, DMTP-5 and sampled logs all end with a HIP `SharedSignalPool` resource leak warning. The four runs exited successfully. A useful next change would be to trace HIP signal allocation and release across repeated requests before leaving a server running. These short jobs cannot establish whether usage grows over time.

## oh-my-pi on Strata

The launcher starts Strata's bundled OpenAI server with the local HIP binary, hash-checked input tokenizer, native Tekken v15 tool format and Compact weights. The server holds one 65,536-token context. The same relay and grader submit the two stock tasks in order. A fresh server starts for each pair, allowing prefix reuse between tasks. The model sees the same prompts, tools and fixtures as the other candidates. The hidden cases stay outside the agent process.

**Sampling.** Each call requests at most 16,384 new tokens, temperature 1, top P 1, min P 0.005, top K off and seed 42, with no penalties or speculation. Both the low and high effort protocol checks verified the rendered setting, the engine's generation command and streaming tool argument types. This CPU-only check uses Strata's test fixture. All scores in the [repository table](BENCHMARKS.md#oh-my-pi-repository-tasks) came from live inference. The native engine defaults to top P 1 and top K 0, so those neutral options are absent from its command header.

**Initial high-effort control.** The invoice and shuttle sessions both passed. Strata's automatic placement selected 24.56 GiB for host experts. Its default answer reserve limited reasoning to 12,288 tokens per response. The longest response used 3,042 total tokens, well below that threshold. The pair took 215.54 seconds, generated 8,096 tokens, including 6,535 reasoning tokens, and used 10.11 Wh of GPU energy. During the invoice job, live checks showed about 2.9 GiB of swap in use and swap-in activity. The last invoice response slowed to 21.1 tokens/s. These observations motivated the 20 GiB limit in the launcher.

The current launcher sets `answer_room=false` and `reasoning_budget_tokens=0` to match the shared output allowance of the other agents. The [I/O table](BENCHMARKS.md#strata-repository-timing-and-memory) reports total swap traffic and physical drive reads during each job. The 20 GiB and automatic controls differ in both RAM policy and answer reserve. These small runs cannot isolate a causal speedup.

**Matched results.** Both runs passed all 40 visible and hidden cases, with no failed tools or capped responses. The two repository tasks are too small to establish a quality lead. The high-effort run decoded slightly faster but generated 3,185 more tokens.

| Effort | Invoice | Shuttle | Output | Reasoning | Decode t/s | Agent time | GPU Wh | NVMe reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 54.09 s | 80.19 s | 4,107 | 2,606 | 45.0 | 134.28 s | 6.30 | 46.22 GiB |
| High | 71.57 s | 111.59 s | 7,292 | 5,991 | 46.7 | 183.16 s | 9.69 | 33.73 GiB |

The high run had at least 6,273 MiB available throughout and just 0.24 MiB of swap writes. The low run had at least 7,344 MiB available but recorded about 805 MiB of swap writes, concentrated in the first task. A 20 GiB expert budget gives other programs more room. It cannot rule out paging. The original 8,192-context tests below used different inputs and automatic placement.

## When to use the SSD tier

[NCX](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_main.cu#L1616) uses GPU expert slots, a pinned RAM buffer and a [memory-mapped pack](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_pack.cpp#L286). The OS page cache may satisfy a file-backed lookup without a physical drive read. The engine's fixed run reported 3,399 hot expert slots, 23.94 GiB pinned, 624 mapped fetches during generation, 14.28 GiB fetched across tiers and an 80.4% GPU hit fraction. The process reported 14.63 GiB GPU allocation and 24.35 GiB resident host memory.

The pack lives on the local NVMe drive. The monitor sampled Linux process read bytes and drive sectors every 250 ms during the sampled run. The first sample with generated output already had seven tokens. The later interval includes the next two prefills. Drive totals include all processes.

| Observed interval | Elapsed | NCX process reads | Whole NVMe reads |
| --- | ---: | ---: | ---: |
| Monitoring start through first observed output | 14.77 s | 30.44 GiB | 30.44 GiB |
| First observed output through completion of all three requests | 35.80 s | 4.35 GiB | 4.35 GiB |

The drive averaged **124.5 MiB/s** over the second interval. The process and drive counters differed by less than 5 MiB. This confirms disk reads continued during inference. The sampled run pinned 23.91 GiB, left at least 3,604 MiB available and showed zero increase in swap use. The earlier fixed benchmark briefly used 941 MiB more swap.

**Use the 20 GiB expert limit for agent sessions.** The short benchmark harness defaults to automatic placement with a 4 GiB reserve. To reproduce the agent's RAM policy there, add `--ram 20`. This sets `--ram-gib 20` on NCX and frees roughly 4 GiB for other work at the cost of potentially more disk reads. Watch available RAM and the `si` and `so` columns of `vmstat 1` while using the model. The SSD tier is automatic and separate from OS swap. It helps fit the model but cannot guarantee fast access to every expert or accurate long-context recall.
