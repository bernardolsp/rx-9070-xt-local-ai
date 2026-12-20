# Qwen4-35B-A3B: Radiance 2.11.0 + IQ4R-V4 DFlash2

This is our preferred setup for long autonomous coding and long prompts on a 16 GB RX 9070 XT with 32 GB RAM.

## What Radiance is

Radiance (v2.11.0, on [Codeberg](https://codeberg.org/StillDeadcode/radiance)) is a standalone local inference engine, separate from llama.cpp and Strata. It provides Linux HIP kernels built for AMD RDNA4 (`gfx1201`) and Strix Halo GPUs, and it loads its own `.rad` model container instead of GGUF files.

We tested `rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4` (`qwen4-35b-a3b-iq4r-v4-df2.rad`, 43.49 GB), which bundles Qwen4-35B-A3B in IQ4R-V4 quantization with a DFlash2 speculative drafter (draft depth 3). Our configuration uses INT8 KV cache, tiered experts with a 12 GiB host RAM pool, a disk-backed n-gram table, 32 checkpoint slots, 4,096-token batches, and 256 MiB of GPU headroom.

## Full Openbot result

See [openbot-eval/README.md](../../openbot-eval/README.md).

- Score: 72.5/100 (tied #1 with Inkling 2 Mini on Nib).
- Wall time: 23m 42s (1,422.3 s), less than half of Qwen4 Vulkan (46m 10s) and 38% of Inkling (62m 16s).
- Speed: 103.0 wall tokens/s, 157.8 decode tokens/s (157.3 excluding first token), 51.03% draft acceptance.
- Output: 146,540 tokens across 447 requests, 1 summary (72.34 s), 0 HTTP errors, 8 tool errors.
- Energy and memory: 87.55 Wh GPU energy, 15,967 MiB peak VRAM.
- Checks: 30/30 closed-phone tests, owner desktop round trip, and management API passed. The full two-person scenario still failed because desktop and browser alerts leaked and pinned chats stayed visible.

## Cold long-context lookup

See [BENCHMARKS.md](../../BENCHMARKS.md#qwen4-on-radiance).

| Input tokens | Capacity | Prompt t/s | First token | Exact labels | Decode t/s |
|---:|---:|---:|---:|---:|---:|
| 36,864 | 65,536 | 8,874 | 4.16 s | 1/1 | — |
| 250,094 | 262,144 | 7,305 | 34.26 s | 2/3 | — |
| 300,078 | 307,200 | 6,902 | 43.51 s | 3/3 | — |
| 400,090 | 458,752 | 5,952 | 67.24 s | 2/3 | 83.5 (36 tokens) |

A follow-up at 400K reused 397,312 of 400,073 tokens, started responding in 0.88 s, and decoded at 163.1 tokens/s (stopped at the 512-token limit, ungraded).

All three long lookup answers wrapped JSON in Markdown fences, which broke strict JSON parsing. Always strip fences and back exact lookups with a search tool.
