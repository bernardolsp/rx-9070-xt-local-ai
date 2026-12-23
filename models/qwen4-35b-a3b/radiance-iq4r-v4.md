# Qwen4-35B-A3B: Radiance 2.11.0 + IQ4R-V4 DFlash2

This is our preferred setup for long autonomous coding and long prompts on a 16 GB RX 9070 XT with 32 GB RAM.

## What Radiance is

Radiance (v2.11.0, on [Codeberg](https://codeberg.org/StillDeadcode/radiance)) is a standalone local inference engine, separate from llama.cpp and Strata. It provides Linux HIP kernels built for AMD RDNA4 (`gfx1201`) and Strix Halo GPUs, and it loads its own `.rad` model container instead of GGUF files.

We tested `rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4` (`qwen4-35b-a3b-iq4r-v4-df2.rad`, 43.49 GB), which bundles Qwen4-35B-A3B in IQ4R-V4 quantization with a DFlash2 speculative drafter (draft depth 3). Our configuration uses INT8 KV cache, tiered experts with a 12 GiB host RAM pool, a disk-backed n-gram table, 32 checkpoint slots, 4,096-token batches, and 256 MiB of GPU headroom.

## Decode switches on 2.11.0

[Issue #1481](https://codeberg.org/StillDeadcode/radiance/issues/1481) reports that Radiance 2.11.0 decodes about 12% slower on `gfx1201` than 2.10.0 because chained launches set barrier bits under hard-coded occupancy caps. Two environment switches from commit `c5cfc059` in [Erik Andersen's fork](https://codeberg.org/ErikBAndersen/radiance) remove the caps: `RADIANCE_AQL_CHAIN_ROOM=0` and `RADIANCE_I8_CHAIN_ALL=1`. We built 2.11.0 from the tag with that patch and measured it in ten sandboxed servers on this card, with greedy 256-token decodes on a code prompt and a prose prompt and two 16,384-token prefill slices per server:

| Build | Switches | Code decode t/s | Prose decode t/s | Prefill t/s | Code first token |
| --- | --- | ---: | ---: | ---: | ---: |
| stock 2.11.0 | none | 283.8 | 174.7 | 9,087 | 49.5 ms |
| patched, switches off | none | 283.7 | 174.5 | 9,062 | 49.5 ms |
| patched, `RADIANCE_AQL_CHAIN_ROOM=0` only | chain only | 297.0 | 183.2 | 9,047 | 48.6 ms |
| patched, both switches | both | 326.3 | 201.6 | 9,071 | 48.4 ms |

The pair gives +15.0% on code and +15.4% on prose decode with no prefill change. The patched build with switches off matches stock, greedy outputs were identical in every arm, and draft acceptance stayed at 81.3% on code and 34.7% on prose. Our service runs the patched build with both switches. A separate merged build with the [issue #1496](https://codeberg.org/StillDeadcode/radiance/issues/1496) tuning branch added 2.4% on code and 1.4% on prose over this build at a 2.6% prefill cost; we have not adopted it.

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

## Upgrade to Radiance `v2.13.0` (23 December 2026)

Upgrading from patched `v2.11.0` to stock [Radiance `v2.13.0`](https://codeberg.org/StillDeadcode/radiance) (`fdf733d9`, build guide in [`patches/README.md`](../../patches/README.md)) drops the old chain-room patch (`#1481`/`#1486` are native), fixes the `#1573` `r4d_attn_qsa_pair_i8` FP16 overflow/RTZ rounding bug that caused `high`-effort loops, and speeds up prose and long-context decode (`#1613` `moe_iqr_kernel`):

| Metric (`qwen4-35b-a3b-iq4r-v4-df2.rad`, 307K, RX 9070 XT) | `v2.11.0` (patched knobs) | `v2.13.0` | Delta |
|---|---:|---:|---|
| Load / Peak VRAM | `11.01 s` / `15,966 MiB` | **`9.61 s`** / `15,968 MiB` | **`-1.4 s` load** |
| Prose decode (`512` tok, greedy) | `154.9 t/s` (`38.1%` acc) | **`206.7 t/s`** (`44.4%` acc) | **`+33.4%`** |
| `26.4K` prompt decode (greedy) | `99.1 t/s` (`7,633` pp) | **`138.6 t/s`** (`7,299` pp) | **`+39.9%` decode** |
| `reasoning_effort: high` | Broken (`#1573` loop) | **`220.2 t/s`** (`63.3%` acc, clean) | **`#1573` fixed** |

*Config migration note:* `v2.13.0` removed `long-prefill-token-threshold` and `mixed-step-target-ms` from `server.yaml`.
