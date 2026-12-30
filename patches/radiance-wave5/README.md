# Radiance Wave 5 patch summary

This patch applies cleanly on top of Radiance `v2.13.0` (`fdf733d9`) with `glimmer-turbo`, `glimmer-rotkv`, Wave 3 (`00a`, `00b`, `radiance-2.13.0-wave3-full.patch` or `01` through `06`, and `07-pr-1790-pixtral-resize.patch`), and Wave 4 (`radiance-2.13.0-wave4-delta.patch`). It combines ten upstream Codeberg pull requests that fix a single-GPU command-processor pipe collision (issue `#1901`), speed up `lm_head` scoring across all three active models, accelerate Glimmer sliding-window prefill, and add fast post-prefill expert slab adaptation on one 16 GB Radeon RX 9070 XT (`gfx1201`) with 32 GB of RAM.

## How to apply

From a clean `StillDeadcode/radiance` `v2.13.0` (`fdf733d9`) checkout:

```sh
git apply /path/to/patches/radiance-2.13.0-glimmer-turbo.patch
git apply /path/to/patches/radiance-2.13.0-glimmer-rotkv.patch
git apply /path/to/patches/radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch
git apply /path/to/patches/radiance-wave3/00b-pr-1685-dsa-score8-prefill.patch
git apply /path/to/patches/radiance-wave3/radiance-2.13.0-wave3-full.patch
git apply /path/to/patches/radiance-wave3/07-pr-1790-pixtral-resize.patch
git apply /path/to/patches/radiance-wave4/radiance-2.13.0-wave4-delta.patch
git apply /path/to/patches/radiance-wave5/radiance-2.13.0-wave5-delta.patch
```

The ROCm 10.2 / LLVM 24 `block_sum` fix from issue `#1` already lives in Wave 3 (`04-glimmer-decode-fusions-ghq-m16.patch` and `radiance-2.13.0-wave3-full.patch`), so Wave 5 does not touch `libr4d/r4d_fused_quant.hip`.

## Included upstream pull requests

The file [`radiance-2.13.0-wave5-delta.patch`](radiance-2.13.0-wave5-delta.patch) combines ten pull requests from `StillDeadcode/radiance` (`Apache-2.0`):

| PR | Author | Summary | Local RX 9070 XT measurement |
|---|---|---|---|
| `#1902` | `@Hermsi1337` | Opens the expert prefetch stream (`a_xp_stream_create`) on the opposite command-processor pipe from compute (fixes issue `#1901`) | `device_test` pipe-parity case passed. Together with `#1914`, `#1852`, and `#1868`, raised NemoChonk code decode from `73.6` to `92.4 tok/s` (`+25.5%`) and Qwen4 code decode from `140.6` to `202.2 tok/s` (`+43.8%`) |
| `#1914` | `@ErikBAndersen` | Counts only expert prefetch copies that arrived before their layer ran so prefetch pauses when PCIe cannot beat the GEMM | Exposed that only `54` of `11,159` copies (`0.5%`) landed in time on NemoChonk and `1.1%` to `2.0%` landed on Qwen4, triggering an immediate pause instead of stalling every ordered dispatch |
| `#1892` | `@ErikBAndersen` | Scores the full vocabulary with the drafter's 2-bit head first, then evaluates the `INT8` `lm_head` only on the top `1,024` candidates (`lm-head-scan: draft` by default) | `logits_refine_device_test` passed with `0` failures. Lifted decode by `+3.5%` to `+3.7%` on Glimmer, `+4.1%` to `+4.3%` on NemoChonk, and `+4.3%` to `+8.7%` on Qwen4 with bit-exact greedy hashes across all three models |
| `#1852` | `@ErikBAndersen` | Adds chained forms for `gemm_i8a8_relu2_had_i8g` and `moe_gemm_mxfp4a8`, plus earlier weight prefetch in `gemm_i8_kpar2_accum` | `r4d_selftest` cases `i8a8_pair_chain` and `mxfp4_chain` passed byte-for-byte |
| `#1847` | `@ErikBAndersen` | Adds `r4d_attn_prefill_h128_i8.hip` with 64-key double-buffered `i8` attention prefill for Glimmer's 39 sliding-window layers | `r4d_selftest` cases `attn_window_h128_gqa16_i8kv` and `attn_prefill_h128_gqa16_i8` passed. Lifted Glimmer `i6r` 32K cold prefill from `2,458.0` to `2,607.2 tok/s` (`+6.1%`) and +85K incremental prefill from `1,959.2` to `2,016.5 tok/s` (`+2.9%`) with bit-exact output |
| `#1900` | `@davetha` | Exposes `HeatEngine` decay via `heat-decay` and `--heat-decay` (default `0.985`, no behavior change when unset) | Setting `heat-decay: 0.90` in [`../recipes/breadchonk-37g-radiance-512k-i6r.yaml`](../recipes/breadchonk-37g-radiance-512k-i6r.yaml) raised post-32K NemoChonk decode from `81.9` to `89.6 tok/s` (`+9.4%` over `0.985`, `+36.2%` over Wave 4) and cut H2D expert traffic by `11.5%` |
| `#1859` | `@ErikBAndersen` | Keeps the first turn's `strftime_now()` date for the rest of a conversation so Glimmer chats stay in the prefix cache past midnight | `chat_test` passed |
| `#1866` | `@ErikBAndersen` | Enables single-card `prefetch_beside` weight reads on `qwen4exp_fp8` while a drafter is active | Included in the Qwen4 `+43.8%` code and `+3.4%` prose step before `#1892` |
| `#1868` | `@Hermsi1337` | Runs only the minimum adaptive draft rounds after a step that succeeded on a suffix lookup copy | `sched_test` passed |
| `#1881` | `@eniga` | Splits long AQL DMA copy lists across ring chunks and maps Glimmer's `bash.exec` tool name to `bash` in `chatparse` | `device_test` (`memcpy_list_longer_than_its_ring_is_handed_over_in_parts`) and `chatparse_test` passed |
| Local `core/lora` fix | Repo | Preserves dotted `target_modules` suffixes (`shared_experts.w2`, `ffn.ffn.w2`, `attention.wo`) in `core/engine_lora.cpp` and `core/lora/lora.cpp` so Mistral 5 Nano MoE adapters do not collide with routed `experts.*.w2` (`moe_gemm_q`) | `config_test` and `lora_test` (`2/2`) passed. Unlocks our `4.5 MB` rank-3 Breadchonk OpenUncensored PEFT LoRA (`100/100` `infra-code-v1` at `125.6 tok/s`, `0/6` refusals, `5.56 MiB` VRAM). See [../../LORA-GUIDE.md](../../LORA-GUIDE.md) |

## Why Wave 4 suffered from issue `#1901`

Wave 3 included PR `#1730`, which fixed `xprefetch` reading BF16 router weights so expert prefetch started matching real routing decisions. Wave 4 then added PR `#1807`, which routes normal compute streams (`high_priority = 0`) to CP pipe `0` and high-priority streams to CP pipe `1`. Because `a_xp_stream_create` requested a normal stream, the active prefetch stream landed on the exact same CP pipe as compute while the second CP pipe stayed idle. That added roughly `10` microseconds to every ordered dispatch (`4` to `5` milliseconds per step). On our Wave 4 baseline, NemoChonk planned `35,733` copies, dropped `18,271` behind a slow queue, and logged `0` rests because it counted routed experts without checking if the DMA copy arrived. PR `#1902` and PR `#1914` remove that stall completely.

## Measured RX 9070 XT A/B results

Every run used one 16 GB RX 9070 XT (`gfx1201`), 32 GB of DDR5 RAM, and a 6-core Ryzen 5 7600X CPU with `0.0 MiB` swap growth across all 14 sequential arms and across a live 5-hop `llama-swap` hotswap sweep.

### NemoChonk-Nano 95B (`Breadchonk v5.0 37G`, `512K i6r` KV + disk Vision, `T=0.0`)

| Arm | Code `512` (t/s) | Prose `512` (t/s) | 32K prefill (t/s) | Post-32K decode (t/s) | 32K follow-up (t/s) | Peak VRAM | Swap delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave 4 baseline (`#1901` active) | 73.60 | 76.92 | 4,012.5 | 65.76 | 81.42 | 16,138.7 MiB | 0.0 MiB |
| Wave 5 `#1902` + `#1914` + `#1852` + `#1868` (`lm-head-scan: full`) | 92.35 | 94.21 | 4,008.8 | 79.46 | 96.42 | 16,139.1 MiB | 0.0 MiB |
| Wave 5 plus `#1892` (`lm-head-scan: draft`, `heat-decay: 0.985`) | 96.12 | 98.27 | 3,993.3 | 81.87 | 99.79 | 16,138.1 MiB | 0.0 MiB |
| Wave 5 plus `#1892` and `heat-decay: 0.90` (promoted) | 96.72 | 97.75 | 4,074.3 | 89.56 | 101.54 | 16,138.0 MiB | 0.0 MiB |
| Wave 5 plus `#1892` and `heat-decay: 0.85` | 93.86 | 99.15 | 4,092.0 | 89.67 | 100.60 | 16,138.0 MiB | 0.0 MiB |

On the live `llama-swap` endpoint running `infra-code-v1` at `high` reasoning effort (`32K` max tokens, `T=1.0`), promoted Wave 5 scored `99/100` (`50/50` coding, `49/50` infrastructure) in `110.1 s` at `132.2 tok/s` average decode, `154.9 tok/s` peak, and `127.3` wall `tok/s` (up from `100.5` decode, `119.9` peak, and `92.4` wall `tok/s` on Wave 4, a `+31.5%` decode and `+37.8%` wall gain).

### Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `524K i6r`) and Qwen4-35B-A3B (`307K i8`, `T=0.0`)

Every prompt produced byte-identical greedy hashes between Wave 4 and Wave 5 on both models.

| Model and arm | Code `512` (t/s) | Prose `512` (t/s) | 32K prefill (t/s) | +85K prefill (t/s) | Post-32K / 122K decode (t/s) | Peak VRAM | Swap delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Glimmer Wave 4 baseline | 117.25 | 121.58 | 2,458.0 | 1,959.2 | 208.5 / 212.0 | 16,103.0 MiB | 0.0 MiB |
| Glimmer Wave 5 (`#1847`, `lm-head-scan: full`) | 115.55 | 119.99 | 2,607.2 | 2,016.5 | 206.5 / 210.8 | 16,098.7 MiB | 0.0 MiB |
| Glimmer Wave 5 (`#1847` + `#1892`, promoted) | 121.38 | 126.05 | 2,602.1 | 2,014.9 | 216.0 / 218.9 | 16,097.6 MiB | 0.0 MiB |
| Qwen4 Wave 4 baseline | 140.58 | 161.51 | - | - | - | 15,966.4 MiB | 0.0 MiB |
| Qwen4 Wave 5 (`#1902` + `#1914` + `#1866`, `lm-head-scan: full`) | 202.20 | 167.00 | - | - | - | 15,966.7 MiB | 0.0 MiB |
| Qwen4 Wave 5 (`+#1892`, promoted) | 210.96 | 181.52 | - | - | - | 15,963.6 MiB | 0.0 MiB |

## Tested and rejected on 16 GB VRAM

We ported and tested PR `#1885` (`@Hermsi1337`, running NemoChonk routed experts on lane `0` beside the mixer and shared expert on lane `1` on one GPU) and reverted it from Wave 5. Declaring the separate `branch_routed` buffer and marking mixer buffers concurrent across `max_tok` pushed the activation arena past `1/8` of our 16 GB card, which forced Radiance to shrink the prefill chunk from `3,072` to `2,048` tokens and cut 32K prefill speed by `26.8%` (`4,008.8` down to `2,934.8 tok/s`). Decode also ran `0.4%` to `1.8%` slower than the single-lane Wave 5 build (`91.98` vs `92.35 tok/s` code, `94.69` vs `96.42 tok/s` follow-up) because a 16 GB card with 37 GiB weights is bound by PCIe expert transfers rather than mixer latency.

## License

`radiance-2.13.0-wave5-delta.patch` rebases ten upstream `StillDeadcode/radiance` pull requests (`#1847`, `#1852`, `#1859`, `#1866`, `#1868`, `#1881`, `#1892`, `#1900`, `#1902`, `#1914`) onto our `v2.13.0` Wave 4 tree. Upstream Radiance pull requests remain under `Apache-2.0`, and our rebase glue is dual-licensed under `MIT-0 OR Apache-2.0`. Distribute the combined patch and binaries built from it under `Apache-2.0` while keeping upstream notices and credits. See [`../../LICENSE`](../../LICENSE), [`../../LICENSE-APACHE`](../../LICENSE-APACHE), and [`../README.md`](../README.md).
