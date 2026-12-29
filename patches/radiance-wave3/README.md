# Radiance v2.13.0 Wave 1 to Wave 3 patches for RX 9070 XT (gfx1201)

This directory holds the self-contained patch series that upgrades stock Radiance `v2.13.0` (`fdf733d9`, right after `radiance-2.13.0-glimmer-turbo.patch` and `radiance-2.13.0-glimmer-rotkv.patch`) for one 16 GB AMD Radeon RX 9070 XT (`gfx1201`) with 32 GB of DDR5 RAM and a 6-core Ryzen 5 7600X CPU.

Both upstream prerequisite patches (`00a-pr-1561-autochunk-checkpoint-inside.patch` and `00b-pr-1685-dsa-score8-prefill.patch`) now ship directly in this folder, and the unnecessary dependency on closed PR `#1552` (CPU tail) has been removed. Both the combined path (`radiance-2.13.0-wave3-full.patch`) and the sequential modular path (`01` through `06`) apply cleanly with `git apply` and produce the exact same source tree byte-for-byte.

Every patch below passed CPU unit tests, GPU `r4d_selftest` numerical oracle tests, and end-to-end benchmarks with zero swap growth. Every optimization that lost speed or quality in an A/B test was reverted and documented at the bottom of this file.

## Credits and upstream authors

This stack builds directly on Radiance (`Apache-2.0`) and 19 community pull requests from `StillDeadcode/radiance` on Codeberg (Codeberg requires an account to browse or clone). Credit goes to every author below:

- `@StillDeadcode` and Radiance contributors: Radiance `v2.13.0` engine, `libr4d` RDNA4 backend, `museglimmer`, `mistrallarge5`, and the `v2.13.0` fix for issue `#1573`.
- `@ErikBAndersen`: PRs `#1561` (autochunk and `--checkpoint-inside`, rebased onto `v2.13.0` in `00a`; superseded upstream in `v2.14.0` by `--prefill-span` and PR `#1917`), `#1657` (windowed decode rows for Muse Glimmer sliding layers), `#1743` (`--kld-ref` sure-position overturn counts), `#1745` (Muse Glimmer 400+ tool-call HTTP 400 fix and 20x faster chat template rendering), `#1767` (Muse Glimmer tool-channel text fallback), `#1781` (Muse Glimmer cold-prefill checkpoints), `#1782` (NemoChonk one-pass top-2048 SDSA selection), `#1790` (Pixtral `pixtral_grid()` auto-resize so images larger than `mm-max-patches` shrink to fit instead of returning HTTP 400), and `#1552`/`#1785` (CPU tail experiments tested and kept off via `RADIANCE_CPU_TAIL=0`).
- `@meeow`: PRs `#1685` (`libr4d` score8 4x-reuse DSA decode, NT K-cache loads, and double-buffered 8-wave tiled prefill in `00b`) and `#1752` (divide global `demand_mean_` by active classes in `Mover::balance`).
- `@gostar`: PRs `#1796` (IQR activation scale prefetch and late single-buffer NT=4 prefetch), `#1798` (`kDmaBehindMax` raised from 2048 to 3584 to keep swap batches on the DMA queue), and `#1799` (port of TP4-Lab clamped SwiGLU fusion, paired chained `gemm_i8_kpar2_kernel`, and pack bounds guard), plus the `gostar77` Glimmer calibration dataset.
- `@rescbr`: PR `#1749` (`--vision-tower-placement disk`, which loads vision encoders from NVMe on demand and frees 1.65 GiB of idle RAM on Glimmer and 3.11 GiB on NemoChonk).
- `@xominous`: PR `#1566` (`mistrallarge5` DFlash-2 drafter support with `h128/gqa3` mixed-window NoPE attention).
- `@demilenos`: PR `#1675` (Muse Glimmer fused attention gating and rotated `o_proj` quantization).
- `@gregnetau`: PR `#1673` (`MADV_NOHUGEPAGE` on pinned host ranges to prevent `khugepaged` and KFD HMM stalls).
- `@Hermsi1337`: PR `#1730` (`bf16` sigmoid router read fix in expert prefetch).
- `@Sergey7210`: PR `#1751` (recycle prefill stager slots when a layer skips its last declared operation).
- `@Hero422`: PR `#1761` (fix the 240-VGPR register spill in `gemm_iq8r_tiled` inside `libr4d/r4d_gemm_8a8_prefill.h`).
- `@rexnode`: Issue `#1656` bug report on PrefixCache checkpoint aging versus chain-wide block recency.
- `@VolBog`: Issue `#1573` bug report on Qwen4 `high`-effort repetition loops.
- `TP4-Lab`: Original `i8a8` paired decode GEMM and clamped SwiGLU fusion work ported in PR `#1799`.
- `@KilluaHatake` (Abhishek Singh): Issue `#1` root-cause `gfx1201` disassembly and `volatile float*` fix in `block_sum` for ROCm 10.2 / AMD LLVM 24, plus catching the orphaned `tests/cputail_trellis_both_test.cpp` file (both fixed in this series).
- `@udf` (Samara): Issue `#2` report catching the missing PR `#1561` prerequisite patch for Wave 4 and recipes (fixed by adding `00a`).
- Quantizers and post-trainers: `nerkyor` (`Coder393-EfficientThink`), `chleba` (`Breadchonk v3.0`), `danielcherubini` (`NemoChonk-Nano-95B` Radiance quants), `dannybastos` (`Muse-Glimmer-1.5` Radiance quants), `rkcth` (`Qwen4-35B-A3B` Radiance quant), `spiritbuun`, and `mrv777`.

## Patch index

Apply `00a` and `00b`, then apply [`radiance-2.13.0-wave3-full.patch`](radiance-2.13.0-wave3-full.patch) for the complete verified Wave 3 build in one command, followed by `07-pr-1790-pixtral-resize.patch`. The numbered files (`01` through `06`) split the exact same work as `radiance-2.13.0-wave3-full.patch` by subsystem for code review and produce the exact same tree byte-for-byte.

| Patch file | Scope | Verification | Measured result on RX 9070 XT |
|---|---|---|---|
| [`00a-pr-1561-autochunk-checkpoint-inside.patch`](00a-pr-1561-autochunk-checkpoint-inside.patch) | Upstream PR `#1561` by `@ErikBAndersen` (rebased cleanly onto `v2.13.0`): host-tiered prefill autochunk and `--checkpoint-inside` | `config_test`, `sched_test`, `mistrallarge5_test`, live 65K turn-2 resume | Lifts NemoChonk 32K cold prefill from ~1,200 to ~4,000 t/s and hits 65,392 cached tokens in `0.701 s` on turn-2 resume |
| [`00b-pr-1685-dsa-score8-prefill.patch`](00b-pr-1685-dsa-score8-prefill.patch) | Upstream PR `#1685` by `@meeow`: `libr4d` score8 4x-reuse DSA decode, NT K-cache loads, double-buffered 8-wave tiled prefill | `sdsa_device_test` + `r4d_selftest` | Speeds up NemoChonk SDSA scoring and prefill on `gfx1201` |
| [`radiance-2.13.0-wave3-full.patch`](radiance-2.13.0-wave3-full.patch) | Complete Wave 1 to Wave 3 diff on top of `v2.13.0` + `turbo` + `rotkv` + `00a` + `00b` (byte-identical to `01` through `06`) | All CPU tests + GPU `r4d_selftest` + live 4-way hotswap | Glimmer 120K prefill `969 -> 2,125 t/s` (`2.19x`), `infra-code-v1` `100/100` in `67.0 s` (`393.9 t/s` peak), NemoChonk `512K` native `i6r` + disk Vision (`0` swap) |
| [`01-upstream-16-prs.patch`](01-upstream-16-prs.patch) | 16 Codeberg PRs (`#1657`, `#1673`, `#1675`, `#1730`, `#1743`, `#1745`, `#1749`, `#1751`, `#1752`, `#1761`, `#1767`, `#1781`, `#1782`, `#1796`, `#1798`, `#1799`) | Upstream tests + live PNG Vision + 43K resume test | 43K partial prefix resume `10.33 s -> 0.23 s` (`44.8x`), disk Vision frees `+1.65 GiB` (Glimmer) and `+3.11 GiB` (NemoChonk), `-144` unchained NemoChonk launches |
| [`02-fix-1656-prefix-cache-aging.patch`](02-fix-1656-prefix-cache-aging.patch) | Fix for issue `#1656` in `core/mem/prefix.cpp` and `tests/mem_test.cpp` | `mem_test`: 283 cases, 133,215 checks, 0 failures | Stops append-only coding sessions from losing active resume checkpoints while keeping tight-slot subagent eviction thresholds intact |
| [`03-nemo-sdsa-rotkv-i6r-i4r.patch`](03-nemo-sdsa-rotkv-i6r-i4r.patch) | Rotated `i6r` and `i4r` SDSA Core KV cache (`mqa_attn_sparse_h256_i4r/i6r`) for `mistrallarge5` | `r4d_selftest` 1-ULP exact, 0 VGPR spills, `qdiff=0 sdiff=0` on fused `q128`/`q256` | Unlocks `512K` native VRAM on NemoChonk (`2.40 GiB` `i6r`), beats `FP8` KLD (`0.00270` vs `0.00285`), `3/3` Fieldpost at `350K` and `500K` |
| [`04-glimmer-decode-fusions-ghq-m16.patch`](04-glimmer-decode-fusions-ghq-m16.patch) | Fused `postnorm_add_rmsnorm_had_quant_i8g` (with LLVM 24 `volatile float*` `block_sum` fix from issue `#1`), 6x fused `attn_*_ghq` kernels, and `iqr_m16_kernel` `NT=1` VGPR slimming + `XS` prefetch | 32/32 + 12/12 GPU `r4d_selftest` byte-identical on ROCm 7.x and 10.2, 0 VGPR spills | Cuts `258` kernel launches per pass (`-206` postnorm + `-52` GHQ), drops `infra-code-v1` wall time `86.0 s -> 67.0 s` (`-22%`) with bit-exact `14,759` tokens |
| [`05a-glimmer-prefill-fp8-store.patch`](05a-glimmer-prefill-fp8-store.patch) | Fused `qkv_norm_rope_kv_store_i4r/i6r`, 2x FP8 E4M3 WMMA prefill legs (`RADIANCE_I4R_PREFILL_FP8=1`), and `shape_probe_ok` arena lending | `r4d_selftest` byte-identical store + `0 / 7,201` `#1743` sure flips vs `bf16` KV | Closes `!(glob && rot_kv)` bypass and combines with `max-num-batched-tokens: 1024` for `2,125.4 t/s` 120K cold prefill and `1,474.5 t/s` 350K prefill |
| [`05b-glimmer-prefill-mall-28mb.patch`](05b-glimmer-prefill-mall-28mb.patch) | Opt-in MALL-resident 28 MB N-chunked `iqr_prefill_kernel` (`RADIANCE_IQR_PREFILL_MALL=1`) | `r4d_selftest --case gemm_iqr_tiled`: 12/12 shapes byte-identical | Shrinks Glimmer activation arena `598.6 -> 380.8 MiB` (`+220 MiB` VRAM returned to KV cache for full `786K` at `batch=1024`) |
| [`06-glimmer-quest-v21-core.patch`](06-glimmer-quest-v21-core.patch) | Quest V2.1 page-level sparse global attention on Glimmer's 13 NoPE layers + `v.pos`/`v.vcrd` arena lending | `r4d_selftest`: 6/6 `i4r` + 6/6 `i6r` green (64/128-tok bounds, `+8K` swap, 131K needles, distractor head) | Lifts `730K` decode from `81 to 94 t/s` to `132.1 t/s` (`+45%`) with `0 B` VRAM overhead (pinned mapped GTT) and `0` HSA exceptions |
| [`07-pr-1790-pixtral-resize.patch`](07-pr-1790-pixtral-resize.patch) | Upstream PR `#1790` by `@ErikBAndersen`: Pixtral `pixtral_grid()` auto-resize to fit `mm-max-patches` + refuse no-op pixel flags on Glimmer/Pixtral | `mistrallarge5_vision_test` (256 checks, 9 cases, 1 skipped) + `nemotron35_test` (29,261 checks, 31 cases), 0 failures | Fixes HTTP 400 on NemoChonk browser screenshots (`1280x800` shrinks to `1120x700` = `4,000` patches; `1568x1001` shrinks to `1092x700` = `3,900` patches) at `mm-max-patches: 4096` with `0 B` extra VRAM |

## Detailed breakdown of custom work

### 1. PrefixCache checkpoint aging fix (`02-fix-1656-prefix-cache-aging.patch`)

In stock Radiance `v2.13.0`, PrefixCache aged KV blocks by the whole chain's last-use timestamp (`used_ns`), but it aged state checkpoints per individual checkpoint object. In a growing multi-turn coding session, the active resume checkpoint near the end of the prompt aged out before earlier interior blocks, which forced redundant recomputation on the next turn.

This patch makes four changes in `core/mem/prefix.cpp`:

1. Stamps `used_ns` across the full chain on `lookup`, `insert`, and `take_over`.
2. Changes `PrefixCache::retain()` to protect the deepest committed tip of an active append-only session instead of only the root anchor.
3. Unifies `expire()` on chain-level `used_ns`.
4. Uses a scale-free, rung-weighted chain-age LRU in integer half-ticks (`2` for tips and resumed anchors, `3` for interior rungs) so interior rungs evict gently under pressure while tight-slot subagent eviction tests keep their original thresholds unmodified.

Verification: `mem_test` passed all 283 cases and 133,215 checks with 0 failures.

### 2. Rotated `i6r` and `i4r` SDSA Core KV cache for NemoChonk (`03-nemo-sdsa-rotkv-i6r-i4r.patch`)

NemoChonk-Nano 95B uses DeepSeek-style Sparse Attention (SDSA), which picks the top 2,048 tokens per layer from a 256-dim compressed core KV cache. Before this patch, `mistrallarge5` only stored that core KV cache in `FP8`, which capped native VRAM context at 320K tokens on 16 GB VRAM.

This patch ports Hadamard-rotated 6-bit (`i6r`) and 4-bit (`i4r`) KV storage and sparse decode kernels (`mqa_attn_sparse_h256_i4r` and `mqa_attn_sparse_h256_i6r`) to `libr4d` and wires them into `arch/mistrallarge5/mistrallarge5.cpp`:

- Both kernels compile with `0` VGPR spills on `gfx1201`.
- GPU `r4d_selftest` verifies 1-ULP BF16 parity against dense reference math and exact `qdiff=0`, `sdiff=0` on fused `q128` and `q256` paths.
- At `524,288` tokens (`512K`), `i6r` core KV fits completely in `2.40 GiB` of native VRAM (leaving `3,954+` expert slab slots plus idle KV lending) and delivers lower KL divergence than `FP8` (`0.002700` vs `0.002850` against `bf16` KV). See [KLD-AND-KV-ANALYSIS.md](../../KLD-AND-KV-ANALYSIS.md) for the full table.

### 3. Glimmer decode launch reduction and VGPR slimming (`04-glimmer-decode-fusions-ghq-m16.patch`)

A `RADIANCE_AQL_STAMP=5` roofline profile of Glimmer's 15-node DFlash-2 tree verify pass showed two main decode bottlenecks on RX 9070 XT: hundreds of small memory-bound elementwise launches between GEMMs, and high VGPR pressure (`102` to `144` VGPRs) in the `M <= 16` IQR trellis decode GEMM (`iqr_m16_kernel`).

This patch adds three byte-identical optimizations:

1. `postnorm_add_rmsnorm_had_quant_i8g`: fuses post-attention or post-FFN RMSNorm, residual add, next-block RMSNorm, Hadamard rotation, and INT8 group quantization into one kernel. This removes `206` kernel launches per forward pass and passed `32/32` GPU oracle cases with `res=0, q=0, s=0, y=0`.
2. Six fused `attn_decode_ghq` and `attn_tree_decode_ghq` kernels (`RADIANCE_GLIMMER_FUSE_GHQ=1`, covering `i4r`, `i6r`, `i8`, and sliding `gqa16w`): fuse attention output reduction, sigmoid gating, Hadamard rotation, and INT8 quantization for `o_proj` input directly in the attention epilogue. This removes another `52` kernel launches per forward pass and passed all `r4d_selftest` cases byte-identically.
3. `iqr_m16_kernel` `NT=1` register slimming and `XS` scale prefetch in `libr4d/r4d_gemm_iqr.hip`: trims VGPR count (`B=3`: `102 -> 87` and `142 -> 127`, `B=4`: `109 -> 94` and `144 -> 129`) with `0` spills to improve EU wave occupancy on RDNA4.

Combined result on `infra-code-v1` (`i6r`, greedy `T=0.0`, `effort=medium`): `100/100` with bit-exact `14,759` generated tokens, wall time cut from `86.0 s` to `67.0 s` (`-22%`), average decode `229.7 t/s`, and peak task decode `393.9 t/s` (`sql_billing_audit`).

### 4. Glimmer cold prefill and opt-in MALL N-chunking (`05a` and `05b`)

Two bottlenecks held Glimmer's 120K cold prefill down to `969 t/s`:

- `run-glimmer` capped `max-num-batched-tokens` at `64` (left over from an earlier 16.7 GiB quant before arena lending).
- `rotkv-2.13.patch` bypassed fused `qkv_norm_rope_kv_store` whenever a layer was both global and rotated (`!(glob && rot_kv)`), and prefill attention ran BF16 WMMA legs instead of FP8 E4M3 WMMA legs.

Patch `05a` implements byte-identical `qkv_norm_rope_kv_store_i4r` and `qkv_norm_rope_kv_store_i6r`, enables 2x FP8 E4M3 WMMA prefill legs (`O_QK8 | O_PV8`) under `RADIANCE_I4R_PREFILL_FP8=1`, and enables `shape_probe_ok=1` so the activation arena lends idle pages cleanly. Raising `max-num-batched-tokens` from `64` to `1024` lifted 120K cold prefill from `969 t/s` to `2,125.4 t/s` (`2.19x`) and 350K cold prefill from `1,041 t/s` to `1,474.5 t/s` (`+41.6%`), with `0 / 7,201` `#1743` sure-position overturns against `bf16` KV.

Patch `05b` adds dynamic 28 MB N-chunking (`RADIANCE_IQR_PREFILL_MALL=1`) to `iqr_prefill_kernel` in `libr4d/r4d_gemm_iqr_tiled.hip`, shrinking the `ffn_gate_up` dequant scratch buffer from `265.8 MB` to `27.3 MB` so it stays inside the RX 9070 XT's 64 MB Infinity Cache (MALL). It passed 12/12 `r4d_selftest` shapes byte-identically and shrank the Glimmer activation arena from `598.63 MiB` to `380.78 MiB` (`+220 MiB` VRAM returned to KV cache, restoring full `1.0x 786K` capacity at `batch=1024`). Because extra chunk launches and repeated `A` matrix reads cost `-7.1%` on 120K prefill (`1,974.5` vs `2,125.4 t/s`), `RADIANCE_IQR_PREFILL_MALL` defaults to `0` on `glimmer-1.5-30b` and `1` on `glimmer-1.5-30b-1m`.

### 5. Glimmer Quest V2.1 sparse global attention (`06-glimmer-quest-v21-core.patch`)

Glimmer has 13 global attention layers with no positional encoding (`NoPE`). Dense decoding past 400K tokens spends most of its step time streaming `1.87 GiB` of KV cache per pass.

Quest V2.1 (`libr4d/r4d_glimmer_quest.h`) adds incremental page-level top-k selection on those 13 global layers while keeping `+8K` prefix reuse and `q_len=16` masked DFlash-2 tree verify active:

- Stores signed `int8` `[min, max]` bounds per `64`-token or `128`-token page directly in the outlier-free Hadamard-rotated key basis (16x finer than 4-bit bounds, with zero inverse-FWHT cost during prep).
- Scores pages with a 1-warp-per-row kernel (`qv[4]`, low VGPR pressure) in the rotated basis at true softmax attention logit scale, with independent `sel[]`/`nsel[]` lists per KV head and an exact `k_pages` tie-cap so tied scores never overflow `topk`.
- Allocates all Quest metadata buffers in pinned mapped host memory (`hipHostMallocMapped`, `0 B` VRAM) so Quest never steals unbudgeted VRAM or causes `HSA exception: MemoryRegion::BlockAllocator::alloc failed.` at `gpu-headroom-mib: 96`.
- Fixes LLVM TBAA strict-aliasing undefined behavior in `quest_prep_body` (replacing raw pointer casts with `std::memcpy`) and adds `v.pos`/`v.vcrd` arena lending in `arch/museglimmer/rad_block_museglimmer_vision.h`.

Result: `730K` Fieldpost decode jumped from `81 to 94 t/s` to `132.1 t/s` (`+45%`) with `0` HSA exceptions and `+0.0 MiB` swap. Because exact dense attention (`RADIANCE_GLIMMER_QUEST_TOPK=0`) keeps `3/3` (`100%`) Fieldpost recall at `350K`, our `glimmer-1.5-30b` (`524K` `i6r`) profile disables Quest by default and our `glimmer-1.5-30b-1m` (`786K` `i4r`) profile enables Quest for `500K` to `786K` speed.

## How to apply and build

Start from a clean `StillDeadcode/radiance` `v2.13.0` (`fdf733d9`) checkout. Every patch below applies cleanly with `git apply` (no fuzz and no external PR downloads).

Combined path (recommended):

```sh
git apply /path/to/patches/radiance-2.13.0-glimmer-turbo.patch
git apply /path/to/patches/radiance-2.13.0-glimmer-rotkv.patch
git apply /path/to/patches/radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch
git apply /path/to/patches/radiance-wave3/00b-pr-1685-dsa-score8-prefill.patch
git apply /path/to/patches/radiance-wave3/radiance-2.13.0-wave3-full.patch
git apply /path/to/patches/radiance-wave3/07-pr-1790-pixtral-resize.patch
# Optional Wave 4 upgrade:
git apply /path/to/patches/radiance-wave4/radiance-2.13.0-wave4-delta.patch
```

Modular path (produces the exact same tree byte-for-byte as the combined path):

```sh
git apply /path/to/patches/radiance-2.13.0-glimmer-turbo.patch
git apply /path/to/patches/radiance-2.13.0-glimmer-rotkv.patch
git apply /path/to/patches/radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch
git apply /path/to/patches/radiance-wave3/00b-pr-1685-dsa-score8-prefill.patch
git apply /path/to/patches/radiance-wave3/01-upstream-16-prs.patch
git apply /path/to/patches/radiance-wave3/02-fix-1656-prefix-cache-aging.patch
git apply /path/to/patches/radiance-wave3/03-nemo-sdsa-rotkv-i6r-i4r.patch
git apply /path/to/patches/radiance-wave3/04-glimmer-decode-fusions-ghq-m16.patch
git apply /path/to/patches/radiance-wave3/05a-glimmer-prefill-fp8-store.patch
git apply /path/to/patches/radiance-wave3/05b-glimmer-prefill-mall-28mb.patch
git apply /path/to/patches/radiance-wave3/06-glimmer-quest-v21-core.patch
git apply /path/to/patches/radiance-wave3/07-pr-1790-pixtral-resize.patch
# Optional Wave 4 upgrade:
git apply /path/to/patches/radiance-wave4/radiance-2.13.0-wave4-delta.patch
```

Build commands:

```sh
# HIP Release build for RX 9070 XT (gfx1201) with Vision enabled:
CC=cc CXX=clang++-21 cmake -S . -B build-hip -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=ON \
  -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_BUILD_TESTS=OFF
ninja -C build-hip

# CPU unit-test build (0 GPU required):
CC=cc CXX=clang++-21 cmake -S . -B build-cpu -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=OFF \
  -DRAD_BUILD_TESTS=ON
ninja -C build-cpu mem_test museglimmer_test mistrallarge5_test mistrallarge5_vision_test mistrallarge5_moe_test mistrallarge5_sdsa_test rad_suite_core rad_suite_sched
ctest --test-dir build-cpu --output-on-failure -R "^(mem_test|museglimmer_test|mistrallarge5_test|mistrallarge5_vision_test|mistrallarge5_moe_test|mistrallarge5_sdsa_test|config_test|sched_test|fleet_guard_test|fleet_config_test)$"
```

If you change `abi/rad_op_schemas.h`, rebuild every kernel plugin (`ninja -C build-hip` with no subset target) so `libr4d`, `libref`, `libavx`, `libgeneric`, and architecture plugins stay ABI-aligned.

## License

Our original patches in this directory (`02`, `03`, `04`, `05a`, `05b`, and `06`, across all commits including `03840be`) are dual-licensed under `MIT-0 OR Apache-2.0` (see [`../../LICENSE`](../../LICENSE) and [`../../LICENSE-APACHE`](../../LICENSE-APACHE)). Upstream Radiance pull request patches (`00a`, `00b`, `01`, and `07`) remain under Radiance's `Apache-2.0` license. The combined patch (`radiance-2.13.0-wave3-full.patch`) and binaries built from it can be distributed under `Apache-2.0`. See the full provenance table in [`../README.md`](../README.md).

## Tested and rejected experiments

We tested five additional ideas during Wave 1 to Wave 3 and rejected or reverted each one because local measurements on RX 9070 XT did not beat the baseline:

1. Pre-mixer GPU SDMA expert prefetch on NemoChonk (`p2-nemo-xp`): moved router execution ahead of the mixer across all 28 shortcut MoE blocks to overlap PCIe expert DMA. Output hashes matched bit-for-bit (`e94070dc9b5bc902`), but host-sync stalls inside the mixer slowed decode by `-33%` (`58.3` vs `87.4 t/s` short, `40.5` vs `54.4 t/s` at 210K, saved in `nemo_w3_xp0.json` and `nemo_w3_xp1.json`). Reverted cleanly.
2. Quest V2 unrotated model-basis bounds and L2-normalized query scoring: inverse-rotating keys exposed large static outlier channels on punctuation and newlines, and normalizing every query head to unit norm amplified weak noise heads over retrieval heads. Multi-needle recall dropped from `2/3` and `3/3` down to `1/3` across `350K`, `500K`, and `730K`. Replaced by Quest V2.1 (rotated signed `int8` bounds and true logit-scale scoring).
3. `RADIANCE_IQR_PREFILL_MALL=1` as the global default: byte-identical and frees `+220 MiB` VRAM, but slows 120K cold prefill by `-7.1%` (`1,974.5` vs `2,125.4 t/s`). Kept opt-in (`=0` default, `=1` on `glimmer-1.5-30b-1m`).
4. TensorFold DFlash-2 (`922M` `i8`) on NemoChonk via `rad-convert --reuse`: scored `83.1 t/s` (`spec=3`), `58.3 t/s` (`spec=7`), and `46.5 t/s` (`spec=15`) against `95.4 t/s` with native MTP-3 because `+699 MiB` of draft KV evicted resident VRAM experts and widened PCIe MoE verify fanout. Kept MTP-3. (`tlwu 560M` DFlash-2 was rejected by `mistrallarge5` due to incompatible readout tap sublayer IDs.)
5. PR `#1785` + `(11, 11)` AVX-512 CPU tail on NemoChonk (`RADIANCE_CPU_TAIL=1`): measured `95.0 t/s` vs `95.4 t/s` GPU-only on 6-core Ryzen 5 7600X. Kept `RADIANCE_CPU_TAIL=0`.
