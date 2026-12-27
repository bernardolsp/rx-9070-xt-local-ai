# RDNA4 (gfx1201) kernel patches and recipes

This directory contains the source patches and configuration files used to run Muse Glimmer 1.5 30B, NemoChonk-Nano 95B, and Qwen4-35B-A3B on one 16 GB Radeon RX 9070 XT (`gfx1201`) with 32 GB of system RAM and zero swap growth.

Every patch below has a measured baseline and a measured patched run on the same hardware.

## Ready-to-use recipes

| File | Engine and model | Context and limits |
|---|---|---|
| [`recipes/glimmer-radiance-655k-i6r.yaml`](recipes/glimmer-radiance-655k-i6r.yaml) | Radiance v2.13.0, Muse Glimmer 1.5 30B (`i8head`) | 624K text-only (548K with RAM vision), 6-bit rotated KV (`i6r`), 3 parallel slots |
| [`recipes/glimmer-radiance-976k-i4r.yaml`](recipes/glimmer-radiance-976k-i4r.yaml) | Radiance v2.13.0, Muse Glimmer 1.5 30B (`i8head`) | 925K text-only (812K with RAM vision), 4-bit rotated KV (`i4r`), 3 parallel slots |
| [`recipes/breadchonk-37g-radiance-512k-i6r.yaml`](recipes/breadchonk-37g-radiance-512k-i6r.yaml) | Radiance v2.13.0 + Wave 3, NemoChonk-Nano 95B (`Breadchonk v3.0 37G`) | 512K native VRAM rotated `i6r` KV (lower KLD than `FP8`) + `#1749` disk Pixtral Vision (`0 B` VRAM, `0 B` idle RAM), `host-pool-mib: 21504`, 0 MiB swap |
| [`recipes/breadchonk-37g-radiance-320k-fp8.yaml`](recipes/breadchonk-37g-radiance-320k-fp8.yaml) | Radiance v2.13.0 baseline, NemoChonk-Nano 95B (`Breadchonk v3.0 37G`) | 320K text-only (`mm-max-patches: 0`), full FP8 KV, 1 slot, `16/28` `down` `u3`/`u4`, 0 MiB swap |
| [`recipes/nemochonk-radiance-384k-fp8.yaml`](recipes/nemochonk-radiance-384k-fp8.yaml) | Radiance v2.13.0, NemoChonk-Nano 95B (`IQ2R-XL`) | 384K text-only (320K with RAM vision), full FP8 KV, 1 slot (up to 768K with `kv-streaming: on`) |
| [`custom-quants/README.md`](custom-quants/README.md) | Custom `.rad` build guide, recipes, and `rad-convert-speedups.patch` | Reproduce our Hessian-calibrated `Coder393` Glimmer (`~$8` MI300X) and `$0` CPU-assembled `Breadchonk 37G` NemoChonk |
| [`recipes/qwen4-radiance-307k.yaml`](recipes/qwen4-radiance-307k.yaml) | Radiance v2.13.0, Qwen4-35B-A3B (`IQ4R-V4`) | 307K all-VRAM `INT8` KV, 12 GiB host experts, 3 parallel slots |
| [`recipes/Containerfile.glimmer-qattn`](recipes/Containerfile.glimmer-qattn) | ExLlamaV3 (`exl3-rdna4`), Muse Glimmer 1.5 30B | Applies the four Glimmer `gfx1201` EXL3 patches |
| [`recipes/Containerfile.nemo-next`](recipes/Containerfile.nemo-next) | ExLlamaV3 (`exl3-rdna4`), NemoChonk-Nano 95B | Builds `exl3-nemo-next.patch` with `setup/build_exllamav3.sh` |
| [`recipes/llama-swap.example.yaml`](recipes/llama-swap.example.yaml) | `llama-swap` v286 | Switches between all configured models on one GPU |

## 1. Radiance v2.13.0 patches (active daily stack)

These two patches apply on top of [Radiance v2.13.0](https://codeberg.org/StillDeadcode/radiance) (`fdf733d9`). They run Muse Glimmer 1.5 30B, NemoChonk-Nano 95B, and Qwen4-35B-A3B from one binary.

> **Access note:** the Radiance repository on Codeberg now requires a Codeberg login. Anonymous page views and `git clone` requests return `404`, and the clone below prompts for credentials. Sign in to Codeberg, or configure a Codeberg personal access token for Git, before you run it. If you cannot sign in, the public fork [`Escaping-the-permenant-underclass/radiance`](https://codeberg.org/Escaping-the-permenant-underclass/radiance) still carries `v2.11.0` and older tags; `v2.13.0` stays in the login-only repository.

1. [`radiance-2.13.0-glimmer-turbo.patch`](radiance-2.13.0-glimmer-turbo.patch) adds two features that were not in upstream `v2.13.0`. First, `RADIANCE_GLIMMER_SELECTOR_GTT=1` moves 206.9 MiB of BF16 selector codebook tables for Glimmer from VRAM to pinned host RAM with byte-exact output. Second, `GLIMMER_RAD_TREE=1` runs a 15-node masked DFlash-2 speculative draft tree (`1 + 10 + 4` nodes, `10` active depth-1 candidates) instead of a linear chain. The patch also relaxes the text-only check in `glimmer_selector.h` so `vision-tower-placement: ram` works on Glimmer.
2. [`radiance-2.13.0-glimmer-rotkv.patch`](radiance-2.13.0-glimmer-rotkv.patch) adds `head_dim=128`, `gqa=16` Hadamard-rotated KV cache kernels (`i6r` at 4.98 KiB per token and `i4r` at 3.35 KiB per token) for the 13 global attention layers in Glimmer while keeping all 39 sliding-window layers at exact `INT8`. All rotated kernels compile with zero register spills on `gfx1201` and support 3 parallel sequences (`max-num-seqs: 3`).

3. [`radiance-wave3/README.md`](radiance-wave3/README.md) (`radiance-2.13.0-wave3-full.patch` plus modular patches `01` through `07`) adds 17 upstream Codeberg PRs (`#1657`, `#1673`, `#1675`, `#1730`, `#1743`, `#1745`, `#1749`, `#1751`, `#1752`, `#1761`, `#1767`, `#1781`, `#1782`, `#1790`, `#1796`, `#1798`, `#1799`), the `#1656` PrefixCache checkpoint-aging fix, NemoChonk `i6r`/`i4r` SDSA Core KV (`512K` native VRAM), Glimmer decode fusions (`-258` launches/pass) and `iqr_m16` VGPR slimming, Glimmer `2.19x` faster 120K cold prefill (`2,125 t/s`) + opt-in `MALL=1` (`+220 MiB` VRAM), and Quest V2.1 sparse global attention on pinned GTT (`132.1 t/s` at `730K`, `0 B` VRAM). See [KLD-AND-KV-ANALYSIS.md](../KLD-AND-KV-ANALYSIS.md) for the full 4-domain KLD and PR `#1743` verification.

4. [`radiance-wave4/README.md`](radiance-wave4/README.md) ([`radiance-2.13.0-wave4-delta.patch`](radiance-wave4/radiance-2.13.0-wave4-delta.patch)) applies on top of Wave 3 and adds six upstream PRs (`#1804` replacing `#1745`, `#1821` thinking-off fix on Glimmer, `#1783` exact `max_tokens` stop reason, `#1823` `--reply-snapshot on`, `#1699` `drafter` plugin option, and `#1807` `gfx1201` dual-lane CP-pipe separation). Enabling `reply-snapshot: on` with `prefix-cache-mib: 1024` and `prefix-resume: nearest` cuts multi-turn re-prefill tokens by `89.9%` on `i6r` (`2.79x` faster follow-up time to first token) and `96.0%` on `i4r` with `0.0 MiB` swap growth.

Do not enable `RADIANCE_CPU_TAIL=1` on a 6-core CPU for 2-bit NemoChonk experts because PCIe streaming to the GPU ran 14% faster in our tests.

### How to build Radiance v2.13.0 on Ubuntu 26.04 with ROCm 7.x

If you want RAM-resident vision (`0 B` VRAM) for Glimmer and NemoChonk, install the FFmpeg development headers before you run CMake (`sudo apt install libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`) and pass `-DRAD_WITH_FFMPEG=ON`.

1. Clone Radiance `v2.13.0` and apply both patches. Use a logged-in Codeberg session or configured Git credentials; anonymous access returns `404`.

```sh
git clone --depth 1 --branch v2.13.0 https://codeberg.org/StillDeadcode/radiance.git radiance-2.13.0-src
cd radiance-2.13.0-src
patch --batch -p1 < /path/to/patches/radiance-2.13.0-glimmer-turbo.patch
patch --batch -p1 < /path/to/patches/radiance-2.13.0-glimmer-rotkv.patch
```

2. Configure and compile the binary for `gfx1201`.

```sh
CC=/usr/bin/cc CXX=/usr/bin/clang++-21 cmake -S . -B ../radiance-2.13.0-build -G Ninja \
  -DRAD_WITH_HIP=ON \
  -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_WITH_FFMPEG=ON \
  -DRAD_BUILD_TESTS=OFF
ninja -C ../radiance-2.13.0-build radiance libr4d
```

3. Set `ROCR_VISIBLE_DEVICES=0` at launch so ROCm ignores the integrated GPU on Ryzen CPUs.

Migration note for existing `v2.11.0` configurations: `v2.13.0` removed `long-prefill-token-threshold` and `mixed-step-target-ms` from the server YAML file, and it enabled AQL chaining by default.

## 2. ExLlamaV3 patches (fallback stack)

These patches apply on top of ExLlamaV3 `v1.7.5` (`603c31c4`) and [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes) (`b057b79`). Keep the Glimmer container (`Containerfile.glimmer-qattn`) separate from the NemoChonk container (`Containerfile.nemo-next`). Do not run `pip install --no-build-isolation -e .` inside an existing NemoChonk container because it breaks the `sparse_draft_head` ABI and causes a startup crash inside `libamdhip64.so`.

| Patch file | Upstream source | Measured effect on RX 9070 XT |
|---|---|---|
| [`exl3-pr836-gfx12.patch`](exl3-pr836-gfx12.patch) | Port of [`@lazm0` PR `#836`](https://github.com/turboderp-org/exllamav3/pull/836) to `gfx1201` + `q_len=16` | +2.8% short decode and +11.9% decode at 244K on Glimmer (`128/128` parity checks passed, set `EXL3_ROCM_HIP_QATTN=0` to disable) |
| [`exl3-tree16-gfx12.patch`](exl3-tree16-gfx12.patch) | Port of [`@dev-gvs` PR `#821`](https://github.com/turboderp-org/exllamav3/pull/821) | +21% to +35% short decode and +21% to +42% decode at 244K with `EXL3_DFLASH2_TREE=16` |
| [`exl3-rope-asymkv-gfx12.patch`](exl3-rope-asymkv-gfx12.patch) | Local RDNA4 patch | Adds `EXL3_ROPE_FP64=1` (cuts RoPE phase error at 500K by 3,000x) and asymmetric `(6,3)` / `(8,4)` WMMA KV kernels (`28/28` parity checks at `0.000000` max error) |
| [`exl3-glimmer-512k.patch`](exl3-glimmer-512k.patch) | Local RDNA4 patch | Adds `EXL3_DFLASH_TAP_SLICE=256` and `EXL3_DFLASH2_PIN_CONV=1` so 512K Glimmer EXL3 fits in 16 GB VRAM |
| [`exl3-nemo-next.patch`](exl3-nemo-next.patch) | Combines [`@LINCOLN-LCL` PR `#837`](https://github.com/turboderp-org/exllamav3/pull/837) and [`@Scorpoon` PRs `#791`](https://github.com/turboderp-org/exllamav3/pull/791), [`#816`](https://github.com/turboderp-org/exllamav3/pull/816), [`#813`](https://github.com/turboderp-org/exllamav3/pull/813) | Cuts warm 245K NemoChonk latency by 32% (`2.57 s` to `1.75 s`) and raises 245K prefill by 9.8% |
| [`exl3-pr755-rocm-moe-fold.patch`](exl3-pr755-rocm-moe-fold.patch) | Rebase of [`@Scorpoon` PR `#755`](https://github.com/turboderp-org/exllamav3/pull/755) onto [`parth-thakre/rdna4-lab`](https://github.com/parth-thakre/rdna4-lab) (`2ebd5193` + 45 commits) | With `EXL3_GEMV_MR_FUSE_IN=1`, `EXL3_MOE_DEC_FUSE_IN=1`, `EXL3_ROCM_MOE_SH_FOLD=1`, `CHUNK=12288`, `EXL3_MOE_EXPERT_CACHE=1`, `EXL3_VISION_STREAM=auto`, and `reasoning_budget_tokens: 6144`: raises NemoChonk code decode by `5.9%` (`107.7` to `114.1 tok/s`), lowers peak VRAM by `141 MiB`, reaches `4,102` to `4,384 tok/s` real-corpus prefill (`2.24x` over v1.7.5), and scores `100/100` on `infra-code-v1` in `174.7 s` (`131.5` avg / `158.9` peak tok/s, `0.0 MiB` swap) |
| [`exl3-pr794-rocm-recon-nt.patch`](exl3-pr794-rocm-recon-nt.patch), [`exl3-pr798-rocm-routing-f32.patch`](exl3-pr798-rocm-routing-f32.patch), [`exl3-pr788-moe-cpu-split-per-layer.patch`](exl3-pr788-moe-cpu-split-per-layer.patch) | Rebase of [`@Scorpoon` PRs `#794`](https://github.com/turboderp-org/exllamav3/pull/794) and [`#798`](https://github.com/turboderp-org/exllamav3/pull/798) plus [`@7reus` PR `#788`](https://github.com/turboderp-org/exllamav3/pull/788) on top of PR `#755` | With `EXL3_ROCM_RECON_NT=1`, `EXL3_ROCM_ROUTING_F32=1`, and `EXL3_MOE_CPU_SPLIT_AUTO=freq` on NemoChonk `SC2.60bpw`: raises code decode another `7.4%` (`117.5` to `126.2 tok/s`), prose by `3.0%` (`114.8` to `118.3 tok/s`), 128K prefill by `3.6%` (`3,859` to `3,997 tok/s`), lowers peak VRAM by `85 MiB`, and completes `infra-code-v1` `100/100` in `156.7 s` (`127.5` wall tok/s, `0.0 MiB` swap) |

## 3. Credits and upstream owners

These patches and configurations build on work from the following projects and authors.

- Engines and proxies: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (Radiance; requires a Codeberg login), [`rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni) (`tlwu` readout-tap reference), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (ExLlamaV3), [`parth-thakre/rdna4-lab`](https://github.com/parth-thakre/rdna4-lab) (RDNA4 lab, formerly `exl3-rdna4-recipes`), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) (`llama-swap`), [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (Strata), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama.cpp`).
- Upstream PR authors and issue reporters whose work we ported or combined: `@ErikBAndersen` (Radiance `#1552`, `#1561`, `#1657`, `#1743`, `#1745`, `#1767`, `#1781`, `#1782`, `#1790`), `@gostar` (Radiance `#1796`, `#1798`, `#1799` porting `TP4-Lab` `i8a8` work), `@rescbr` (Radiance `#1749`, `#1807`), `@demilenos` (Radiance `#1675`), `@gregnetau` (Radiance `#1673`), `@Hermsi1337` (Radiance `#1730`), `@Sergey7210` (Radiance `#1751`), `@meeow` (Radiance `#1752`), `@Hero422` (Radiance `#1761`), `@rexnode` (Radiance issue `#1656`), `@StillDeadcode` and Radiance contributors (`#1566`, `#1573`, `#1685`, `#1699`, `#1783`, `#1804`, `#1821`, `#1823`), `@tlwu` (`NemoChonk-Nano-95B-A7B-DFlash2`), `@lazm0` (ExLlamaV3 `#836`), `@dev-gvs` (ExLlamaV3 `#821`), `@Scorpoon` (ExLlamaV3 `#755`, `#791`, `#794`, `#798`, `#813`, `#816`), `@7reus` (ExLlamaV3 `#788`), and `@LINCOLN-LCL` (ExLlamaV3 `#837`).
- Quantizers, Hessians, and post-trainers: [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink), [`gostar77`](https://huggingface.co/datasets/gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration), [`chleba`](https://huggingface.co/chleba/breadchonk-nano-95b), [`StillDeadcode`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4), [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance), [`danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-EXL3-3.50bpw-KV8-Abliterated), [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw), and [`theroyallab`](https://huggingface.co/theroyallab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed).
