# RDNA4 (gfx1201) kernel patches and recipes

This directory contains the source patches and configuration files used to run Muse Glimmer 1.5 30B, NemoChonk-Nano 95B, and Qwen4-35B-A3B on one 16 GB Radeon RX 9070 XT (`gfx1201`) with 32 GB of system RAM and zero swap growth.

Every patch below has a measured baseline and a measured patched run on the same hardware.

## Ready-to-use recipes

| File | Engine and model | Context and limits |
|---|---|---|
| [`recipes/glimmer-radiance-655k-i6r.yaml`](recipes/glimmer-radiance-655k-i6r.yaml) | Radiance v2.13.0, Muse Glimmer 1.5 30B (`i8head`) | 624K text-only (548K with RAM vision), 6-bit rotated KV (`i6r`), 3 parallel slots |
| [`recipes/glimmer-radiance-976k-i4r.yaml`](recipes/glimmer-radiance-976k-i4r.yaml) | Radiance v2.13.0, Muse Glimmer 1.5 30B (`i8head`) | 925K text-only (812K with RAM vision), 4-bit rotated KV (`i4r`), 3 parallel slots |
| [`recipes/breadchonk-37g-radiance-320k-fp8.yaml`](recipes/breadchonk-37g-radiance-320k-fp8.yaml) | Radiance v2.13.0, NemoChonk-Nano 95B (`Breadchonk v3.0 37G`) | 320K text-only (`mm-max-patches: 0`), full FP8 KV, 1 slot, `16/28` `down` `u3`/`u4`, 0 MiB swap |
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

If you also want faster NemoChonk prefill, RDNA4 `score8` sparse attention, and faster Glimmer attention/gate fusion, cherry-pick Radiance PRs `#1561`, `#1685`, `#1675`, and `#1657` before building (our tests measured `+1.1%` to `+1.7%` on Glimmer tree decode and `+13%` to `+15%` on non-tree/chain steps). Do not enable `RADIANCE_CPU_TAIL=1` on a 6-core CPU for 2-bit NemoChonk experts because PCIe streaming to the GPU ran 14% faster in our tests.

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

## 3. Credits and upstream owners

These patches and configurations build on work from the following projects and authors.

- Engines and proxies: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (Radiance; requires a Codeberg login), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (ExLlamaV3), [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes) (RDNA4 recipes), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) (`llama-swap`), [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (Strata), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama.cpp`).
- Upstream PR authors whose patches we ported or combined: `@lazm0` (ExLlamaV3 `#836`), `@dev-gvs` (ExLlamaV3 `#821`), `@Scorpoon` (ExLlamaV3 `#791`, `#813`, `#816`), `@LINCOLN-LCL` (ExLlamaV3 `#837`), `@ErikBAndersen` (Radiance `#1552`, `#1561`), and `@StillDeadcode` and Radiance contributors (`#1685`).
- Quantizers, Hessians, and post-trainers: [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink), [`gostar77`](https://huggingface.co/datasets/gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration), [`chleba`](https://huggingface.co/chleba/breadchonk-nano-95b), [`StillDeadcode`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4), [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance), [`danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-EXL3-3.50bpw-KV8-Abliterated), [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw), and [`theroyallab`](https://huggingface.co/theroyallab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed).
