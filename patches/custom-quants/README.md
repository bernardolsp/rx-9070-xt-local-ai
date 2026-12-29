# Custom Radiance Quants for 16 GB VRAM + 32 GB RAM

Most public Radiance `.rad` uploads target 24–32 GB GPUs or 64 GB host RAM, or they skip Hessian calibration to build fast. On a single 16 GB Radeon RX 9070 XT (`gfx1201`) with 32 GB DDR5 RAM, those defaults leave quality and speed on the table.

Prebuilt `.rad` downloads on Hugging Face:
- **Glimmer 1.5 `Coder393 Calib i8head` (`16.66 GiB`, Apache-2.0):** [`eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance`](https://huggingface.co/eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance)
- **NemoChonk `Breadchonk v3.0 37G` (`37.04 GiB`, Mistral-5 license):** [`eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance)

This folder has the exact recipes, patch, and scripts to reproduce both custom `.rad` builds we run in production:

| Build | Target size & RAM fit | How to build | Measured improvement on RX 9070 XT |
|---|---|---|---|
| **1. Calibrated `Coder393` Glimmer 1.5** (`glimmer-1.5-coder393-iq4r-s-v4-calib-i8head.rad`) | `16.66 GiB` on disk (`12.31 GiB` static VRAM, `512K` `i6r` / `768K` `i4r`, 3× parallel + `1.65 GiB` INT8 Vision in RAM, `+0 MiB` swap) | ~2.2 hrs on 1× AMD MI300X (`~$8` at `$2.99/hr`) via [`build-coder393-mi300x.sh`](build-coder393-mi300x.sh) | Held-out PPL **`-1.34%`** (`5.0888 → 5.0204`; code **`-1.44%`**, WikiText-2 **`-1.13%`**); `infra-code-v1` **`100/100`** with **`-18.4%`** fewer tokens and **`-16.3%`** faster wall time (`86.0 s` vs `102.7 s`, peak `371.3 t/s`) |
| **2. `Breadchonk v3.0` 37 GiB `down`-Boosted NemoChonk** (`breadchonk-v3-37g-downboost-mtp.rad`) | `37.04 GiB` on disk (`33.93 GiB` placed text-only with `mm-max-patches: 0`, `320K` FP8 KV, `4.0 GiB` RAM free, `+0 MiB` swap) | **~10 min locally on CPU (`$0` cloud cost)** via [`build-breadchonk-37g-local.sh`](build-breadchonk-37g-local.sh) | Held-out PPL **`-0.33%`** (`5.2966 → 5.2793`) vs `Breadchonk IQ2R-XL` on identical base weights; `infra-code-v1` **`100/100`** with **`-48.9%`** fewer tokens than stock NemoChonk (`10,825` vs `21,194`) and **`1.70×`** faster wall time (`98.8 s` vs `168.1 s`) |

## Build 1: Calibrated `Coder393` Glimmer 1.5 (`~$8` on 1× MI300X)

Our previous Glimmer 1.5 daily driver (`dannybastos` `i8head`, `16.61 GiB`) fit 16 GB VRAM well, but it was quantized without Hessian calibration (`CALIB=""`). Meanwhile, `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` cuts thinking tokens with on-policy RLOO while changing weights by only `7.7e-5` (so stock DFlash-2 keeps full acceptance), and `gostar77` published full 7-projection GPTQ Hessians across all 52 Glimmer layers.

Our recipe [`glimmer-1.5-iq4r-s-v4-calib-i8head.recipe`](glimmer-1.5-iq4r-s-v4-calib-i8head.recipe) combines all three:

1. Starts from `nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink` BF16 weights (`55.4 GiB`).
2. Applies `gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration` (`97.65 GiB`, all 7 trunk projections × 52 layers) to every `u4` attention and `u3` MLP projection.
3. Promotes the four entry/exit keystone `ffn_down` layers (`blk.0, 1, 50, 51`) from `u3` to `u4` (`+0.24 GiB` static VRAM).
4. Keeps the `i8` LM head, `i8` RAM vision tower, and official `meta-models/Muse-Glimmer-1.5-30B-assistant` DFlash-2 drafter (`u3`/`u2`).

### How to run it

1. Rent a single AMD MI300X VM (`192 GB` HBM3, Ubuntu 24.04 + ROCm 7.x). Do **not** rent an NVIDIA GPU: `libquant`'s GPU trellis kernel (`lq_tcq_gpu.hip`) is HIP-only.
2. Clone Radiance `v2.13.0` (`StillDeadcode/radiance`, requires a Codeberg login) and run:

```sh
RAD_SRC=/path/to/radiance-2.13.0-src ./build-coder393-mi300x.sh
```

### Two speed fixes you must not skip (~85x combined speedup)

1. **Install `libopenblas-dev` before running CMake (`~35x` speedup).** If CMake cannot find OpenBLAS (`LQ_OPENBLAS`), `libquant.so` falls back to a scalar C++ loop for GPTQ Cholesky inversions (`~100 s` per `K=6656` weight while the GPU sits at `0%`). `build-coder393-mi300x.sh` verifies `LQ_OPENBLAS` in `CMakeCache.txt` before compiling.
2. **Apply [`rad-convert-speedups.patch`](rad-convert-speedups.patch) and set `RAD_LARGE_WORKERS=3 OPENBLAS_NUM_THREADS=4` (`2.4x` speedup).** Stock `rad-convert --gpus 0` processes one large weight at a time, alternating CPU Cholesky (`0%` GPU) and MI300X trellis (`29%` GPU, `1%` VRAM). Running three worker threads against `lq_tcq_gpu.hip`'s thread-safe per-call stream pool keeps the MI300X at `100%` (`370–546 W`) and lifts measured throughput from `2.1` to `5.0` large weights per minute (`~2.2 hrs` total instead of `5+ hrs`).

### Known traps to avoid

- **Do not use Meta's `Muse-Glimmer-1.5-30B-INT4` QAT checkpoint as a `.rad` source.** Its `qat_quantization_spec.json` warns that dequantizing its `gs=256` grid and re-quantizing onto another grid costs `+3.1%` to `+3.7%` perplexity. Start from BF16.
- **Do not try to run `radiance --kld-record` on an MI300X (`gfx942`).** In Radiance `v2.13.0`, `libcdna` supports CDNA1 (`gfx908`, MI100) only. Use the MI300X for `rad-convert --gpus 0` (`libquant`), then run `radiance --kld-record` / `--kld-ref` locally on your RX 9070 XT (`libr4d`) for `$0`.
- **Do not pack Radiance source with `tar --exclude=build`.** Radiance has a source directory at `build/` (`rad_build.h`).

## Build 2: `Breadchonk v3.0` 37 GiB `down`-Boosted NemoChonk (`$0` on CPU)

Standard NemoChonk-Nano 95B Radiance builds leave a gap for 16 GB VRAM + 32 GB RAM machines:

- `IQ2R-XL` (`34.71 GiB`) fits 32 GB RAM with zero swap, but crushes 23 of 28 routed MoE layers to `u2` on both `gate_up` and `down`.
- `IQ3R-XS` (`41.10 GiB`) and `IQ3R-S` (`45 GiB`) overflow 32 GB RAM into gigabytes of swap.

Two discoveries let us build a better container **locally on CPU in ~10 minutes for `$0`**:

1. **Breadchonk v3.0 (`chleba/breadchonk-nano-95b`) modifies only 88 dense Shard-1 tensors.** All 14,336 routed experts, vision weights, and MTP weights stay identical to base NemoChonk. Passing `--reuse nemochonk-nano-iq2r-xl-mtp.rad --changed changed.txt` downloads only Shards 1 and 4 (`21.7 GiB`, skipping `37.2 GiB` of experts) and re-quantizes only the 72 dense INT8 weights on CPU in ~3 minutes.
2. **Multi-`--reuse` assembly (`--reuse A --reuse B --reuse-only`) takes 37 seconds on CPU.** On NemoChonk's `ReLU²` MoE layers, `ffn_down_exps` carries the largest quantization spikes while `ffn_gate_up_exps` tolerates `u2`. By combining `danielcherubini`'s `EXPCALIB`-calibrated `u2/u3/u4` `gate_up` + `u2` MTP (from `IQ2R-XL`) with `EXPCALIB`-calibrated `u3/u4` `ffn_down_exps` (from `IQ3R-S`) across all entry (`blk.5–16`) and exit (`blk.45–66`) layers (`16/28` `down` layers total), we keep 100% `EXPCALIB` calibration on every expert without running a single GPU trellis kernel.

### How to run it

1. Apply [`rad-convert-speedups.patch`](rad-convert-speedups.patch) to Radiance `v2.13.0` and build `rad-convert` (`cmake -DRAD_WITH_HIP=OFF ...` is enough if you only want CPU assembly). The patch fixes a `v2.13.0` lookup bug where `--reuse-only` checked only the first `--reuse` container when raw safetensors shards were absent.
2. Run:

```sh
RAD_BLD=/path/to/radiance-2.13.0-build ./build-breadchonk-37g-local.sh
```

3. Serve it with [`../recipes/breadchonk-37g-radiance-320k-fp8.yaml`](../recipes/breadchonk-37g-radiance-320k-fp8.yaml).

### Explicit 32 GB RAM limits

- **Keep `mm-max-patches: 0` (text-only) on 32 GB RAM.** With vision disabled, Radiance loads `33.93 GiB` (`0` weights read from disk), keeps `4.0 GiB` of RAM free, and records `+0 MiB` swap growth. Enabling the `3.11 GiB` Pixtral vision tower on this `37.04 GiB` container pushes 32 GB RAM `1,342 MiB` into swap. Serve vision from Glimmer 1.5 (`1.65 GiB` INT8 in RAM, `0 B` VRAM) instead.
- **Promoting all `28/28` `down` layers (`40.04 GiB` / `36.93 GiB` text-only) also overflows 32 GB RAM** (`1,266 MiB` swap). `16/28` (`37.04 GiB` / `33.93 GiB` text-only) is the measured zero-swap ceiling on a 32 GB host.

## Credits

These builds combine open work from:

- **Weights & post-training:** [`@nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink) (`Coder393-EfficientThink` RLOO), [`@chleba`](https://huggingface.co/chleba/breadchonk-nano-95b) (`Breadchonk v3.0` JEPA step-PRM + derailment DPO), Meta (`Muse-Glimmer-1.5-30B` & `Muse-Glimmer-1.5-30B-assistant`), and Mistral (`NemoChonk-Nano-95B`).
- **Hessians, recipes & reference `.rad` containers:** [`@gostar77`](https://huggingface.co/datasets/gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration) (full 7-projection Glimmer Hessians), [`@dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance) (`IQ4R-S-V4 i8head` recipe), [`@danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance) (`EXPCALIB` `IQ2R-XL` and `IQ3R-S` containers + `ReLU²` `down`-projection asymmetry finding), and [`@StillDeadcode`](https://codeberg.org/StillDeadcode/radiance) (`Radiance v2.13.0`, `rad-convert`, and `qwen4-35b-a3b-iq4r-v4-df2-1215.rad`).

## License

Our build scripts, `.recipe` files, and `rad-convert-speedups.patch` in this directory are dual-licensed under `MIT-0 OR Apache-2.0` (see [`../../LICENSE`](../../LICENSE) and [`../../LICENSE-APACHE`](../../LICENSE-APACHE)). Prebuilt model weights remain under their upstream base model licenses (`Apache-2.0` for Muse Glimmer 1.5 and the Mistral-5 license for NemoChonk-Nano-95B).
