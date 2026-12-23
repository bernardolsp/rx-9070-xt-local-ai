# Reproducible RDNA4 (`gfx1201`) Kernel Patches

Verified kernel patches for **AMD Radeon RX 9070 XT 16 GB (`gfx1201`)** covering our two active local inference engines — including native `head_dim=128` Hadamard-rotated `i6r` (**`655K`**) and `i4r` (**`976K / ~1M`**) full-VRAM KV cache support for Muse Glimmer 1.5 on Radiance `v2.13.0`, plus `gfx1201` WMMA Q4/Q8/asymmetric KV Flash-Decoding and DFlash-2 Tree-16 for ExLlamaV3.

---

## 1. ExLlamaV3: Native HIP `gfx1201` WMMA Q4/Q8 KV Flash-Decoding + `q_len=16` DFlash-2

- **Patch:** [`exl3-pr836-gfx12.patch`](exl3-pr836-gfx12.patch)
- **Base:** ExLlamaV3 `v1.7.5` (`603c31c4`) + [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes) (`b057b79`)
- **Upstream origin:** Port of [`@lazm0`'s ExLlamaV3 PR `#836`](https://github.com/turboderp-org/exllamav3/pull/836) (`rocm/q_attn_wmma_rdna.{cu,cuh}`, originally `gfx11*`-only and capped at `q_len = 1..8`).

### What it changes
1. **Native RDNA4 (`gfx1201`) 8-half WMMA (`w32_gfx12`):** Uses `rdna_wmma::frag_c_col(lane, i) = i + 8*half_wave`, which aligns directly with `WmmaFragA`'s `k0 = 8*half_wave` — eliminating all cross-lane `__shfl_xor_sync` and `v_perm_b32` instructions when packing softmax probabilities `P`, and halving `K`-dequant work in `q_len = 1`.
2. **New `q_attn_wmma_split_qhi_kernel` (`q_len = 9..16`) for DFlash-2 verify:** Muse Glimmer 1.5 with `draft_num_tokens: 15` verifies `q_len = 16` rows per step. Because `WmmaFragA` is only 4 VGPRs on `gfx12`, each warp holds an entire rotated `Q_rot[qi]` (`16 heads × 128 dims`) in 32 VGPRs with zero `sh_Q` LDS footprint, concurrent K+V cooperative loads at `q_len = 16` (`512` threads), a single `1×` pass over Q4/Q8 KV across all 256 `(q_pos, head)` rows, and zero inter-warp output merge (`171` VGPRs, `0` B scratch/spills, `32 KB` LDS, `8` waves/SIMD).

### Verified results on RX 9070 XT (`32Q/2KV × 128`, `Q4` KV)
- **Parity:** `128/128` PASS vs. Triton (`Q4` & `Q8`, Full & SWA `2048`, `q_len ∈ {1,2,4,5,8,9,12,16}`, gated & ungated at `4K` and `122K`), worst `max_abs = 0.000004` (`0.000000` at `122K` Full).
- **Kernel speedup:** `5.67×–5.94×` vs. default Triton and **`1.80×–3.83×`** vs. `EXL3_DEC_Q4W=1` (`245K` Full `q=16`: `5,514.5 → 1,880.4 [Q4W] → 972.5 µs`; `245K` Full `q=1`: `613.1 → 747.7 [Q4W] → 195.4 µs`).
- **End-to-end 256K Glimmer EXL3 (`EXL3-KFC-3.35bpw` + DFlash-2):** **`+2.8%`** short coding (`81.4 → 83.6 t/s`), **`+7.3%`** at `180K` (`65.0 → 69.7 t/s`), **`+11.9%`** warm 512-tok decode at `244K` (`54.1 → 60.6 t/s`) over an already-tuned `EXL3_DEC_Q4W=1` baseline, with `0` VRAM overhead.
- **Runtime kill-switch:** Set `EXL3_ROCM_HIP_QATTN=0` to fall back to Triton at any time.
- **Known caveat (NemoChonk `sparse_draft_head`):** NemoChonk 95B uses DSA sparse attention (not dense `h128/gqa16`) so this patch does not speed up NemoChonk; in our container rebuild, NemoChonk's `sparse_draft_head: 65536` startup benchmark faulted inside `libamdhip64.so`, so keep NemoChonk on the unpatched base image and use the patched image for dense-attention models like Glimmer 1.5.

### How to apply & build (Podman / Docker on top of `exl3-rdna4`)

```dockerfile
FROM localhost/exl3-rdna4:latest AS base

FROM docker.io/rocm/dev-ubuntu-24.04@sha256:bdc8e61026cbb844ede93d44d2c50055f51ebb2041906b60182bf3bee3139054 AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        patch ninja-build python3.12-dev \
        hipblas-dev hipblaslt-dev hiprand-dev hipsparse-dev \
        hipsolver-dev hipfft-dev rocrand-dev rocprim-dev rocthrust-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=base /opt/recipe /opt/recipe
COPY patches/exl3-pr836-gfx12.patch /tmp/exl3-pr836-gfx12.patch
RUN bash -lc 'set -euo pipefail \
    && cd /opt/recipe/exllamav3 \
    && patch --batch -p1 < /tmp/exl3-pr836-gfx12.patch \
    && source /opt/recipe/.venv/bin/activate \
    && source /opt/recipe/setup/rocm.sh && find_rocm \
    && export CC="$ROCM_CLANG_DIR/clang" CXX="$ROCM_CLANG_DIR/clang++" \
    && export PYTORCH_ROCM_ARCH=gfx1201 MAX_JOBS=8 \
    && export CPATH="/opt/recipe/deps/usr/include:/opt/recipe/deps/usr/include/python3.12${CPATH:+:$CPATH}" \
    && python setup.py build_ext --inplace && rm -rf build'

FROM localhost/exl3-rdna4:latest
COPY --from=builder /opt/recipe/exllamav3 /opt/recipe/exllamav3
```

```sh
podman build -f Containerfile.glimmer-qattn -t localhost/exl3-rdna4:glimmer-qattn .
```

---

## 2. Radiance `v2.13.0`: Unified 644-Line Glimmer Turbo Port + Qwen4 `#1573` Fix

- **Patch:** [`radiance-2.13.0-glimmer-turbo.patch`](radiance-2.13.0-glimmer-turbo.patch)
- **Base:** [Radiance `v2.13.0`](https://codeberg.org/StillDeadcode/radiance) (`fdf733d9`)

### What it changes
Radiance `v2.12.0–v2.13.0` upstreamed ~70% of our older `v2.11.0` Turbo stack (`#1517` op fusions, `#1565` `kChained[]` `h128/gqa16`, `#1490` split-KV prefill, `#1485` fused sandwich norms, `#1481`/`#1486` uncapped AQL chaining, `#1588` Glimmer `tool_choice`/`parallel_tool_calls`, `#1613` `moe_iqr_kernel`, and **`#1573` Qwen4 `high`-effort QSA precision fix**). Only two local features remain out-of-tree — unified in this 644-line patch:

1. **`RADIANCE_GLIMMER_SELECTOR_GTT=1`:** Moves Glimmer's two BF16 DFlash-2 selector codebooks (`206.9 MiB`) into host-mapped RAM alongside the embedding, expanding RX 9070 XT INT8 KV backing from `41,136` to **`65,648` tokens** (full 65K slot).
2. **`GLIMMER_RAD_TREE=1`:** Adds `attn_tree_decode_h128_gqa16_i8` (`r4dchain_attn_decode<..., WIN=1>` covering both the 13 full and 39 sliding layers) and 15-node masked DFlash-2 tree verification — delivering **`+36.8%` faster decode** over stock `v2.13.0` (`226.5` vs `165.6 t/s` code; `260.1` vs `189.7 t/s` 5.5K prompt, bit-identical greedy hashes).

### Verified Qwen4-35B-A3B gains on the same `v2.13.0` binary (307K, `IQ4R-V4`)
- **Prose decode (`512` tok):** `154.9 → 206.7 t/s` (**`+33.4%`**)
- **`26.4K` prompt decode:** `99.1 → 138.6 t/s` (**`+39.9%`**)
- **Load time:** `11.01 → 9.61 s` (`-1.4 s`)
- **`reasoning_effort: high`:** `#1573` infinite loop fixed; runs cleanly at **`220.2 t/s`**.
- **YAML migration note:** `v2.13.0` removed `long-prefill-token-threshold` and `mixed-step-target-ms` from `server.yaml`, and removed the old `RADIANCE_AQL_CHAIN_ROOM` / `RADIANCE_I8_CHAIN_ALL` env vars (now default-on).

### How to apply & build (`gfx1201`, Ubuntu 26.04 / ROCm 7.x)

```sh
git clone --depth 1 --branch v2.13.0 https://codeberg.org/StillDeadcode/radiance.git radiance-2.13.0-src
cd radiance-2.13.0-src
patch --batch -p1 < /path/to/patches/radiance-2.13.0-glimmer-turbo.patch

cmake -S . -B ../radiance-2.13.0-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRAD_BUILD_TESTS=OFF \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DCMAKE_HIP_COMPILER=/usr/bin/clang++-21 \
  -DCMAKE_CXX_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/usr \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DRAD_GPU_TARGETS=gfx1201 \
  -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=OFF

cmake --build ../radiance-2.13.0-build \
  --target radiance libr4d libgeneric museglimmer qwen4exp_fp8 spechub libavx libref -j 8
```

Run Glimmer Turbo with:
```sh
RADIANCE_HOME=../radiance-2.13.0-build/radiance_home \
RADIANCE_GLIMMER_SELECTOR_GTT=1 GLIMMER_RAD_TREE=1 GLIMMER_RAD_CHAIN=1 \
../radiance-2.13.0-build/bin/radiance --config server.yaml
```

---

## 2b. Radiance `v2.13.0`: `head_dim=128` Hadamard-Rotated `i6r` (`655K`) & `i4r` (`~1M`) KV for Glimmer 1.5

- **Patch:** [`radiance-2.13.0-glimmer-rotkv.patch`](radiance-2.13.0-glimmer-rotkv.patch) (apply cleanly on top of [`radiance-2.13.0-glimmer-turbo.patch`](radiance-2.13.0-glimmer-turbo.patch))
- **Base & Model:** [StillDeadcode's Radiance `v2.13.0`](https://codeberg.org/StillDeadcode/radiance) + [`dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance) (`muse15-iq4r-s-v4-i8head.rad`, `16.61 GiB`, `12.07 GiB` static VRAM)

### What it changes
Upstream Radiance `v2.13.0` restricts `i6r` and `i4r` rotated KV to `head_dim=256` models (`qwen4`/`glm5`). This patch adds `0`-spill `gfx1201` `head_dim=128, gqa=16` `i6r` (`4.98 KiB/tok`) and `i4r` (`3.35 KiB/tok`) prefill, decode, and **15-node masked DFlash-2 tree** kernels (`attn_prefill_h128_gqa16_{i6r,i4r}`, `attn_decode_h128_gqa16_{i6r,i4r}`, `attn_tree_decode_h128_gqa16_{i6r,i4r}`) on Glimmer's 13 global layers while keeping all 39 tiny SWA layers (`41.5 MiB` total) at exact `i8`.

### Verified RX 9070 XT 16 GB results (zero swap, `3.51 s` load)
- **`i6r` (`655,408` tokens backed in `3.11 GiB` VRAM, `15.735 GiB` peak):** `232–253 t/s` short, `175–224 t/s` @ `120K`, `125–168 t/s` @ `245K`, `110–134 t/s` @ `350K` (**`100%` `3/3` exact `call` + `crosscheck`**), `96.5–108.2 t/s` @ `500K`, **`81.9–94.0 t/s` @ `600K`** (`2/3` exact, `0.24 s` warm TTFT).
- **`i4r` (`976,240` tokens / `~1M` backed in `3.12 GiB` VRAM, `15.744 GiB` peak):** `247–266 t/s` short, **`100%` `3/3` exact @ `350K`** (`116–133 t/s`), `96.6–110.4 t/s` @ `500K`, and **`81.2–93.9 t/s` @ `750,845` live tokens** (`0.39 s` warm TTFT).
- **Note on SculptAttention (`#1650`):** We rebased and A/B-tested PR `#1650` on this exact stack; while `sculpt: on` cut `+36K` append TTFT by `-20%` (`34.15 → 27.39 s`), it tripped `sculpt auto-off` on 16-row DFlash-2 tree verify (`q_len >= 9`), collapsing decode `152.2 → 3.3 tok/s` (`34.95 → 75.20 s` wall) and costing `145 MiB` KV VRAM. Keep `sculpt` disabled until upstream fixes DFlash-2 tree interaction.

---

## 3. ExLlamaV3 Wave 2: `gfx1201` DFlash-2 Tree-16, FP64 RoPE, Asymmetric `(6,3)/(8,4)` WMMA & 512K Fit

Layered cleanly on top of [`exl3-pr836-gfx12.patch`](exl3-pr836-gfx12.patch) in order:

1. **[`exl3-tree16-gfx12.patch`](exl3-tree16-gfx12.patch)** — Ports [`@dev-gvs`'s ExLlamaV3 PR `#821`](https://github.com/turboderp-org/exllamav3/pull/821) (16-node DFlash-2 speculative tree, `EXL3_DFLASH2_TREE=16`) onto our `gfx1201` `q_attn_wmma_split_qhi_kernel` (`179` VGPRs, `0` spills), fixing upstream `dflash2_selector_tree_kernel` shared-memory race, `WALK_THREADS`, `q4w` Triton compatibility, pointer-validated `_compact_tree_kv` caching, and EOS rollback.
   - **Verified RX 9070 XT gains (`EXL3-KFC-3.35bpw`, pure decode):** **`+22.0%` code** (`79.9 → 97.5 t/s`), **`+22.8%` prose** (`87.1 → 106.9 t/s`, `+14%` vs Triton Tree-16), **`+16.4%` SWA 4.5K** (`160.5 → 186.9 t/s`).
2. **[`exl3-glimmer-512k.patch`](exl3-glimmer-512k.patch)** — Opt-in pure-Python peak-VRAM controls (`EXL3_DFLASH_TAP_SLICE=256`, `EXL3_DFLASH2_PIN_CONV=1`), fitting `512K` `KFC 3.35bpw` + `Honkware 3.0bpw` DFlash-2 in **`15,538–15,751 MiB` peak** on 16 GB VRAM.
3. **[`exl3-rope-asymkv-gfx12.patch`](exl3-rope-asymkv-gfx12.patch)** — Adds:
   - **`EXL3_ROPE_FP64=1` (`sincos_accurate_f64`):** Cuts `pos = 500,000` RoPE error **`3,000×`** (`0.044922 → 0.000015`, `30` VGPRs, `0` spills, zero decode overhead).
   - **Asymmetric `(K_BITS, V_BITS)` `gfx1201` WMMA:** Extends all 70 `0`-spill kernels to `(4,4)`, `(8,8)`, `(8,4)`, and `(6,3)` across linear and Tree-16 (`28/28` PASS at literal **`0.000000` `max_abs`**).
   - **500K Glimmer recall finding:** `512K` with `"6,3"` + `EXL3_ROPE_FP64=1` + `EXL3_DFLASH2_TREE=16` cut `500K` crosscheck decode **`5.1×`** (`28.84 → 5.63 s`) in `15,750.5 MiB` peak, while still missing 1/3 needles at `94%` depth — proving the remaining 500K recall wall is **dense-softmax dilution on Glimmer's 13 NoPE (`rope_theta=0`) global layers**, not KV quantization or RoPE drift.

---

## 4. ExLlamaV3 NemoChonk Upgrade (`#837` + `#791` + `#816` + `#813`)

- **Patch:** [`exl3-nemo-next.patch`](exl3-nemo-next.patch) — combines [`@LINCOLN-LCL`'s PR `#837`](https://github.com/turboderp-org/exllamav3/pull/837) and [`@Scorpoon`'s PRs `#791`](https://github.com/turboderp-org/exllamav3/pull/791), [`#816`](https://github.com/turboderp-org/exllamav3/pull/816), and [`#813`](https://github.com/turboderp-org/exllamav3/pull/813) (applied cleanly via [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes)'s native `setup/build_exllamav3.sh` — **excludes** PR `#836` so `sparse_draft_head: 65536` stays rock-solid).
- **Verified RX 9070 XT gains (`NemoChonk-Nano-95B SC2.60bpw`, `256K` `Q4` KV):**
  - **120K / 245K prefill + call:** `65.61 → 62.60 s` (**`-4.6%`**) and `72.74 → 69.27 s` (**`-4.8%`**).
  - **245K warm `crosscheck`:** `2.56 → 1.75 s` (**`-31.6%` latency / `+46.3%` throughput**).
  - **`#837` FP16 MoE overflow fix**, **`+200 MiB` more free host RAM**, `0` swap growth, `245K` `3/3` exact recall.
  - Also verified `sparse_kv_sysmem_layers: 8` + `Q8` KV uses `-404 MiB` less VRAM than `Q4` all-VRAM (`684` vs `1,088 MiB`) with identical 120K/245K recall, at `-20%` short decode — so `Q4` all-VRAM (`N=0`) on this patch remains optimal for speed.

---

## 5. Ready-to-Use Recipes (`patches/recipes/`)

| Recipe | Purpose |
|---|---|
| [`recipes/glimmer-radiance-655k-i6r.yaml`](recipes/glimmer-radiance-655k-i6r.yaml) | Radiance `v2.13.0` + `turbo` + `rotkv` daily driver: **`623,984` tokens (`i6r` KV, `3×` parallel)** on 16 GB RX 9070 XT |
| [`recipes/glimmer-radiance-976k-i4r.yaml`](recipes/glimmer-radiance-976k-i4r.yaml) | Radiance `v2.13.0` + `turbo` + `rotkv` near-1M profile: **`925,296` tokens (`i4r` KV, `3×` parallel)** on 16 GB RX 9070 XT |
| [`recipes/nemochonk-radiance-384k-fp8.yaml`](recipes/nemochonk-radiance-384k-fp8.yaml) | Radiance `v2.13.0` (`#1561`/`#1685`) `384K` (`393K` Full `FP8` KV) NemoChonk-Nano-95B `IQ2R-XL` (`100/100` `infra-code`, `127.7 t/s`, `2.3×` faster prefill, `0` swap) |
| [`recipes/qwen4-radiance-307k.yaml`](recipes/qwen4-radiance-307k.yaml) | Radiance `v2.13.0` `307K` Qwen4-35B-A3B (`expert_tiered`, `batch=3`, `#1573` `high` fixed) |
| [`recipes/Containerfile.glimmer-qattn`](recipes/Containerfile.glimmer-qattn) | Multi-stage Podman/Docker build layering all 4 Glimmer EXL3 `gfx1201` patches on `exl3-rdna4` |
| [`recipes/Containerfile.nemo-next`](recipes/Containerfile.nemo-next) | Native `setup/build_exllamav3.sh` Podman/Docker build for `exl3-nemo-next.patch` |
| [`recipes/llama-swap.example.yaml`](recipes/llama-swap.example.yaml) | Example [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) `v286` hotswap config across all models |

---

## 6. Credits & Upstream Owners

None of these 16 GB RX 9070 XT results exist in isolation — full credit to the upstream authors, PR contributors, and quantizers whose work these patches and recipes build directly on:

- **Engines & Proxies:** [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (`Radiance`), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (`ExLlamaV3`), [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes) (`exl3-rdna4` 28-patch RDNA4/Zen 5 stack), [`theroyallab/tabbyAPI`](https://github.com/theroyallab/tabbyAPI) (`TabbyAPI`), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) (`llama-swap`), [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`Strata`), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama.cpp`).
- **Upstream PR Authors Ported / Cherry-Picked Here:** `@lazm0` (ExLlamaV3 PR `#836`), `@dev-gvs` (ExLlamaV3 PR `#821`), `@Scorpoon` (ExLlamaV3 PRs `#791`, `#813`, `#816`), `@LINCOLN-LCL` (ExLlamaV3 PR `#837`), `@ErikBAndersen` (Radiance PRs `#1552`, `#1561`), and `@StillDeadcode` / Radiance contributors (`#1685`).
- **Quantizers:** [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance) (`Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance`), [`danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance) (`NemoChonk-Nano-95B-A7B-Preview-Radiance`), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance) (`Muse-Glimmer-1.5-30B-IQ4R-Radiance`), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4) (`Qwen4-35B-A3B-Radiance-IQ4R-v4`), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw) (`EXL3-KFC-3.35bpw`), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-Abliterated-EXL3-SC-3.50bpw-KV8) (`Abliterated-EXL3-SC-3.50bpw-KV8`), [`turboderp`](https://huggingface.co/turboderp) (`NemoChonk-Nano-95B SC2.60bpw`), [`aktor-lab`](https://huggingface.co/aktor-lab) (`4.0bpw-mixed` DFlash2 draft), and [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw) (`3.0bpw` DFlash2 draft).
