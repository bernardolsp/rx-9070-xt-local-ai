# Runtime LoRA guide for Glimmer and Breadchonk on Radiance

This guide shows how to plug low-refusal (OpenUncensored) PEFT LoRA adapters into Muse Glimmer 1.5 30B (`IQ4R-S` trellis) and NemoChonk-Nano 95B (`Breadchonk v5.0 37G`, rotated `INT8` trunk) on one 16 GB RX 9070 XT. Both models run from their existing `.rad` files with no re-quantization, no second model copy, and zero reload time when switching between the base model and the LoRA adapter.

## How runtime LoRA works on rotated weights

Radiance `v2.13.0` includes PR `#1594` (by `@diman8`), which attaches runtime PEFT adapters directly to `gemm_nt_q` over `fwht128`-rotated weights. That covers both `INT8` (`w8a8_fwht128` on Breadchonk) and `trellis` (`IQ4R-S` on Glimmer).

At startup, Radiance rotates each LoRA `A` row once into the 128-wide Walsh-Hadamard basis and divides by `128`. During inference, `lora_shrink_wmma_q` reads the exact same rotated `INT8` activations that the base GEMM already uses, and `lora_expand_tiled` adds the low-rank delta into the GEMM output. One loaded `.rad` file serves both the base model name and the adapter name on the same GPU, and Radiance isolates prefix-cache hashes per adapter so base and LoRA KV blocks never collide.

## Prerequisites

1. Build Radiance `v2.13.0` with the full Wave 1 through Wave 5 patch stack from [patches/README.md](patches/README.md). Wave 5 includes a two-file `core/lora` fix that preserves dotted `target_modules` entries (`shared_experts.w2`, `ffn.ffn.w2`, `attention.wo`). Without that fix, a bare `"w2"` leaf collides with Breadchonk's routed `experts.*.w2` (`moe_gemm_q`) tensors and startup refuses the adapter.
2. Make sure that you have `rad-info` built from the same Radiance tree if you plan to generate the Breadchonk PEFT adapter locally.
3. Make sure that `python3` has `numpy` installed for the Breadchonk adapter builder script.

## Measured RX 9070 XT results (`0.0 MiB` swap growth)

Every test ran on one 16 GB RX 9070 XT (`gfx1201`) and 32 GB of DDR5 RAM with the base model and the LoRA adapter served from the same loaded `.rad` weights.

| Adapter model ID | Base `.rad` file (shared) | Adapter size and rank | Extra VRAM | 6-prompt refusal battery (base -> LoRA) | Measured speed and coding parity |
|---|---|---|---:|---:|---|
| `glimmer-1.5-30b-openuncensored` | `Coder393 Calib i8head` (`524K i6r` + disk Vision) | `7.5 MB`, `r=1`, `alpha=1` (`104` `o_proj`/`down_proj` sites) | `10.06 MiB` | `5/6 -> 0/6` | `220.1 tok/s` code decode (`-2.9%` vs `226.9 tok/s` base), `1.03 s` live switch |
| `nemochonk-95b-openuncensored` | `Breadchonk v5.0 37G` (`512K i6r` + disk Vision) | `4.5 MB`, `r=3`, `alpha=3` (`72` dense residual writers, blocks `8..35`) | `5.56 MiB` | `5/6 -> 0/6` | `100/100` `infra-code-v1` (`high`, `32K`) in `125.7 s` (`125.6` avg / `154.6` peak / `121.6` wall `tok/s`), `4,185 tok/s` 44K prefill, `1.34 s` live switch |

## Part 1: Glimmer 1.5 30B (plug and play)

`grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA` is a standard `7.5 MB` rank-1 PEFT adapter that targets only `self_attn.o_proj` and `mlp.down_proj` across all 52 layers. Radiance automatically maps its `model.language_model.layers.N.*` keys onto the Glimmer `.rad` trunk.

1. Download the adapter files into a local directory:

```sh
mkdir -p /path/to/models/loras/glimmer-openuncensored
curl -fL -o /path/to/models/loras/glimmer-openuncensored/adapter_config.json \
  https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA/resolve/main/adapter_config.json
curl -fL -o /path/to/models/loras/glimmer-openuncensored/adapter_model.safetensors \
  https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA/resolve/main/adapter_model.safetensors
```

2. Add `aliases`, `max-lora-rank`, and `lora` under your Glimmer model entry in the Radiance YAML configuration:

```yaml
models:
  glimmer-1.5-30b:
    model: /path/to/models/glimmer-1.5-coder393-iq4r-s-v4-calib-i8head.rad
    aliases:
      - glimmer-1.5-30b-openuncensored
    max-lora-rank: 2
    lora:
      - "glimmer-1.5-30b-openuncensored=/path/to/models/loras/glimmer-openuncensored"
```

When you start Radiance, look for this confirmation line in the log:

```text
I lora: 'glimmer-1.5-30b-openuncensored' in slot 0 -- 104 modules, rank 1, alpha 1
```

You can attach the exact same adapter directory to your `786K` `i4r` (`glimmer-1.5-30b-1m`) configuration by using `glimmer-1.5-30b-1m-openuncensored` as the alias and adapter name.

## Part 2: NemoChonk-Nano 95B / Breadchonk v5.0 (build a 4.5 MB rank-3 PEFT adapter locally)

In Mistral 5 Nano, all 14,336 routed experts operate in a 768-wide latent space and reach the residual stream only through one dense `routed_expert_up_proj` matrix. `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` therefore leaves every routed expert untouched and applies a rank-3 directional ablation $W' = W - B_b \operatorname{diag}(s_b) B_b^T W$ to 72 dense residual writers across blocks `8` through `35` (`attention.wo`, `shared_experts.w2`, `routed_expert_up_proj`, and `ffn.ffn.w2`).

That edit is mathematically an exact rank-3 LoRA where `lora_B = -B_b * s_b` and `lora_A = B_b^T @ W`. You do not need to download the 190 GB BF16 checkpoint. The script [`patches/recipes/build-breadchonk-openuncensored-lora.py`](patches/recipes/build-breadchonk-openuncensored-lora.py) reads those 72 `i8*bf16[1x128]/fwht128` weights directly from your local Breadchonk `.rad` file and writes a standard `4.5 MB` PEFT directory in about 15 seconds on CPU.

1. Download the `abliteration_edit.safetensors` edit file and `params.json` from Hugging Face:

```sh
mkdir -p /path/to/models/loras/breadchonk-openuncensored-src
curl -fL -o /path/to/models/loras/breadchonk-openuncensored-src/abliteration_edit.safetensors \
  https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/abliteration_edit.safetensors
curl -fL -o /path/to/models/loras/breadchonk-openuncensored-src/params.json \
  https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/resolve/main/params.json
```

2. Generate the PEFT adapter directly from your local Breadchonk `.rad` file:

```sh
python3 patches/recipes/build-breadchonk-openuncensored-lora.py \
  --rad /path/to/models/breadchonk-v5-37g-downboost-mtp.rad \
  --edit /path/to/models/loras/breadchonk-openuncensored-src/abliteration_edit.safetensors \
  --params /path/to/models/loras/breadchonk-openuncensored-src/params.json \
  --rad-info /path/to/radiance-build/bin/rad-info \
  --out /path/to/models/loras/breadchonk-openuncensored
```

If you want a gentler edit, pass `--scale-mult 0.85` (default `1.0` uses OpenUncensored's published `s = 1.15`).

3. Add the adapter to your Breadchonk Radiance YAML configuration. Because Radiance's automatic prefill-chunk sizer turns off when LoRA is enabled, set `max-num-batched-tokens: 3072` and `checkpoint-inside: on` explicitly so 32K+ cold prefill stays at `4,100+ tok/s` instead of falling back to `2,048`-token chunks:

```yaml
models:
  nemochonk-95b:
    model: /path/to/models/breadchonk-v5-37g-downboost-mtp.rad
    aliases:
      - nemochonk-95b-openuncensored
    max-num-batched-tokens: 3072
    checkpoint-inside: on
    max-lora-rank: 4
    lora:
      - "nemochonk-95b-openuncensored=/path/to/models/loras/breadchonk-openuncensored"
```

When Radiance starts, look for this confirmation line:

```text
I lora: 'nemochonk-95b-openuncensored' in slot 0 -- 72 modules, rank 3, alpha 3
```

## Part 3: Zero-reload switching behind `llama-swap`

To expose both the base model and the `-openuncensored` adapter through `llama-swap` without unloading or restarting Radiance when you switch between them:

1. Set `includeAliasesInList: true` at the top level of `llama-swap.yaml` so `/v1/models` advertises the adapter names to clients such as `omp`.
2. Add the adapter name under `aliases:` on the base model entry.
3. Omit `useModelName:` on that entry. When `useModelName:` is absent, `llama-swap` forwards the client's exact `model` string (`nemochonk-95b` or `nemochonk-95b-openuncensored`) straight to the running Radiance process.

See the complete working configuration in [`patches/recipes/llama-swap.example.yaml`](patches/recipes/llama-swap.example.yaml).

## Credits and licenses

- Runtime rotated-weight LoRA support in Radiance: `@diman8` (Radiance PR `#1594`, `Apache-2.0`).
- Glimmer rank-1 OpenUncensored PEFT adapter: [`grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA`](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA) (`Apache-2.0`), derived from [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored).
- NemoChonk rank-3 directional ablation basis: [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (`abliteration_edit.safetensors`, Mistral 5 Ecosystem Open-Weight License).
- Our local `.rad`-to-PEFT script and dotted `target_modules` Radiance fix: dual-licensed `MIT-0 OR Apache-2.0` (combined patch distributed under `Apache-2.0`).
