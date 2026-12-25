# Local coding models on one Radeon RX 9070 XT

This repository holds measured local coding benchmarks, build patches, and runnable configurations for one desktop PC with a 16 GB AMD Radeon RX 9070 XT (`gfx1201`), a 6-core Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM running Ubuntu 26.04.1 (Linux HIP). Every run loads one model at a time and checks system swap usage so results stay inside physical VRAM and RAM.

![Local Coding Benchmarks on One 16 GB RX 9070 XT](assets/rx9070xt-summary.png)

## Test system and methods

All measurements run on one desktop PC with an AMD Radeon RX 9070 XT 16 GB (`gfx1201`), a 6-core AMD Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM running Ubuntu 26.04.1 with Linux HIP. Only one language model runs at a time behind `llama-swap v286`. Every benchmark records wall-clock time, decode speed, prefill speed, peak VRAM, and system swap growth, and any configuration that spills into swap is marked as rejected.

## Quick links

- Recipes and kernel patches: [patches/README.md](patches/README.md)
- Custom 16 GB VRAM + 32 GB RAM quants (how we built them + prebuilt Hugging Face `.rad` downloads): [patches/custom-quants/README.md](patches/custom-quants/README.md) · [`Coder393 Calib 16.7 GiB`](https://huggingface.co/eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance) · [`Breadchonk v3.0 37 GiB`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance)
- One-page quick reference: [TLDR.md](TLDR.md)
- Open-source agentic benchmarks: [deep-eng-v1](deep-eng/README.md) and [deep-eng-v2](deep-eng-v2/README.md)
- Long-session and full-stack evaluations: [2-hour full-stack feature eval (`openbot-eval`)](openbot-eval/README.md), [DevBench](devbench/README.md), and [infra-code-v1](models/infra-code-bench.md)
- Model guides and raw tables: [models/README.md](models/README.md), [GUIDE.md](GUIDE.md), [BENCHMARKS.md](BENCHMARKS.md), and [SAMPLING.md](SAMPLING.md)

## Measured configurations at a glance

All three active models run from one patched Radiance `v2.13.0` binary behind `llama-swap v286`. When vision is active, the image encoder stays in host RAM (`0 B` VRAM) and reduces the context limit slightly to keep zero swap growth on 32 GB of RAM.

| Model and quant | Context (with vision / text-only) | Parallel slots | Code decode | Prose decode | Cold prefill | Cold load | Benchmarks (`infra` / `v1` / `v2`) |
|---|---|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `i6r` KV) | 512K / 590K | 3 | 185 to 221 t/s (379 peak; 218 to 263 3-slot) | 98.4 t/s | 969 t/s (120K) | 3.5 s | 100 / 100 / 100 |
| Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `i4r` KV) | 768K / 890K | 3 | 168 to 271 t/s (286 3-slot) | 92.2 t/s | 969 t/s (120K) | 3.5 s | 100 / 100 / 100 |
| NemoChonk-Nano 95B (`Breadchonk v3.0 37G`, `FP8` KV) | text-only 320K (`IQ2R-XL` 320K w/ vision) | 1 | 115 to 131 t/s | 98.3 t/s | 4,234 to 4,964 t/s | 12.0 s | 100 / 100 / 100 |
| Qwen4-35B-A3B (`StillDeadcode 1215`, `INT8` KV) | 307K (text-only) | 3 | 272 to 283 t/s | 172 to 207 t/s | 8,435 t/s (16K) | 9.6 s | 87 (`T=1.0`) / not run / not run |
| NemoChonk-Nano 95B ExLlamaV3 fallback (`SC2.60bpw`, `Q4` KV) | 256K (text-only) | 2 (at 128K) | 107 to 128 t/s | 106.6 t/s (DevBench) | 1,872 to 2,321 t/s | 31 s | 100 / Feature eval 76.5 |

## How the weights and KV cache are quantized

Quantization shrinks model weights and key-value (KV) cache tensors so they fit in smaller memory. The file names alone can mislead readers, so the list below states the exact precision of each part.

- Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, 16.66 GiB on disk; see [patches/custom-quants/README.md](patches/custom-quants/README.md)) builds on the `dannybastos` `i8head` layout using `nerkyor`'s `Coder393-EfficientThink` weights, `gostar77`'s full 7-projection GPTQ Hessians across all 52 layers, and 4-bit keystone `ffn_down` layers (`blk.0, 1, 50, 51`). That lowered held-out perplexity by 1.34% (1.44% on unseen code, 1.13% on WikiText-2), cut `infra-code-v1` tokens by 18.4%, and lifted `deep-eng-v2` from 95/100 to 100/100. Its `lm_head` and all 39 sliding-window KV rings stay at `INT8`; the 13 global layers use rotated `i6r` or `i4r` KV; embeddings (2.5 GiB), selector codebooks (207 MiB), and `INT8` vision (1.65 GiB) stay in RAM.
- NemoChonk-Nano 95B (`Breadchonk v3.0 37G`, 37.04 GiB on disk, 33.93 GiB loaded text-only) is assembled locally on CPU for `$0` using `rad-convert --reuse`. It combines `chleba`'s `Breadchonk v3.0` dense `INT8` trunk with `danielcherubini`'s `EXPCALIB`-calibrated `u2` `gate_up` experts (`IQ2R-XL`) and `u3`/`u4` `ffn_down` experts (`IQ3R-S`) across 16 of 28 MoE layers (all entry `blk.5–16` and exit `blk.45–66` layers). On identical base weights, it lowered held-out perplexity by 0.33%, lifted `deep-eng-v1` from 97/100 to 100/100, and cut `deep-eng-v1` output tokens by 49.6% (1.82x faster wall time) with 4.0 GiB of RAM free and zero swap. Keep `mm-max-patches: 0` on 32 GB RAM because enabling the 3.11 GiB Pixtral vision tower on this 37.04 GiB build pushes 1.3 GiB into swap.

## Agentic coding results against cloud models

To test whether these local quants stay accurate on multi-file engineering tasks, we ran two open-source benchmarks (`deep-eng-v1` and `deep-eng-v2`) through the full `omp` coding harness (`read`, `grep`, `glob`, `edit`, `write`, and `bash`). Each task creates an isolated git repository with bugs across 6 to 16 files and grades the final repository with hidden executable tests (`go test -race` and Python suites, 104 hidden checks in total, zero language-model judging).

![deep-eng-v2 3D Graphics and Systems Scoreboard](assets/deep-eng-v2-scoreboard.png)

| Model (full `omp` harness) | Hardware | `deep-eng-v1` (7 tasks) | `deep-eng-v2` (6 tasks, 3D + systems) | Combined score | Total wall time | Total turns | Total output tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon (`medium`) | Cloud API | 100 / 100 | 100 / 100 | 200 / 200 | 47.9 m | 125 | 308,251 |
| Muse Glimmer 1.5 30B (`medium`, `Coder393 Calib`) | Local RX 9070 XT 16 GB | 100 / 100\* | 100 / 100 | 200 / 200 | 24.8 m | 207 | 113,405 |
| NemoChonk-Nano 95B (`low`, `Breadchonk 37G`) | Local RX 9070 XT 16 GB | 100 / 100 | 100 / 100\* | 200 / 200 | 49.7 m | 205 | 311,071 |
| DeepSeek v4.1 Flash (`medium`) | Cloud API | 96 / 100 | 100 / 100 | 196 / 200 | 14.9 m | 174 | 329,274 |
| NemoChonk-Nano 95B (`low`, stock `IQ2R-XL`) | Local RX 9070 XT 16 GB | 97 / 100 | 100 / 100 | 197 / 200 | 60.7 m | 218 | 393,001 |
| Muse Glimmer 1.5 30B (`medium`, old `dannybastos`) | Local RX 9070 XT 16 GB | 100 / 100 | 95 / 100 | 195 / 200 | 17.7 m | 212 | 111,797 |

*\*Combined rows pair the new custom quant on the previously imperfect suite (`Coder393 Calib` on `deep-eng-v2` and `Breadchonk 37G` on `deep-eng-v1`) with the earlier 100/100 run on the already-saturated suite.*

Two patterns stand out in the data. First, Gemini 4 Neon still needed about 40% fewer turns (125 vs. 205 and 207) than either local model, which shows stronger first-pass planning. Second, Hessian calibration and targeted post-training closed the remaining accuracy gap on a single 16 GB GPU: `Coder393 Calib` fixed both `render_psnr` and `tco_mutual_recursion` on `deep-eng-v2` using 2.6x to 3.4x fewer output tokens than Neon, DeepSeek, or NemoChonk, while `Breadchonk 37G` fixed Raft Figure-8 on `deep-eng-v1` and cut NemoChonk's wall time by 1.82x (tokens down 49.6%).

## Known limits, drawbacks, and failed experiments

Every local setup on 16 GB of VRAM and 32 GB of RAM comes with hard limits. The list below records every drawback we observed and every optimization we tested and rejected.

- Glimmer recall past 400K tokens: Glimmer 1.5 hits 100% exact multi-needle recall at 350K tokens across `i8`, `i6r`, and `i4r` KV caches, and stays at 2/3 exact recall at 600K (`i6r`). Past 400K to 500K tokens on repetitive history, the 13 global layers dilute attention mass and occasionally swap one distant ID for a neighbor ID. Because those 13 layers use no positional encoding (`NoPE`), higher KV precision (`Q6`/`i8`) and `FP64` RoPE did not remove that ceiling.
- Glimmer cold prefill speed: Glimmer reads uncached prompts at 969 tok/s (about 4.2 minutes for a cold 245K prompt). Cached follow-up turns stay fast (0.15 s to 0.39 s time to first token). When cold prefill speed matters most, use NemoChonk (4,964 tok/s) or Qwen4 (8,435 tok/s).
- NemoChonk reasoning loops and concurrency: Without a reasoning cap, NemoChonk `IQ2R-XL` looped inside `<think>` on a unified-diff task and scored 90/100 on `infra-code-v1`. Setting `thinking-token-budget: 6144` resolved that loop and raised the score to 100/100. On Radiance, NemoChonk runs one active request at a time (`max-num-seqs: 1`), and its 2-bit routed experts carry `0.0494` KLD. If you need 2 parallel slots or lower weight KLD (`0.0155`), use the ExLlamaV3 `SC2.60bpw` fallback.
- Scope limit of `deep-eng-v1` and `deep-eng-v2`: Self-contained repositories of 6 to 16 files with a clear `ISSUE.md` test mathematical and concurrency correctness, not navigation inside 500,000-line legacy codebases. Use our 2-hour [full-stack feature evaluation (`openbot-eval`)](openbot-eval/README.md) and Terminal-Bench runs alongside them.
- Rejected optimization, SculptAttention (`#1650`): slowed 240K prefill by 15% to 20% and broke incremental prefix reuse.
- Rejected runtime, `buun-llama-cpp` on HIP: ran NemoChonk `KFC 2.63bpw` at 20 to 29 tok/s, which is 4.5 times slower than ExLlamaV3.
- Rejected CPU tail on 6-core Ryzen 7600X: decoding 2-bit NemoChonk experts on the CPU slowed generation by 14% compared to PCIe streaming to the GPU.
- Rejected quant, `nemochonk-nano-iq3r-xs-mtp.rad` (41.1 GiB): spilled 4 GiB into system swap on 32 GB of RAM.
- Rejected memory approach, plain RAM paging for dense Glimmer KV: dense attention reads every token at every step, so PCIe bandwidth caps decode below 15 tok/s.

## How to reproduce

1. Read [patches/README.md](patches/README.md) and apply `radiance-2.13.0-glimmer-turbo.patch` and `radiance-2.13.0-glimmer-rotkv.patch` on Radiance `v2.13.0`.
2. Build with `-DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_WITH_FFMPEG=ON`.
3. Copy a starter configuration from `patches/recipes/` (`glimmer-radiance-655k-i6r.yaml`, `glimmer-radiance-976k-i4r.yaml`, `nemochonk-radiance-384k-fp8.yaml`, or `qwen4-radiance-307k.yaml`) and optionally wire them into `recipes/llama-swap.example.yaml`.
4. Run `python3 -B deep-eng/deep_eng_bench.py --self-test` or `python3 -B deep-eng-v2/deep_eng_v2_bench.py --self-test` to confirm your local test environment, then run against your server.

The Radiance repository on Codeberg now requires a Codeberg login. Anonymous requests to `https://codeberg.org/StillDeadcode/radiance` return `404`. Sign in to Codeberg, or configure Codeberg credentials for Git, before you follow the clone command in [patches/README.md](patches/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [patches/](patches/README.md) | RDNA4 (`gfx1201`) patches for Radiance and ExLlamaV3, YAML recipes, Containerfiles, and `llama-swap` example |
| [deep-eng/](deep-eng/README.md) | Open-source `deep-eng-v1` benchmark (7 multi-file systems tasks, 49 hidden checks) |
| [deep-eng-v2/](deep-eng-v2/README.md) | Open-source `deep-eng-v2` benchmark (2 Go 3D graphics engines, VM/GC, LSM-Tree, CRDT, and polyglot monorepo, 55 hidden checks) |
| [models/](models/README.md) | Per-model measurements, tuning notes, and `infra-code-v1` details |
| [openbot-eval/](openbot-eval/README.md) | Two-hour autonomous full-stack feature evaluation (server, desktop, and mobile code in the Openbot app), rubric, and depth logs |
| [devbench/](devbench/README.md) | Interactive multi-turn full-stack agent benchmark and concurrency runs |
| [BENCHMARKS.md](BENCHMARKS.md) | Full repair tables and raw session measurements |
| [GUIDE.md](GUIDE.md) | Hardware-specific setup guidance and reasoning-effort tradeoffs |
| [SAMPLING.md](SAMPLING.md) | Verified sampling and reasoning configurations per model |
| [results/overview.csv](results/overview.csv) | 163 raw benchmark records (checked by `python3 verify.py`) |

Run `python3 verify.py` with Python 3.10 or newer to check all tables, CSV totals, privacy rules, and local links using the standard library.

## Credits and upstream projects

This repository builds on open-source inference engines, pull requests, and community quantizations.

- Engines and tools: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (requires a Codeberg login), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), [`parth-thakre/exl3-rdna4-recipes`](https://github.com/parth-thakre/exl3-rdna4-recipes), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap), [`Niko1221/Strata`](https://github.com/Niko1221/Strata), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).
- Pull request authors ported or combined in `patches/`: `@lazm0` (ExLlamaV3 `#836`), `@dev-gvs` (ExLlamaV3 `#821`), `@Scorpoon` (ExLlamaV3 `#791`, `#813`, `#816`), `@LINCOLN-LCL` (ExLlamaV3 `#837`), `@ErikBAndersen` (Radiance `#1552`, `#1561`), and `@StillDeadcode` and Radiance contributors (`#1685`).
- Quantizers, Hessians, and post-trainers: [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink), [`gostar77`](https://huggingface.co/datasets/gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration), [`chleba`](https://huggingface.co/chleba/breadchonk-nano-95b), [`StillDeadcode`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4), [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance), [`danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-EXL3-3.50bpw-KV8-Abliterated), [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw), and [`theroyallab`](https://huggingface.co/theroyallab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed).

All measurements cover December 2026 on one machine. Raw chat logs, credentials, and host-specific scripts stay outside this repository.
