# Local coding models on one Radeon RX 9070 XT

Measured local coding benchmarks, RDNA4 (`gfx1201`) patches, runtime LoRA guides, and runnable configurations for one desktop PC with a 16 GB AMD Radeon RX 9070 XT, a 6-core Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM running Ubuntu 26.04.1 (Linux HIP). Every run serves one model at a time behind `llama-swap v286` and checks system swap growth so promoted configurations stay at `0.0 MiB` swap.

![Local Coding Benchmarks on One 16 GB RX 9070 XT](assets/rx9070xt-summary.png)

## Test system and methods

All runs execute on one AMD Radeon RX 9070 XT 16 GB (`gfx1201`), a 6-core Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM under Ubuntu 26.04.1 (Linux HIP), serving one model at a time behind `llama-swap v286`. Every benchmark records wall time, decode speed, prefill speed, peak VRAM, and swap growth, and any configuration that spills into swap is rejected.

## Quick links

- Runtime LoRA how-to (Glimmer and Breadchonk, zero reload): [LORA-GUIDE.md](LORA-GUIDE.md)
- Patches and build recipes: [patches/README.md](patches/README.md), [Wave 1 to Wave 3](patches/radiance-wave3/README.md), [Wave 4](patches/radiance-wave4/README.md), and [Wave 5](patches/radiance-wave5/README.md)
- Custom 16 GB + 32 GB `.rad` quants: [patches/custom-quants/README.md](patches/custom-quants/README.md) · [`Coder393 Calib 16.7 GiB`](https://huggingface.co/eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance) · [`Breadchonk v5.0 37 GiB`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v5-DownBoost-37G-Radiance) · [`Breadchonk v4.0 37 GiB`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v4-DownBoost-37G-Radiance)
- Full `n=88` OpenEvals Terminal-Bench 2.1 (`86.4%` Breadchonk v5.0, `80.7%*` Glimmer): [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md)
- True-teacher 7-domain OOD KLD and KV-cache PR `#1743` analysis: [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md)
- Open-source agentic benchmarks: [deep-eng-v1](deep-eng/README.md), [deep-eng-v2](deep-eng-v2/README.md), [2-hour full-stack feature eval (`openbot-eval`)](openbot-eval/README.md), [DevBench](devbench/README.md), and [infra-code-v1](models/infra-code-bench.md)
- One-page reference and tuning docs: [TLDR.md](TLDR.md), [GUIDE.md](GUIDE.md), [BENCHMARKS.md](BENCHMARKS.md), [SAMPLING.md](SAMPLING.md), and [models/README.md](models/README.md)

## Active lineup at a glance

All three primary models run from one patched Radiance `v2.13.0` Wave 5 binary behind `llama-swap v286`. Disk-placed Vision (`#1749`) keeps image encoders on NVMe (`0 B` VRAM, `0 B` idle RAM), and runtime PEFT LoRA (`#1594`) serves `-openuncensored` aliases from the exact same loaded `.rad` weights with zero reload time and `+0.0 MiB` swap.

| Model and quant | Context (with disk Vision) | Parallel slots | Code decode | Cold prefill | Cold load | Benchmarks (`infra` / `TB 2.1` / `v1` / `v2`) |
|---|---|---:|---|---|---:|---|
| NemoChonk-Nano 95B (`Breadchonk v5.0 37G`, `i6r` KV, `heat-decay: 0.90`, + `r=3` LoRA) | 512K native VRAM + disk Pixtral Vision | 1 | 132.2 avg / 154.9 peak (`125.6` w/ LoRA) | 4,074 t/s (32K) / 4,038 t/s (350K) | 13.6 s | 99-100 / `86.4%` (`76/88`) / 100 / 100 |
| Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `i6r` KV, + `r=1` LoRA) | 524K (`#1823` reply-snapshot, `#1859` date pin) | 3 | 230+ avg / 395+ peak (`220` w/ LoRA) | 2,607 t/s (32K) / 2,125+ t/s (120K) | 4.4 s | 100 / `80.7%*` (`71/88`) / 100 / 100 |
| Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `i4r` KV + Quest V2.1 + NoPE `alpha=0.15`, + `r=1` LoRA) | 786K (`3/3` exact at 500K) | 3 | 218+ avg / 352+ peak (`132` at 730K) | 1,975+ t/s (`MALL=1`) | 4.4 s | 91 / - / 100 / 100 |
| Qwen4-35B-A3B (`StillDeadcode 1215`, `INT8` KV) | 307K (text-only) | 3 | 211 to 283+ t/s (`+50%` Wave 5 short-code) | 8,435 t/s (16K) | 6.6 s | 87 (`T=1.0`) / - / - / - |
| NemoChonk-Nano 95B ExLlamaV3 (`SC2.60bpw`, `Q4` KV, `rdna4-lab` + `#755/#794/#798/#788`) | 256K (+ streamed Vision) | 2 (at 128K) | 126.2 avg / 161.9 peak (`156.7 s` `infra-code`) | 4,000 to 4,384 t/s | 75 s | 100 / Feature eval 76.5 |

## Validation: Terminal-Bench 2.1 (`86.4%`) and true-teacher KLD

![RX 9070 XT Quants vs Top OpenEvals TB 2.1 Models](assets/radiance-tb21-vs-openevals.png)

- On the full `n=88` OpenEvals Terminal-Bench 2.1 suite (`Pi`, `xhigh`, `2.5x` limits), `Breadchonk v5.0` (`37.04 GiB`) ran 100% locally on our RX 9070 XT (`512K i6r`) and passed `76 / 88` (`86.4%`, `0` timeouts, `96.6%` cache hit, `11.0 h`), trailing H200 `UD-Q4_K_XL` (`87.5%`) by one task and beating OpenEvals native MXFP4 (`79.5%`) by `+6.9` percentage points. On the same 88 tasks, `Coder393 Calib` Glimmer (`16.66 GiB`) passed `68 / 88` (`77.3%`) on pass 1 and `71 / 88` (`80.7%*`) after a disclosed 2nd pass on only the `7` timed-out tasks. Full tables and Harbor commands live in [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md).
- Against untouched BF16 and native MXFP4 teachers across 7 out-of-distribution domains (`27K+` positions), `Coder393 Calib` cuts mean KLD by `34.3%` (`0.05828` to `0.03832`) vs `dannybastos`, and `Breadchonk 37G` cuts mean KLD by `15.5%` (`0.05242` to `0.04428`) vs `danielcherubini` `IQ2R-XL` with `0 MiB` swap. Rotated `i6r` KV adds only `+0.00088` KL on Glimmer (`524K`) and `+0.00018` KL on Breadchonk (`512K`, beating `fp8`). Full 20-run tables and charts live in [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md).

## Wave 5 highlights and patch progression

Wave 5 rebases ten upstream Radiance pull requests (`#1902`, `#1914`, `#1892`, `#1852`, `#1847`, `#1900`, `#1859`, `#1866`, `#1868`, and `#1881`) plus our 2-file `core/lora` dotted `target_modules` fix onto Wave 4. Fixing the `#1901` expert-prefetch CP-pipe collision (`#1902` and `#1914`), shortlisting `lm_head` with the 2-bit draft head (`#1892`), and setting `heat-decay: 0.90` (`#1900`) lifted live `nemochonk-95b` `infra-code-v1` decode from `100.5` to `132.2 tok/s` (`154.9` peak, `127.3` wall `tok/s`, `0.0 MiB` swap). Full A/B tables live in [patches/radiance-wave5/README.md](patches/radiance-wave5/README.md), [Wave 4](patches/radiance-wave4/README.md), and [Wave 1 to Wave 3](patches/radiance-wave3/README.md).

![Wave 5 highlights](assets/radiance-wave5-highlights.png)

![Stock Radiance v2.13.0 vs. Our Patch Stack](assets/radiance-stock-vs-patched.png)

## How to plug in zero-reload LoRAs (Glimmer and Breadchonk)

Radiance's rotated runtime LoRA loader (PR `#1594` by `@diman8`) attaches PEFT adapters directly to both `IQ4R-S` trellis weights (Glimmer) and `w8a8_fwht128` `INT8` weights (Breadchonk) with no re-quantization and no second model copy. Complete step-by-step commands and YAML snippets live in [LORA-GUIDE.md](LORA-GUIDE.md).

| Adapter alias (zero reload) | Adapter source and size | Extra VRAM | 6-prompt refusals (base -> LoRA) | Measured coding speed and score |
|---|---|---:|---:|---|
| `glimmer-1.5-30b-openuncensored` | [`grumd0` rank-1 PEFT](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA) (`7.5 MB`, `104` `o_proj`/`down_proj` sites) | `10.06 MiB` | `5/6 -> 0/6` | `220.1 tok/s` (`-2.9%` vs base), `1.03 s` live switch |
| `nemochonk-95b-openuncensored` | Generated locally via [`build-breadchonk-openuncensored-lora.py`](patches/recipes/build-breadchonk-openuncensored-lora.py) from `OpenUncensored` `abliteration_edit.safetensors` + local `.rad` (`4.5 MB`, `r=3`, `72` dense writers in blocks `8..35`) | `5.56 MiB` | `5/6 -> 0/6` | `100/100` `infra-code-v1` (`125.6` avg / `154.6` peak `tok/s`), `4,185 tok/s` 44K prefill, `1.34 s` live switch |

1. For Glimmer, download `grumd0`'s two PEFT files and add `aliases`, `max-lora-rank: 2`, and `lora:` under `models.glimmer-1.5-30b` in Radiance YAML.
2. For Breadchonk, download `abliteration_edit.safetensors` and `params.json`, run `patches/recipes/build-breadchonk-openuncensored-lora.py` against your local `.rad` file (takes ~15 seconds on CPU, no 190 GB checkpoint download), and add `aliases`, `max-num-batched-tokens: 3072`, `checkpoint-inside: on`, `max-lora-rank: 4`, and `lora:` to Radiance YAML.
3. Behind `llama-swap`, set `includeAliasesInList: true`, list the `-openuncensored` name under `aliases:`, and omit `useModelName:` so switching between base and LoRA happens on the already-running Radiance process in `0.00 s` (see [patches/recipes/llama-swap.example.yaml](patches/recipes/llama-swap.example.yaml)).

## Agentic coding against cloud models (`deep-eng-v1` and `deep-eng-v2`)

We ran 13 multi-file engineering tasks (`104` hidden executable tests, `go test -race` and Python suites, no LLM judging) through the full `omp` coding harness. Both custom local quants matched Gemini 4 Neon's `200 / 200` score on a single 16 GB GPU (Neon still used about `40%` fewer turns).

![deep-eng-v2 3D Graphics and Systems Scoreboard](assets/deep-eng-v2-scoreboard.png)

| Model (full `omp` harness) | Hardware | `deep-eng-v1` | `deep-eng-v2` | Combined | Wall time | Turns | Output tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemini 4 Neon (`medium`) | Cloud API | 100 / 100 | 100 / 100 | 200 / 200 | 47.9 m | 125 | 308,251 |
| Muse Glimmer 1.5 30B (`Coder393 Calib`) | Local RX 9070 XT 16 GB | 100 / 100\* | 100 / 100 | 200 / 200 | 24.8 m | 207 | 113,405 |
| NemoChonk-Nano 95B (`Breadchonk 37G`) | Local RX 9070 XT 16 GB | 100 / 100 | 100 / 100\* | 200 / 200 | 49.7 m | 205 | 311,071 |
| DeepSeek v4.1 Flash (`medium`) | Cloud API | 96 / 100 | 100 / 100 | 196 / 200 | 14.9 m | 174 | 329,274 |

*\*Pairs each custom quant on the previously imperfect suite with the earlier 100/100 run on the already-saturated suite. Details live in [deep-eng/README.md](deep-eng/README.md) and [deep-eng-v2/README.md](deep-eng-v2/README.md).*

## Known limits and rejected experiments

- Glimmer exact recall ceiling: `RADIANCE_GLIMMER_NOPE_SCALE_ALPHA=0.15` lifts `i4r` multi-needle recall to `3/3` at `350K` and `500K` (`104.5` to `114.0 tok/s`, `+0.0 MiB` swap), but recall drops to `1/3` at `650K` without retraining.
- NemoChonk concurrency: Radiance serves one active request at a time (`max-num-seqs: 1`) on `Breadchonk 37G`. If you need two parallel slots at `128K`, use the ExLlamaV3 `SC2.60bpw` fallback.
- Rejected on 16 GB VRAM + 6-core CPU (full receipts in [Wave 3](patches/radiance-wave3/README.md), [Wave 4](patches/radiance-wave4/README.md), and [Wave 5](patches/radiance-wave5/README.md)): Radiance PR `#1885` single-card `routed_lane` (shrank prefill chunks `3,072 -> 2,048`, `-26.8%` 32K prefill and `-0.4%` to `-1.8%` decode), SculptAttention `#1650` (`-15%` to `-20%` prefill and broke prefix reuse), `buun-llama-cpp` on HIP (`20` to `29 tok/s`), 6-core CPU tail (`-14%`), `IQ3R-XS` `41.1 GiB` (`4 GiB` swap), `tlwu` `d=15` DFlash-2 on NemoChonk (`62` vs `102 tok/s` MTP-3), Quest L2-norm query scoring, and RDNA4 `TH=1` non-temporal loads (`-7.6%` Glimmer / `-3.3%` NemoChonk).

## How to reproduce

1. Sign in to Codeberg (anonymous clones of `StillDeadcode/radiance` return `404`), clone `v2.13.0` (`fdf733d9`), and apply the Wave 1 through Wave 5 patch stack listed in [patches/README.md](patches/README.md).
2. Build with `-DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_WITH_FFMPEG=ON`.
3. Copy a starter YAML from `patches/recipes/` (`breadchonk-37g-radiance-512k-i6r.yaml`, `glimmer-radiance-655k-i6r.yaml`, `glimmer-radiance-976k-i4r.yaml`, or `qwen4-radiance-307k.yaml`), follow [LORA-GUIDE.md](LORA-GUIDE.md) if you want zero-reload OpenUncensored LoRAs, and optionally wire them into `patches/recipes/llama-swap.example.yaml`.
4. Run `python3 -B deep-eng/deep_eng_bench.py --self-test` or `python3 -B deep-eng-v2/deep_eng_v2_bench.py --self-test` before benchmarking your endpoint.

## Repository layout

| Path | Contents |
|---|---|
| [LORA-GUIDE.md](LORA-GUIDE.md) | Step-by-step zero-reload runtime LoRA guide for Glimmer (`grumd0`) and Breadchonk (`OpenUncensored` local `.rad` builder) + `llama-swap` wiring |
| [patches/](patches/README.md) | RDNA4 (`gfx1201`) patches for Radiance ([Wave 1 to 3](patches/radiance-wave3/README.md), [Wave 4](patches/radiance-wave4/README.md), [Wave 5](patches/radiance-wave5/README.md)) and ExLlamaV3, YAML recipes, LoRA builder script, and `llama-swap` example |
| [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md) | Full `n=88` OpenEvals Terminal-Bench 2.1 validation (`86.4%` Breadchonk v5.0, `80.7%*` Glimmer) and local `n=15` TB 2.0 knob ablation |
| [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md) | True-teacher 7-domain OOD KLD (untouched BF16 and MXFP4 teachers, 20 local runs) and KV-cache PR `#1743` analysis |
| [deep-eng/](deep-eng/README.md) · [deep-eng-v2/](deep-eng-v2/README.md) | Open-source agentic coding suites (13 multi-file repos, 104 hidden executable checks) |
| [openbot-eval/](openbot-eval/README.md) · [devbench/](devbench/README.md) | Two-hour full-stack feature evaluation (`openbot-eval`) and multi-turn full-stack agent benchmark (`devbench`) |
| [models/](models/README.md) · [GUIDE.md](GUIDE.md) · [BENCHMARKS.md](BENCHMARKS.md) · [SAMPLING.md](SAMPLING.md) | Per-model tuning notes, `infra-code-v1` details, raw repair tables, and verified sampling configurations |
| [results/overview.csv](results/overview.csv) | 163 raw benchmark records (checked by `python3 verify.py`) |

Run `python3 verify.py` with Python 3.10 or newer to check all tables, CSV totals, privacy rules, and local links using the standard library.

## License

All original work in this repository (documentation, benchmark harnesses, recipes, measurement data, charts, scripts, and our original patches across all commits including `03840be`) is dual-licensed under MIT No Attribution (`MIT-0`) or Apache License 2.0 (`Apache-2.0`), at your option. See [LICENSE](LICENSE) and [LICENSE-APACHE](LICENSE-APACHE).

Rebased or bundled upstream pull requests under `patches/` remain under their upstream project licenses (`Apache-2.0` for `StillDeadcode/radiance`, `MIT` for `turboderp-org/exllamav3`). See the file-by-file license and provenance table in [patches/README.md](patches/README.md) before redistributing binaries.

## Credits and upstream projects

- Engines and tools: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0, requires Codeberg login), [`rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (MIT), [`parth-thakre/rdna4-lab`](https://github.com/parth-thakre/rdna4-lab) (MIT), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) (MIT), [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT).
- Pull request authors, adapter authors, and issue reporters: `@StillDeadcode` and Radiance contributors, `@ErikBAndersen` (Radiance `#1552`, `#1561`, `#1657`, `#1743`, `#1745`, `#1767`, `#1781`, `#1782`, `#1783`, `#1790`, `#1804`, `#1821`, `#1823`, `#1847`, `#1852`, `#1859`, `#1866`, `#1892`, `#1914`, `#1917`), `@Hermsi1337` (`#1730`, `#1868`, `#1885`, `#1902`, issue `#1901`), `@diman8` (`#1594` rotated runtime LoRA, `#1602`), `@davetha` (`#1900`), `@eniga` (`#1881`), `@grumd0` (`Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA`), `OpenUncensored` (`NemoChonk-Nano-95B-A7B-Uncensored` and `Muse-Glimmer-1.5-30B-Uncensored`), `@gostar` (`#1796`, `#1798`, `#1799`, `TP4-Lab`), `@rescbr` (`#1749`, `#1807`), `@meeow` (`#1685`, `#1752`), `@NeuralNotwerk` (`#1699`), `@xominous` (`#1566`), `@demilenos` (`#1675`), `@gregnetau` (`#1673`), `@Sergey7210` (`#1751`), `@Hero422` (`#1761`), `@rexnode` (issue `#1656`), `@VolBog` (issue `#1573`), `@tlwu`, `@lazm0` (ExLlamaV3 `#836`), `@dev-gvs` (`#821`), `@Scorpoon` (`#755`, `#791`, `#794`, `#798`, `#813`, `#816`), `@7reus` (`#788`), and `@LINCOLN-LCL` (`#837`).
- Repository issue contributors: `@KilluaHatake` (Abhishek Singh, issue `#1`), `@udf` (Samara, issue `#2`), and `@parth-thakre` (Parth Thakre, issue `#3`).
- Quantizers, Hessians, and post-trainers: [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink), [`gostar77`](https://huggingface.co/datasets/gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration), [`chleba`](https://huggingface.co/chleba/breadchonk-nano-95b), [`StillDeadcode`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4), [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance), [`danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-EXL3-3.50bpw-KV8-Abliterated), [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw), and [`theroyallab`](https://huggingface.co/theroyallab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed).

All measurements cover December 2026 on one machine. Raw chat logs, credentials, and host-specific scripts stay outside this repository.
