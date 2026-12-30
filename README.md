# Local coding models on one Radeon RX 9070 XT

This repository holds measured local coding benchmarks, build patches, and runnable configurations for one desktop PC with a 16 GB AMD Radeon RX 9070 XT (`gfx1201`), a 6-core Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM running Ubuntu 26.04.1 (Linux HIP). Every run loads one model at a time and checks system swap usage so results stay inside physical VRAM and RAM.

![Local Coding Benchmarks on One 16 GB RX 9070 XT](assets/rx9070xt-summary.png)

## Test system and methods

All measurements run on one desktop PC with an AMD Radeon RX 9070 XT 16 GB (`gfx1201`), a 6-core AMD Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM running Ubuntu 26.04.1 with Linux HIP. Only one language model runs at a time behind `llama-swap v286`. Every benchmark records wall-clock time, decode speed, prefill speed, peak VRAM, and system swap growth, and any configuration that spills into swap is marked as rejected.

## Quick links

- Recipes and kernel patches: [patches/README.md](patches/README.md), [Radiance Wave 1 to Wave 3](patches/radiance-wave3/README.md), [Wave 4](patches/radiance-wave4/README.md), and [Wave 5](patches/radiance-wave5/README.md)
- True-teacher KLD (untouched BF16 and native MXFP4 teachers across 7 OOD domains) and KV-cache PR `#1743` analysis: [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md)
- Full `n=88` OpenEvals Terminal-Bench 2.1 (`80.7%*` / `71/88` on 2nd pass for timeouts; `77.3%` pass 1) and local `n=15` TB 2.0 validation: [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md)
- Custom 16 GB VRAM + 32 GB RAM quants (how we built them and prebuilt Hugging Face `.rad` downloads): [patches/custom-quants/README.md](patches/custom-quants/README.md) · [`Coder393 Calib 16.7 GiB`](https://huggingface.co/eumesmobernas/Muse-Glimmer-1.5-30B-Coder393-IQ4R-S-V4-Calib-Radiance) · [`Breadchonk v4.0 37 GiB`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v4-DownBoost-37G-Radiance) · [`Breadchonk v3.0 37 GiB`](https://huggingface.co/eumesmobernas/Breadchonk-Nano-95B-v3-DownBoost-37G-Radiance)
- One-page quick reference: [TLDR.md](TLDR.md)
- Open-source agentic benchmarks: [deep-eng-v1](deep-eng/README.md) and [deep-eng-v2](deep-eng-v2/README.md)
- Long-session and full-stack evaluations: [2-hour full-stack feature eval (`openbot-eval`)](openbot-eval/README.md), [DevBench](devbench/README.md), and [infra-code-v1](models/infra-code-bench.md)
- Model guides and raw tables: [models/README.md](models/README.md), [GUIDE.md](GUIDE.md), [BENCHMARKS.md](BENCHMARKS.md), and [SAMPLING.md](SAMPLING.md)

## Measured configurations at a glance

All three active models run from one patched Radiance `v2.13.0` Wave 5 binary behind `llama-swap v286`. With PR `#1749` (`vision-tower-placement: disk`, by `@rescbr`), both Glimmer and NemoChonk keep their image encoders on NVMe (`0 B` VRAM and `0 B` idle RAM), load them on demand for image requests, and release host RAM afterward with `+0.0 MiB` swap across live hotswaps. Wave 5 fixes the `#1901` expert-prefetch CP-pipe stall (`#1902` and `#1914`), adds 2-bit draft-head `lm_head` shortlisting across all three models (`#1892`), speeds up Glimmer sliding-window prefill (`#1847`), keeps Glimmer chats cached past midnight (`#1859`), and enables `heat-decay: 0.90` (`#1900`) on NemoChonk.

| Model and quant | Context (with disk vision) | Parallel slots | Code decode | Prose decode | Cold prefill | Cold load | Benchmarks (`infra` / `chat` / `v1` / `v2`) |
|---|---|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `i6r` KV) | 524K (`#1823` reply-snapshot, `#1859` date pin) | 3 | 230+ avg / 395+ peak (`+3.5%` Wave 5 `#1892`) | 126.1 t/s (`+3.7%`) | 2,607 t/s (32K, `+6.1%`) / 2,125+ t/s (120K) | 4.4 s | 100 / 120 / 100 / 100 |
| Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, `i4r` KV + Quest V2.1 + NoPE `alpha=0.15`) | 786K (`3/3` at 500K) | 3 | 218+ avg / 352+ peak (`109 t/s` at 500K, `132 t/s` at 730K) | 95+ t/s | 1,975+ t/s (`MALL=1`) | 4.4 s | 91 / 116 / 100 / 100 |
| NemoChonk-Nano 95B (`Breadchonk v5.0 37G`, `i6r` KV + `copyless-residents` + `heat-decay: 0.90`) | 512K native VRAM + disk Pixtral Vision | 1 | 132.2 avg / 154.9 peak (`127.3` wall t/s, `+31.5%` Wave 5) | 97.8 t/s (`+27.1%`) | 4,074 t/s (32K) / 4,038 t/s (350K) | 13.6 s | 99 to 100 (`high`) / TB 2.1 `86.4%` (`76/88`) / 100 / 100 |
| Qwen4-35B-A3B (`StillDeadcode 1215`, `INT8` KV) | 307K (text-only) | 3 | 211 to 283+ t/s (`+50.1%` Wave 5 short-code) | 181.5 to 207+ t/s (`+12.4%`) | 8,435 t/s (16K) | 6.6 s | 87 (`T=1.0`) / not run / not run |
| NemoChonk-Nano 95B ExLlamaV3 (`SC2.60bpw`, `Q4` KV, `rdna4-lab` + `#755/#794/#798/#788`) | 256K (+ streamed Vision) | 2 (at 128K) | 126.2 avg / 161.9 peak (`156.7 s` `infra-code-v1`) | 118.3 t/s | 4,000 to 4,384 t/s | 75 s | 100 / Feature eval 76.5 |

## Terminal-Bench 2.1 (full n=88) and true-teacher KLD validation

To measure quantization quality directly against untouched teachers and against datacenter leaderboard scores, we ran two full validation studies on our custom `16.66 GiB` Glimmer and `37.04 GiB` Breadchonk `.rad` builds.

### Full `n=88` OpenEvals Terminal-Bench 2.1 (`Pi`, `xhigh`, `2.5x` time limits)

![RX 9070 XT Quants vs Top OpenEvals TB 2.1 Models](assets/radiance-tb21-vs-openevals.png)

![Terminal-Bench 2.1 and 2.0 Validation](assets/radiance-terminal-bench-20.png)

- On the exact OpenEvals Terminal-Bench 2.1 suite (`harborframework/terminal-bench-2.1@3e235df`, `88` tasks, `0` infra errors), our `37.04 GiB` **`Breadchonk v5.0`** build (`eumesmobernas/Breadchonk-Nano-95B-v5-DownBoost-37G-Radiance`) ran 100% locally on one RX 9070 XT and 32 GB of RAM (`-n 1`, `--override-cpus 6`, `512K i6r`) and passed **`76 / 88` (`86.4%`, `95%` Wilson CI `77.7%` to `92.0%`, `0` agent timeouts, `96.6%` prefix cache hit, `11.0 h` wall)**. That trails datacenter H200 `NemoChonk-Nano-95B UD-Q4_K_XL` (`87.5%`) by one task and beats OpenEvals native MXFP4 (`79.5%`) by `+6.9` percentage points.
- On the same `88`-task suite, our `16.66 GiB` calibrated Glimmer build passed `68 / 88` (`77.3%`, `7` timeouts) on pass 1 and **`71 / 88` (`80.7%*`, `95%` CI `71.2%` to `87.6%`, `2` timeouts, `93.7%` cache hits)** after a disclosed 2nd pass on only those `7` timed-out tasks locally on our RX 9070 XT (`-n 1`, `--override-cpus 8`). Across all `116` rows in OpenEvals `tb21.json`, `80.7%*` ties `Muse-Glimmer-1.5-30B Q8_0` (`~32 GB`, H200) and `Ora 2.5bpw` (`~12 GB`, QAD/RCO).
- Both builds quantize fine-tunes (`chleba/breadchonk-nano-95b` `v5.0` and `Coder393-EfficientThink`). Full provenance (including hydrating `7` un-fetched Git-LFS verifier stubs and `2` Debian 11 `archive.debian.org` fallbacks on `Breadchonk v5.0`, plus the Glimmer timeout pass-2 split), tables, and Harbor commands live in [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md).

### True-teacher KLD against untouched BF16 and native MXFP4 teachers

![True-Teacher KLD Validation](assets/radiance-true-teacher-kld.png)

- Recording all four untouched teachers on a patched `gfx942` MI300X (`7` out-of-distribution domains, `27,422` to `27,775` positions) and scoring `20` local RX 9070 XT runs showed that our `16.66 GiB` calibrated Glimmer build cuts mean KLD by **`34.3%`** (`0.05828` to `0.03832`) and median KLD by **`56.5%`** compared with `dannybastos` (`16.61 GiB`), winning `7 / 7` domains with `0` sure-position flips on agent and coding domains.
- Our `37.04 GiB` `Breadchonk-37G` build cuts mean KLD by **`15.5%`** (`0.05242` to `0.04428`) and p99 tail error by **`21.8%`** compared with `danielcherubini` `IQ2R-XL` (`34.71 GiB`), winning `7 / 7` domains with `0 MiB` swap. Local `$0` repacks (`rad-convert --reuse --changed`, `88` Shard-1 BF16 tensors) lowered out-of-distribution perplexity from `2.7076` (`v3.0`) to `2.6667` (`v4.0`) to **`2.6562` (`v5.0`, `186` seconds; `2.6567` with production `512K i6r` KV)**.
- Moving from `bf16` KV cache to 6-bit Hadamard-rotated `i6r` KV adds only `+0.00088` KL on Glimmer (`524K`) and `+0.00018` KL on Breadchonk (`512K`, beating `fp8` KV). Full 20-run tables and per-domain breakdowns live in [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md).

## Wave 5 highlights: fixing issue `#1901`, 2-bit `lm_head` scan, and fast post-prefill decode

Wave 5 rebases ten upstream Radiance pull requests (`#1902`, `#1914`, `#1892`, `#1852`, `#1847`, `#1900`, `#1859`, `#1866`, `#1868`, and `#1881`) onto our `v2.13.0` Wave 4 stack. Fixing the `#1901` expert-prefetch CP-pipe stall (`#1902` and `#1914`), adding the 2-bit draft-head `lm_head` shortlist (`#1892`), and setting `heat-decay: 0.90` (`#1900`) raised live `nemochonk-95b` `infra-code-v1` speed from `100.5` to `132.2 tok/s` average decode (`154.9 tok/s` peak, `127.3` wall `tok/s`, `99/100` in `110.1 s`, `0.0 MiB` swap), matching ExLlamaV3 wall throughput while keeping `512K` native `i6r` KV, disk Pixtral Vision, and uncapped `high` reasoning. Full sequential A/B tables, GPU selftest receipts, and why we rejected PR `#1885` on 16 GB VRAM live in [patches/radiance-wave5/README.md](patches/radiance-wave5/README.md).

![Wave 5 highlights: NemoChonk #1901 recovery and heat-decay 0.90, live infra-code-v1 jump, Glimmer #1847 SWA prefill and #1892 2-bit head, and Qwen4 speedup](assets/radiance-wave5-highlights.png)

| Model (`T=0.0` sequential A/B, `0.0 MiB` swap) | Metric | Wave 4 baseline | Wave 5 promoted | Change |
|---|---|---:|---:|---:|
| NemoChonk-Nano 95B (`512K i6r`, `heat-decay: 0.90`) | Code / Prose decode (`512` tok) | 73.6 / 76.9 t/s | 96.7 / 97.8 t/s | +31.4% / +27.1% |
| NemoChonk-Nano 95B (`512K i6r`, `heat-decay: 0.90`) | Post-32K / Follow-up decode | 65.8 / 81.4 t/s | 89.6 / 101.5 t/s | +36.2% / +24.7% |
| NemoChonk-Nano 95B (`llama-swap`, `high`, `32K`) | Live `infra-code-v1` decode / wall | 100.5 / 92.4 t/s | 132.2 / 127.3 t/s | +31.5% / +37.8% |
| Muse Glimmer 1.5 30B (`524K i6r`, bit-exact) | 32K cold prefill / Code / Prose | 2,458 / 117.3 / 121.6 t/s | 2,602 / 121.4 / 126.1 t/s | +5.9% / +3.5% / +3.7% |
| Qwen4-35B-A3B (`307K i8`, bit-exact) | Code / Prose decode (`512` tok) | 140.6 / 161.5 t/s | 211.0 / 181.5 t/s | +50.1% / +12.4% |

## Wave 4 highlights: multi-turn cache, 500K recall, and 95B prefill

Wave 4 adds six upstream Radiance PRs (`#1804`, `#1821`, `#1783`, `#1823`, `#1699`, `#1807`), inference-time NoPE softmax scaling for Glimmer's 13 global layers, `copyless-residents: true` for NemoChonk, and a rebased ExLlamaV3 `rdna4-lab` stack with PRs `#755`, `#794`, `#798`, and `#788`. Full patch diffs, licensing details, and credits live in [patches/radiance-wave4/README.md](patches/radiance-wave4/README.md) and [patches/README.md](patches/README.md).

![Wave 4 highlights: multi-turn reply-snapshot, 500K NoPE exact recall, matched real-corpus 95B prefill, and NemoChonk infra-code-v1 wall time](assets/radiance-wave4-highlights.png)

### Matched real-corpus 95B cold prefill (client wall TTFT)

Measured on the same fixed Python, Markdown, and C++ corpus at `32K`, `128K`, and `250K` prompt tokens on 16 GB VRAM and 32 GB RAM (`+0.0 MiB` swap growth on both engines).

| Depth | Radiance Wave 4 NemoChonk (`Breadchonk 37G`, 512K `i6r`) | ExLlamaV3 Wave 4 NemoChonk (`SC2.60bpw`, 256K `Q4`, `CHUNK=12288`) | Difference |
|---|---:|---:|---|
| 32K | 4,005.6 t/s (8.18 s) | 4,196.8 t/s (7.81 s) | ExLlamaV3 +4.8% |
| 128K | 3,890.7 t/s (33.68 s) | 4,383.7 t/s (29.90 s) | ExLlamaV3 +12.7% (`2.24x` over v1.7.5) |
| 250K | 3,744.4 t/s (68.20 s) | 4,146.0 t/s (61.60 s) | ExLlamaV3 +10.7% (-6.6 s) |

### Glimmer 1.5 long-context multi-needle recall (`i4r`, 16 GB VRAM)

A 12-line `libr4d` log-length temperature scale (`RADIANCE_GLIMMER_NOPE_SCALE_ALPHA=0.15`, `L0=131072`) on Glimmer's 13 NoPE global layers counters softmax dilution at `500K` tokens with zero retraining and `+0.0 MiB` swap growth. `RADIANCE_GLIMMER_QUEST_MIN_CTX=393216` keeps dense attention through `384K`, and `RADIANCE_GLIMMER_QUEST_PAGE_TILES=4` keeps 64-token Quest pages past `512K`.

| Configuration (`glimmer-1.5-30b-1m`, `i4r`) | Context | Exact Fieldpost hits | Decode speed | Prefill speed | Swap delta |
|---|---:|---:|---:|---:|---:|
| Dense + `QUEST_MIN_CTX=393216` | 350,758 | 3/3 (100%) | 122.8 t/s | 1,465.8 t/s | 0.0 MiB |
| Dense baseline (`alpha=0.00`) | 500,754 | 2/3 (miss) | 90.9 t/s | 1,229.0 t/s | 0.0 MiB |
| Dense `alpha=0.15` | 500,754 | 3/3 (100%) | 109.0 t/s (+19.9%) | 1,227.6 t/s | 0.0 MiB |
| Dense `alpha=0.30` | 500,754 | 3/3 (100%) | 114.0 t/s (+25.4%) | 1,226.8 t/s | 0.0 MiB |
| Quest V2.1 + `alpha=0.15` | 500,754 | 3/3 (100%) | 104.5 t/s | 1,226.9 t/s | 0.0 MiB |
| Dense / Quest (`PAGE_TILES=4`) + `alpha=0.15` | 650,750 | 1/3 (ceiling) | 99.4 to 106.3 t/s | 1,062.8 t/s | 0.0 MiB |

## Stock Radiance v2.13.0 vs. our patch stack

Stock Radiance `v2.13.0` runs Muse Glimmer 1.5 with linear speculative decoding (`134.8 t/s` on our 8-request coding suite), `i8` global KV (`~450K` max context), and `969 t/s` 120K cold prefill, while NemoChonk-Nano 95B stops at `320K` native VRAM (`FP8` KV, `53.3 t/s` at 216K). Each patch layer adds a measured gain on the same 16 GB RX 9070 XT and 32 GB RAM machine while keeping `+0.0 MiB` swap growth and `0` PR `#1743` sure-position flips.

![Stock Radiance v2.13.0 vs. Our Patch Stack](assets/radiance-stock-vs-patched.png)

![Wave 3 KLD and Throughput Comparison](assets/radiance-wave3-kld.png)

Full patch explanations, GPU oracle test counts, and rejected experiments live in [patches/radiance-wave3/README.md](patches/radiance-wave3/README.md). The four-domain out-of-distribution KLD and PR `#1743` sure-position overturn study lives in [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md).

## How the weights and KV cache are quantized

Quantization shrinks model weights and key-value (KV) cache tensors so they fit in smaller memory. The file names alone can mislead readers, so the list below states the exact precision of each part.

- Muse Glimmer 1.5 30B (`Coder393 Calib i8head`, 16.66 GiB on disk; see [patches/custom-quants/README.md](patches/custom-quants/README.md)) builds on the `dannybastos` `i8head` layout using `nerkyor`'s `Coder393-EfficientThink` weights, `gostar77`'s full 7-projection GPTQ Hessians across all 52 layers, and 4-bit keystone `ffn_down` layers (`blk.0, 1, 50, 51`). That lowered held-out perplexity by 1.34% (1.44% on unseen code, 1.13% on WikiText-2), cut `infra-code-v1` tokens by 18.4%, and lifted `deep-eng-v2` from 95/100 to 100/100. Its `lm_head` and all 39 sliding-window KV rings stay at `INT8`; the 13 global layers use rotated `i6r` or `i4r` KV; embeddings (2.5 GiB), selector codebooks (207 MiB), and `INT8` vision (1.65 GiB) stay in RAM.
- NemoChonk-Nano 95B (`Breadchonk v3.0 37G`, 37.04 GiB on disk, 33.93 GiB loaded text-only) is assembled locally on CPU for `$0` using `rad-convert --reuse`. It combines `chleba`'s `Breadchonk v3.0` dense `INT8` trunk with `danielcherubini`'s `EXPCALIB`-calibrated `u2` `gate_up` experts (`IQ2R-XL`) and `u3`/`u4` `ffn_down` experts (`IQ3R-S`) across 16 of 28 MoE layers (all entry `blk.5–16` and exit `blk.45–66` layers). On identical base weights, it lowered held-out perplexity by 0.33%, lifted `deep-eng-v1` from 97/100 to 100/100, and cut `deep-eng-v1` output tokens by 49.6% (1.82x faster wall time) with 4.0 GiB of RAM free and zero swap. With Wave 3 (`vision-tower-placement: disk` from PR `#1749` and `host-pool-mib: 21504`), the 3.11 GiB Pixtral vision tower now loads from NVMe on demand with `0 B` VRAM, `0 B` idle RAM, and `+0.0 MiB` swap (previously, RAM-resident vision pushed 1.3 GiB into swap).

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

- Glimmer recall past 500K tokens: with `RADIANCE_GLIMMER_NOPE_SCALE_ALPHA=0.15` on the 13 global NoPE layers, Glimmer 1.5 (`i4r`) now hits 3/3 (100%) exact multi-needle Fieldpost recall at 350K and 500K tokens (`104.5` to `114.0 t/s`, `+0.0 MiB` swap). At 650K tokens, exact recall drops to 1/3 (`99.4` to `106.3 t/s`, with `QUEST_PAGE_TILES=4` preventing coarse 128-token page loops), marking 500K as the inference-only exact-recall ceiling without retraining.
- Glimmer cold prefill speed: Wave 3 (`max-num-batched-tokens: 1024`, fused rotated KV store, and `RADIANCE_I4R_PREFILL_FP8=1`) lifted 120K cold prefill from 969 tok/s to 2,125.4 tok/s (2.19x) and 350K cold prefill from 1,041 tok/s to 1,474.5 tok/s. PR `#1781` also keeps interior checkpoints so resuming a 43K partial prefix inside an 87K prompt drops from 10.33 s to 0.23 s (44.8x). When even faster cold prefill matters most, use NemoChonk (4,026 to 4,964 tok/s) or Qwen4 (8,435 tok/s).
- NemoChonk reasoning loops and concurrency: Without a reasoning cap, NemoChonk `IQ2R-XL` looped inside `<think>` on a unified-diff task and scored 90/100 on `infra-code-v1`. Setting `thinking-token-budget: 6144` resolved that loop and raised the score to 100/100. On Radiance, NemoChonk runs one active request at a time (`max-num-seqs: 1`), and its 2-bit routed experts carry `0.0494` KLD. If you need 2 parallel slots or lower weight KLD (`0.0155`), use the ExLlamaV3 `SC2.60bpw` fallback.
- Scope limit of `deep-eng-v1` and `deep-eng-v2`: Self-contained repositories of 6 to 16 files with a clear `ISSUE.md` test mathematical and concurrency correctness, not navigation inside 500,000-line legacy codebases. Use our 2-hour [full-stack feature evaluation (`openbot-eval`)](openbot-eval/README.md) and Terminal-Bench runs alongside them.
- Rejected optimization, SculptAttention (`#1650`): slowed 240K prefill by 15% to 20% and broke incremental prefix reuse.
- Rejected runtime, `buun-llama-cpp` on HIP: ran NemoChonk `KFC 2.63bpw` at 20 to 29 tok/s, which is 4.5 times slower than ExLlamaV3.
- Rejected CPU tail on 6-core Ryzen 7600X: decoding 2-bit NemoChonk experts on the CPU slowed generation by 14% compared to PCIe streaming to the GPU.
- Rejected quant, `nemochonk-nano-iq3r-xs-mtp.rad` (41.1 GiB): spilled 4 GiB into system swap on 32 GB of RAM.
- Rejected memory approach, plain RAM paging for dense Glimmer KV: dense attention reads every token at every step, so PCIe bandwidth caps decode below 15 tok/s.
- Rejected Wave 3 through Wave 5 experiments (documented in [patches/radiance-wave3/README.md](patches/radiance-wave3/README.md), [patches/radiance-wave4/README.md](patches/radiance-wave4/README.md), and [patches/radiance-wave5/README.md](patches/radiance-wave5/README.md)): PR `#1885` single-card NemoChonk `routed_lane` (pushed our 16 GB activation arena past `1/8` of VRAM, shrinking the prefill chunk from `3,072` to `2,048` and slowing 32K prefill by `-26.8%` from `4,009` to `2,935 t/s` while also slowing decode `-0.4%` to `-1.8%`), pre-mixer GPU SDMA expert prefetch (`p2-nemo-xp`, 33% slower), TensorFold and `tlwu` `d=15` DFlash-2 on NemoChonk (`62.0` vs `102.2 t/s` MTP-3), Quest L2-normalized query scoring (regressed recall at 500K to 650K), Glimmer `i6r` 2-slot/512-batch (`-15.6%` 350K prefill and still rejected 500K), Qwen4 `prefix-resume: nearest` (`7.72` vs `7.27 s` baseline), NemoChonk `xprefetch` `kXpSlots=4` (prefetch accuracy dropped `58.5%` to `52.1%`, `-0.5%` decode), and RDNA4 ISA tests on `libr4d` (`TH=1 NT` `-7.6%` Glimmer / `-3.3%` NemoChonk from L0/L1 bypass; `TH=5 RT_NT` and `v_dual_and_b32` VOPD within `+/-0.7%` because both kernels are bandwidth-bound).

## Next steps and open improvements

These six follow-up items target the remaining hardware bottlenecks on 16 GB VRAM and 32 GB RAM. Each item will only merge if local RX 9070 XT A/B benchmarks prove a net gain with zero swap growth and zero PR `#1743` sure-position regressions.

1. Glimmer `lm_head` `i8` to `IQR-6` (`TB=6`) check: `lm_head` currently uses roughly `1.01 GiB` of VRAM at `INT8`. Packing it to 6-bit rotated `IQR-6` with zero cloud cost (`rad-convert --reuse`) frees roughly `336 MiB` of VRAM (room for roughly `68K` more `i6r` tokens or `100K` more `i4r` tokens) and saves about `0.5` to `0.6 ms` per 15-node DFlash-2 verify pass, gated on KLD and `#1743` sure-position flips against `i8head`.
2. NemoChonk `ffn_down_exps` promotion into freed RAM: PR `#1749` disk Vision and `host-pool-mib: 21504` leave roughly `4.6 GiB` of free host RAM. Promoting 4 to 8 additional middle MoE layers from `u2` to `u3`/`u4` via local `rad-convert --reuse` (on top of the 16/28 promoted layers in `Breadchonk 37G`) adds `1.5` to `2.5 GiB` while staying at `+0.0 MiB` swap.
3. Asynchronous device-side NemoChonk expert prefetch: our `p2-nemo-xp` patch was bit-exact but ran 33% slower because copying router expert IDs back to the CPU stalled the mixer. Triggering PCIe expert prefetch from GPU memory through an asynchronous device-side ring without a host barrier can reclaim that PCIe overlap at 256K to 512K context.
4. Glimmer `MALL` chunk-size sweep: `RADIANCE_IQR_PREFILL_MALL=1` currently uses ten 28 MB chunks, which frees `+220 MiB` of VRAM at a `-7.1%` cost on 120K prefill (`1,975` vs `2,125 t/s`). Sweeping 48 to 56 MB chunks (4 to 5 chunks inside the 64 MB Infinity Cache) can keep most of the VRAM gain while recovering near-`2,125 t/s` prefill speed.
5. Glimmer `500K` to `750K` recall with per-layer Quest budgets: Quest V2.1 already lifts `730K` decode to `132.1 t/s` (`+45%`), and `128`-token pages scored `3/3` at `500K` where `64`-token pages scored `1/3`. Adding a per-layer top-k budget (higher `topk` on retrieval-heavy NoPE layers) and auto-enabling Quest only above `384K` tokens can preserve `3/3` recall at `350K` and lift `500K` to `730K` recall from one setting.
6. Upstream engine watchlist: track Radiance PR `#1630` (`kv-dcp` dynamic context pruning) and Strata's public `GSQ-2.75` (`31.71 GiB`) release plus any HIP port of `NCX_IDX_I8=1` (`#11037`).

## How to reproduce

1. Read [patches/README.md](patches/README.md) and apply `radiance-2.13.0-glimmer-turbo.patch`, `radiance-2.13.0-glimmer-rotkv.patch`, `patches/radiance-wave3/00a-pr-1561-autochunk-checkpoint-inside.patch`, `patches/radiance-wave3/00b-pr-1685-dsa-score8-prefill.patch`, `patches/radiance-wave3/radiance-2.13.0-wave3-full.patch`, `patches/radiance-wave3/07-pr-1790-pixtral-resize.patch`, `patches/radiance-wave4/radiance-2.13.0-wave4-delta.patch`, and `patches/radiance-wave5/radiance-2.13.0-wave5-delta.patch` on Radiance `v2.13.0`.
2. Build with `-DRAD_WITH_HIP=ON -DRAD_GPU_TARGETS=gfx1201 -DRAD_WITH_FFMPEG=ON`.
3. Copy a starter configuration from `patches/recipes/` (`glimmer-radiance-655k-i6r.yaml`, `glimmer-radiance-976k-i4r.yaml`, `nemochonk-radiance-384k-fp8.yaml`, or `qwen4-radiance-307k.yaml`) and optionally wire them into `recipes/llama-swap.example.yaml`.
4. Run `python3 -B deep-eng/deep_eng_bench.py --self-test` or `python3 -B deep-eng-v2/deep_eng_v2_bench.py --self-test` to confirm your local test environment, then run against your server.

The Radiance repository on Codeberg now requires a Codeberg login. Anonymous requests to `https://codeberg.org/StillDeadcode/radiance` return `404`. Sign in to Codeberg, or configure Codeberg credentials for Git, before you follow the clone command in [patches/README.md](patches/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [patches/](patches/README.md) | RDNA4 (`gfx1201`) patches for Radiance ([Wave 1 to Wave 3](patches/radiance-wave3/README.md), [Wave 4](patches/radiance-wave4/README.md), and [Wave 5](patches/radiance-wave5/README.md)) and ExLlamaV3, YAML recipes, Containerfiles, and `llama-swap` example |
| [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md) | True-teacher 7-domain OOD KLD (untouched BF16 & native MXFP4 teachers, 20 local RX 9070 XT runs) plus KV-cache PR `#1743` sure-position overturn analysis |
| [TERMINAL-BENCH-20.md](TERMINAL-BENCH-20.md) | Full `n=88` OpenEvals Terminal-Bench 2.1 validation (`80.7%*` / `71/88` on 2nd pass for timeouts; `77.3%` pass 1), vs top OpenEvals model families, and local `n=15` TB 2.0 knob ablation |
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

## License

All original work in this repository (including documentation, benchmark harnesses, recipes, measurement data, charts, scripts, and our original patches across all commits including `03840be`) is dual-licensed under MIT No Attribution (`MIT-0`) or Apache License 2.0 (`Apache-2.0`), at your option. See [LICENSE](LICENSE) and [LICENSE-APACHE](LICENSE-APACHE).

Rebased or bundled upstream pull requests under `patches/` remain under their upstream project licenses (`Apache-2.0` for `StillDeadcode/radiance` pull requests and `MIT` for `turboderp-org/exllamav3` pull requests). See the file-by-file license and provenance table in [patches/README.md](patches/README.md) before you redistribute binaries.

## Credits and upstream projects

This repository builds on open-source inference engines, pull requests, issue reports, and community quantizations.

- Engines and tools: [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0, requires a Codeberg login), [`rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni) (`tlwu` readout-tap reference), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3) (MIT), [`parth-thakre/rdna4-lab`](https://github.com/parth-thakre/rdna4-lab) (MIT, formerly `exl3-rdna4-recipes`), [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) (MIT), [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT), and [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT).
- Pull request authors and issue reporters ported, combined, or referenced in `patches/`: `@StillDeadcode` and Radiance contributors (Radiance `v2.13.0` engine and `libr4d`), `@ErikBAndersen` (Radiance `#1552`, `#1561`, `#1657`, `#1743`, `#1745`, `#1767`, `#1781`, `#1782`, `#1783`, `#1790`, `#1804`, `#1821`, `#1823`, `#1847`, `#1852`, `#1859`, `#1866`, `#1892`, `#1914`, and `v2.14.0` `#1917`), `@Hermsi1337` (Radiance `#1730`, `#1868`, `#1885`, `#1902`, and issue `#1901`), `@davetha` (Radiance `#1900`), `@eniga` (Radiance `#1881`), `@gostar` (Radiance `#1796`, `#1798`, `#1799` porting `TP4-Lab` `i8a8` work), `@rescbr` (Radiance `#1749`, `#1807`), `@meeow` (Radiance `#1685`, `#1752`), `@NeuralNotwerk` (Radiance `#1699`), `@xominous` (Radiance `#1566`), `@demilenos` (Radiance `#1675`), `@gregnetau` (Radiance `#1673`), `@Sergey7210` (Radiance `#1751`), `@Hero422` (Radiance `#1761`), `@rexnode` (Radiance issue `#1656`), `@VolBog` (Radiance issue `#1573`), `@tlwu` (`NemoChonk-Nano-95B-A7B-DFlash2`), `@lazm0` (ExLlamaV3 `#836`), `@dev-gvs` (ExLlamaV3 `#821`), `@Scorpoon` (ExLlamaV3 `#755`, `#791`, `#794`, `#798`, `#813`, `#816`), `@7reus` (ExLlamaV3 `#788`), and `@LINCOLN-LCL` (ExLlamaV3 `#837`).
- Repository issue reporters and contributors: `@KilluaHatake` (Abhishek Singh, ROCm 10.2 / LLVM 24 `block_sum` miscompile diagnosis and fix plus orphaned test report in issue `#1`), `@udf` (Samara, missing PR `#1561` prerequisite report in issue `#2`), and `@parth-thakre` (Parth Thakre, `rdna4-lab` and license/provenance audit request in issue `#3`).
- Quantizers, Hessians, and post-trainers: [`nerkyor`](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink), [`gostar77`](https://huggingface.co/datasets/gostar77/muse-glimmer-1.5-30b-iq6r-v4-calibration), [`chleba`](https://huggingface.co/chleba/breadchonk-nano-95b), [`StillDeadcode`](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iqr-v4), [`dannybastos`](https://huggingface.co/dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance), [`danielcherubini`](https://huggingface.co/danielcherubini/NemoChonk-Nano-95B-A7B-Preview-Radiance), [`rkcth`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4), [`Danielkgr`](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ4R-Radiance), [`spiritbuun`](https://huggingface.co/spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw), [`mrv777`](https://huggingface.co/mrv777/Muse-Glimmer-1.5-30B-EXL3-3.50bpw-KV8-Abliterated), [`Honkware`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-3.0bpw), and [`theroyallab`](https://huggingface.co/theroyallab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed).

All measurements cover December 2026 on one machine. Raw chat logs, credentials, and host-specific scripts stay outside this repository.
