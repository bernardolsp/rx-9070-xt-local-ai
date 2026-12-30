# KV-cache KLD and sure-position overturns on RX 9070 XT

This page reports measured Kullback-Leibler divergence (KLD) and PR `#1743` sure-position overturns for every active KV-cache format and prefill kernel on Muse Glimmer 1.5 30B (`Coder393 Calib`) and NemoChonk-Nano 95B (`Breadchonk v3.0 37G`). It explains what these numbers mean in plain English, how we collected them with zero cloud spend, and how they map onto real coding, general chat, and 500K-token retrieval benchmarks.

All 22 raw JSON and JSONL receipts are indexed in [`results/radiance-opt/README.md`](results/radiance-opt/README.md).

![Wave 3 KLD and Throughput Comparison](assets/radiance-wave3-kld.png)

## Credits

The measurement tooling and KV formats below rely on upstream open-source work:

- `@ErikBAndersen`: Author of Radiance PR `#1743` (`--kld-ref` sure-position overturn counter and warning threshold), plus PRs `#1552`, `#1561`, `#1657`, `#1745`, `#1767`, `#1781`, and `#1782`.
- `@StillDeadcode` and Radiance contributors: Radiance `--kld-record` and `--kld-ref` evaluation harness, rotated KV quantization infrastructure, and `libr4d`.
- `@gostar`, `@rescbr`, `@demilenos`, `@gregnetau`, `@Hermsi1337`, `@Sergey7210`, `@meeow`, `@Hero422`, `@rexnode`, and `TP4-Lab`: Upstream Radiance pull requests and issue reports integrated into the tested Wave 3 build (full list in [`patches/radiance-wave3/README.md`](patches/radiance-wave3/README.md)).
- Quantizers and post-trainers: `nerkyor`, `gostar77`, `chleba`, `danielcherubini`, `dannybastos`, and `rkcth`.

## What KLD and sure-position overturns mean

When an inference engine compresses the key-value (KV) cache from 16-bit `bf16` down to 8-bit (`i8` or `fp8`), 6-bit (`i6r`), or 4-bit (`i4r`), or runs attention prefill in `FP8` instead of `FP16`, the model's next-token probability distribution shifts slightly at every token position.

Two metrics capture both the average shift and the dangerous tail failures:

1. Mean KL divergence (KLD) measures the average distance in nats between the reference probability distribution and the compressed model's probability distribution across all tokens. A value of `0.000` means identical distributions. Values near `0.001` to `0.003` are tiny shifts that rarely change answers. Values around `0.006` to `0.015` start to alter borderline greedy choices on long code or multi-step reasoning.
2. Sure-position overturns (Radiance PR `#1743`, by `@ErikBAndersen`) count the positions where the reference model is at least 99% certain (`p_ref >= 0.99`) of one exact token, yet the compressed model chooses a different top-1 token. Those high-confidence tokens are usually fixed syntax: JSON quotes, closing braces, tool names, SQL keywords, or indentation. Mean KLD can look calm while a small cluster of sure-position flips breaks tool calls. PR `#1743` raises a warning when more than `0.25%` of sure positions (and at least `3` positions) overturn.

## How we measured it locally for zero cloud cost

We built a deterministic four-domain out-of-distribution (OOD) corpus with zero overlap against our Hessian calibration sets:

- `general_prose`: held-out WikiText-2 test text.
- `chat_instruction`: multi-turn plain-English explanations, tradeoffs, and checklists.
- `math_reasoning`: coupon collector expectation, extended Euclidean modular inverse, log-sum-exp convexity proof, and edit-distance dynamic programming.
- `multi_lang_code`: CPython standard library (`heapq.py`), Radiance C++ header code, unified diffs, and JSON function-calling payloads.

For each model, we ran Radiance `--kld-record` once with `--kv-cache-dtype bf16` and `--kld-top 256` (storing the top 256 reference logits plus tail mass at every position), then scored every candidate KV format and prefill flag against that exact reference with `--kld-ref`. Total positions scored: `14,790` on Glimmer (`7,201` sure positions) and `15,001` on NemoChonk (`7,432` sure positions).

## Measured KLD results

### Muse Glimmer 1.5 30B (`Coder393 Calib`, `14,790` positions, vs `bf16` KV)

| KV format and prefill mode | Mean KL | p99 KL | Prose KL | Chat KL | Math KL | Code KL | Top-1 agreement | PPL ratio | `#1743` sure overturns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `i8` (`FP8=1`, 8-bit control) | `0.001042` | `0.01576` | `0.00117` | `0.00051` | `0.00049` | `0.00262` | `99.22%` | `1.00029` | `0 / 7,201` (`0.000%`) |
| `i6r` (`PREFILL_FP8=0`, FP16 WMMA) | `0.001317` | `0.01864` | `0.00143` | `0.00067` | `0.00065` | `0.00313` | `98.86%` | `1.00030` | `0 / 7,201` (`0.000%`) |
| `i6r` (`PREFILL_FP8=1`, production default) | `0.002129` | `0.03056` | `0.00229` | `0.00110` | `0.00112` | `0.00480` | `98.43%` | `1.00038` | `0 / 7,201` (`0.000%`) |
| `i4r` (`PREFILL_FP8=0`, FP16 WMMA) | `0.005951` | `0.08219` | `0.00637` | `0.00279` | `0.00316` | `0.01373` | `97.53%` | `1.00750` | `0 / 7,201` (`0.000%`) |
| `i4r` (`PREFILL_FP8=1`, `glimmer-1.5-30b-1m`) | `0.007164` | `0.09632` | `0.00765` | `0.00342` | `0.00394` | `0.01624` | `97.48%` | `1.00594` | `0 / 7,201` (`0.000%`) |

### NemoChonk-Nano 95B (`Breadchonk v3.0 37G`, `15,001` positions, vs `bf16` KV)

| KV format | Native VRAM context | Mean KL | p99 KL | Prose KL | Chat KL | Math KL | Code KL | Top-1 agreement | PPL ratio | `#1743` sure overturns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `i6r` (production default) | `524,288` (`512K`) | `0.002700` | `0.04137` | `0.00308` | `0.00143` | `0.00138` | `0.00712` | `98.52%` | `1.00002` | `0 / 7,432` (`0.000%`) |
| `fp8` (prior baseline) | `327,680` (`320K`) | `0.002850` | `0.04234` | `0.00318` | `0.00150` | `0.00157` | `0.00727` | `98.43%` | `1.00010` | `0 / 7,432` (`0.000%`) |
| `i4r` (4-bit rotated) | `524,288` (`512K`) | `0.005784` | `0.08134` | `0.00673` | `0.00324` | `0.00300` | `0.01424` | `97.65%` | `1.00354` | `0 / 7,432` (`0.000%`) |

Note on baseline perplexity across the same four-domain OOD corpus: NemoChonk `Breadchonk 37G` recorded `2.8385` reference perplexity, while Glimmer `Coder393 Calib` recorded `3.0653`.

## What the numbers mean in practice

### 1. Why NemoChonk `i6r` beats `FP8` while adding 192K tokens of native VRAM

In a standard transformer KV cache, a small number of hidden channels hold much larger values than the rest of the vector. Plain `FP8` E4M3 quantization wastes dynamic range across those outlier channels.

Our `i6r` SDSA Core KV kernel applies an orthogonal Walsh-Hadamard rotation to every key and value vector before quantizing to 6-bit integers with per-group scales. The rotation spreads outlier energy evenly across all dimensions, so 6 rotated bits represent the vector more accurately than 8 unrotated floating-point bits.

That math showed up across every single metric on NemoChonk:

- Lower KLD in all four domains (`0.002700` vs `0.002850` mean, `0.00712` vs `0.00727` on code, PPL ratio `1.00002` vs `1.00010`).
- Higher top-1 agreement (`98.52%` vs `98.43%`) and `0 / 7,432` sure-position overturns.
- Higher MTP-3 speculative draft acceptance on our 12-prompt general chat suite (`59.29%` vs `57.95%`).
- `512K` native VRAM context (`2.40 GiB` KV) instead of `320K`, passing Fieldpost `350K` (`3/3`, `4,025.9 t/s` prefill, `69.9 t/s` decode) and Fieldpost `500K` (`3/3`, `3,585.4 t/s` prefill, `66.9 t/s` decode) with `+0.0 MiB` swap.

### 2. Why `i6r` is the right daily driver and `i4r` belongs on `-1m` only

On both models, `multi_lang_code` has roughly 4 times higher KLD than `chat_instruction` or `math_reasoning`. Dropping from `i6r` to `i4r` triples code KLD on Glimmer (`0.00480` to `0.01624`) and doubles it on NemoChonk (`0.00712` to `0.01424`).

Even though `i4r` still triggered `0` sure-position overturns (`p_ref >= 0.99`), the higher KLD on uncertain positions (`p_ref` between `0.40` and `0.85`) showed up immediately in real downstream tests:

| Profile | Mean KL | Code KL | General Chat (12 prompts) | `infra-code-v1` (16K, greedy) | Fieldpost exact recall |
|---|---:|---:|---:|---:|---|
| Glimmer `i6r` (`524K`, daily default) | `0.002129` | `0.00480` | `120 / 120` (`100%`, `41.5%` acc) | `100 / 100` (`67.0 s`, `229.7 t/s`) | `350K`: `3/3` PASS |
| Glimmer `i4r` (`786K`, `-1m` profile) | `0.007164` | `0.01624` | `116 / 120` (`96.7%`, `41.0%` acc) | `91 / 100` (`80.6 s`, `218.0 t/s`) | `350K`: `2/3`, `730K`: `2/3` (`132.1 t/s`) |
| NemoChonk `i6r` (`512K`, daily default) | `0.002700` | `0.00712` | `120 / 120` (`100%`, `59.3%` acc) | `99 / 100` (`50/50` code, `115.2 t/s`) | `350K`: `3/3` PASS, `500K`: `3/3` PASS |
| NemoChonk `fp8` (`320K`, control) | `0.002850` | `0.00727` | `120 / 120` (`100%`, `58.0%` acc) | `100 / 100` (prior baseline) | Capped at `320K` |

Keeping `glimmer-1.5-30b` and `nemochonk-95b` on `i6r` preserves `120/120` general chat quality and `99` to `100/100` coding scores while giving `512K` to `524K` native VRAM context. `glimmer-1.5-30b-1m` stays available on `i4r` whenever a single session needs `550K` to `786K` tokens.

### 3. Why `RADIANCE_I4R_PREFILL_FP8=1` is safe to ship on by default

Enabling 2x FP8 E4M3 WMMA prefill legs on Glimmer added only `+0.00081` mean KL on `i6r` (`0.001317` to `0.002129`), kept PPL ratio at `1.00038`, produced `0 / 7,201` (`0.000%`) sure-position overturns across all four domains, and kept `infra-code-v1` at `100/100` (`14,759` tokens) while combining with `batch=1024` to double 120K cold prefill (`969` to `2,125.4 t/s`).

## True-teacher KLD against untouched BF16 and native MXFP4 weights

To measure total weight-quantization error (not just KV-cache error), we ported Radiance's `libcdna` kernel library from `gfx908` (CDNA1) to `gfx942` (MI300X CDNA3) with three small source edits. We verified the port with `cdna_selftest`, the `libref` op-oracle, and GPU-vs-CPU parity checks (`0.00020` mean KL and `0` sure-position overturns on Glimmer BF16). On a single rented MI300X node (`$1.40` total compute spend), we recorded top-256 plus exact `fp64` tail references for all four untouched teacher models across a 7-domain strictly out-of-distribution corpus (`27,422` positions for Glimmer and `27,775` positions for NemoChonk). We then scored every quantized `.rad` model locally on the RX 9070 XT.

![True-Teacher KLD Validation on RX 9070 XT](assets/radiance-true-teacher-kld.png)

### Muse Glimmer 1.5 30B (`27,422` positions, 7 domains)

| Candidate | KV cache | Untouched teacher | Mean KL | Median KL | p99 | Top-1 | PPL ratio | Sure flips (`p >= 0.99`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Coder393` BF16 (cross-teacher shift) | `bf16` | `Stock Glimmer 1.5` BF16 | `0.00086` | `0.000036` | `0.0109` | `99.22%` | `1.0005` | `0 / 13,329` |
| `eumesmobernas` Calib IQ4R-S-V4 (`16.66 GiB`) | `bf16` | `Coder393` BF16 | `0.03832` | `0.001575` | `0.6639` | `94.81%` | `1.0336` | `15 / 13,325` |
| `eumesmobernas` Calib (`524K` prod) | `i6r` | `Coder393` BF16 | `0.03920` | `0.001646` | `0.6655` | `94.68%` | `1.0331` | `19 / 13,325` |
| `eumesmobernas` Calib (`786K` prod) | `i4r` | `Coder393` BF16 | `0.04354` | `0.002012` | `0.6953` | `94.35%` | `1.0375` | `17 / 13,325` |
| Original `dannybastos` Uncalib (`16.61 GiB`) | `bf16` | `Stock Glimmer 1.5` BF16 | `0.05828` | `0.003622` | `0.8393` | `93.29%` | `1.0492` | `18 / 13,329` |
| Original `dannybastos` Uncalib (`524K`) | `i6r` | `Stock Glimmer 1.5` BF16 | `0.05899` | `0.003686` | `0.8600` | `93.07%` | `1.0504` | `15 / 13,329` |

Full 7-projection GPTQ Hessians (from `gostar77`) plus `u4` keystone `ffn_down` layers reduced weight KLD by `34.3%` (`0.05828` to `0.03832`) and median KLD by `56.5%` at the same `16.7 GiB` file size. The calibrated build beat the uncalibrated build on all 7 domains (`-53.6%` on Python infrastructure code, `-47.1%` on math, `-43.9%` on HIP/C++, and `-40.8%` on agentic tool calls). Even our `786K` `i4r` long-context profile (`0.04354`) scored `25.3%` lower mean KL than the uncalibrated model with a lossless `bf16` KV cache (`0.05828`).

### NemoChonk-Nano 95B and Breadchonk (`27,775` positions, 7 domains)

| Candidate | KV cache | Untouched teacher | Mean KL | Median KL | p99 | Top-1 | PPL ratio | Sure flips (`p >= 0.99`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Breadchonk v3.0` Native (cross-teacher shift) | `bf16` | `Stock NemoChonk` Native | `0.00781` | `0.000454` | `0.0942` | `97.33%` | `0.9976` | `0 / 13,784` |
| Ceiling: `danielcherubini` `IQ3R-S` (`49.8 GB`, OOM on 32 GB RAM) | `bf16` | `Stock NemoChonk` Native | `0.01615` | `0.000707` | `0.2354` | `96.45%` | `1.0101` | `1 / 13,784` |
| `eumesmobernas` Breadchonk v3.0 37G (`37.04 GiB`) | `bf16` | `Breadchonk v3.0` Native | `0.04428` | `0.002147` | `0.6933` | `94.24%` | `1.0354` | `25 / 13,720` |
| `eumesmobernas` Breadchonk v3.0 (`512K` prod) | `i6r` | `Breadchonk v3.0` Native | `0.04446` | `0.002180` | `0.7167` | `94.22%` | `1.0356` | `23 / 13,720` |
| `eumesmobernas` Breadchonk v3.0 | `fp8` | `Breadchonk v3.0` Native | `0.04486` | `0.002216` | `0.7264` | `94.22%` | `1.0355` | `27 / 13,720` |
| Original `danielcherubini` `IQ2R-XL` (`34.71 GiB`) | `bf16` | `Stock NemoChonk` Native | `0.05242` | `0.002570` | `0.8867` | `93.71%` | `1.0437` | `28 / 13,784` |
| Original `danielcherubini` `IQ2R-XL` (`512K`) | `i6r` | `Stock NemoChonk` Native | `0.05275` | `0.002579` | `0.8866` | `93.78%` | `1.0442` | `26 / 13,784` |

Boosting `16` of `28` `ffn_down_exps` layers to `u3` and `u4` cut weight KLD by `15.5%` (`0.05242` to `0.04428`) and cut the p99 tail by `21.8%` (`0.8867` to `0.6933`) across all 7 domains while staying at `0 MiB` swap on 32 GB RAM. Our `512K` `i6r` KV cache added only `+0.00018` mean KL and scored lower KLD than `fp8` KV (`0.04446` vs `0.04486`). Local `$0` repacks (`rad-convert --reuse --changed`, updating only the `88` changed Shard-1 BF16 tensors while copying all `30,673` MoE/MTP/Vision weights byte-for-byte) lowered out-of-distribution perplexity from `2.7076` (`v3.0`) to `2.6667` (`v4.0`, `190` seconds) to **`2.6562`** (`v5.0`, `186` seconds, `1.0158x` over `v3.0` native and `1.0133x` over stock native; production `512K i6r` KV `2.6567`, `0` sure flips across `6` of `7` real domains, `0 MiB` swap).

Both quantized builds produced `0` sure-position flips across `agentic_tool_calls`, `chat_instruction`, `general_prose`, `infra_python_code`, and `math_reasoning` (plus `0` on `systems_hip_cpp` for Breadchonk). Almost every sure-position flip (`14 / 15` on Glimmer and `25 / 25` on Breadchonk) occurred inside `multi_lang_code`, which starts with verbatim memorized CPython `Lib/heapq.py`. Excluding that one memorized file, mean KLD across the other six real coding and agent domains is roughly `0.020` for Glimmer and `0.024` for Breadchonk 37G.

## Honest limits of this measurement

1. The KV-only tables earlier on this page isolate KV-cache and prefill-kernel error against a `bf16` KV baseline on the same quantized weights. The true-teacher section above measures full end-to-end quantization error against untouched BF16 and native MXFP4 teachers.
2. `Breadchonk v4.0` and `Breadchonk v5.0` were scored against the `v3.0` native and stock native teachers because both updated `88` dense Shard-1 tensors after the MI300X VM was released. Lower absolute perplexity (`2.7076` to `2.6667` to `2.6562`) confirms clean repacks, and all `30,673` MoE expert tensors remain byte-identical to `v3.0`.
3. All KLD documents in this run were under `16K` tokens. Long-context attention dilution past `350K` tokens is measured separately by our multi-needle Fieldpost runs (`fieldpost-glimmer-i6r-350k.agent.jsonl`, `glimmer_w3_quest21_fieldpost.agent.jsonl`, and `fieldpost-nemo-i6r-512k.agent.jsonl`).

## How to reproduce

Put `kld-corpus`, `kld-top`, and `kld-record` (or `kld-ref` and `kld-out`) under the model block in a Radiance YAML file, unset `GLIMMER_RAD_TREE` so `num-speculative-tokens: 0` is accepted, and set `mm-max-patches: 0` with `max-num-batched-tokens: 512`:

```yaml
memory:
  gpu-headroom-mib: 96
models:
  glimmer:
    model: /path/to/glimmer-1.5-coder393-iq4r-s-v4-calib-i8head.rad
    max-model-len: 16384
    max-num-batched-tokens: 512
    kv-cache-dtype: bf16
    embedding-placement: ram
    mm-max-patches: 0
    max-num-seqs: 1
    num-speculative-tokens: 0
    kld-corpus: /path/to/phase3-short.jsonl
    kld-top: 256
    kld-record: /path/to/local-glimmer-bf16-short-top256
```

Then score any KV dtype (`i8`, `i6r`, `i4r`, or `fp8`) by replacing `kld-corpus`/`kld-record` with `kld-ref` and `kld-out`:

```sh
ROCR_VISIBLE_DEVICES=0 RADIANCE_HOME=/path/to/radiance_home \
  RADIANCE_I4R_PREFILL_FP8=1 \
  /path/to/radiance --config kld-ref.yaml
```
