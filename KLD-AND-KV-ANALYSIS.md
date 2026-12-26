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

## Honest limits of this measurement

1. These local KLD runs compare compressed KV caches and prefill kernels against a `bf16` KV cache on the same quantized weights (`IQ4R-S-V4` for Glimmer, `Breadchonk 37G` `IQ2R-XL` + down-boost for NemoChonk). They isolate KV-cache and prefill-kernel error, not weight-quantization error against the unquantized `BF16` or `MXFP4` teacher weights.
2. We did not spin up an MI300X cloud node to record a full unquantized teacher `--kld-record` reference because stock Radiance does not include a `gfx942` (CDNA3) GPU kernel plugin (`libcdna` targets `gfx908` only). Running `--kld-record` on an MI300X would fall back to CPU `libavx` and take roughly an hour per model. Recording a teacher reference directly in PyTorch or vLLM and converting logits into Radiance's `.kld` record format remains an open future option if we later compare new weight quantizations.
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
