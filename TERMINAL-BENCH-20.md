# Terminal-Bench 2.1 (full n=88) and 2.0 (local n=15) validation

This page records three sets of Harbor `Pi` agent tests on our custom `eumesmobernas/*` Radiance quantizations:

1. A full `n=88` OpenEvals-matched Terminal-Bench 2.1 run (`harborframework/terminal-bench-2.1@3e235df`, `Pi`, `xhigh`, `2.5x` time limits, `262,144`-token context, excluding `install-windows-3.11`) on our `37.04 GiB` `Breadchonk v5.0` build, run 100% locally on one 16 GB RX 9070 XT and 32 GB of DDR5-6000 RAM (`--override-cpus 6`, `-n 1`, `0` timeouts, `0` infra errors).
2. A full `n=88` OpenEvals-matched Terminal-Bench 2.1 run on our `16.66 GiB` Muse Glimmer 1.5 build.
3. Local `n=15` Terminal-Bench 2.0 knob ablations on the same desktop PC (`0 MiB` swap).

![RX 9070 XT Quants vs Top OpenEvals TB 2.1 Models](assets/radiance-tb21-vs-openevals.png)

![Terminal-Bench 2.1 and 2.0 Validation](assets/radiance-terminal-bench-20.png)

## Full n=88 OpenEvals Terminal-Bench 2.1 results

### Breadchonk-Nano-95B v5.0 (`37.04 GiB`, 100% local RX 9070 XT)

We ran all `88` OpenEvals Terminal-Bench 2.1 tasks locally on our RX 9070 XT (`512K i6r` KV cache, disk Pixtral Vision, `copyless-residents: true`, MTP-3, `--override-cpus 6`, `2.5x` time limits, `-n 1`, `reasoning_effort=xhigh` mapped to `max`, `32,768` max output tokens). `Breadchonk v5.0` passed **`76 / 88` (`86.4%`, `95%` Wilson CI `77.7%` to `92.0%`)** with **`0` agent timeouts**, **`0` infrastructure errors**, **`96.6%` prefix cache hit rate** (`129.37M` cached of `133.87M` input tokens, `1.62M` output tokens), `11.02` hours of total wall time, and `0 B` swap inside `local-ai-swap.service` (`MemorySwapMax=0`).

Provenance disclosure:
- Pass 1 completed `79` valid tasks cleanly (`69 / 79` passed, `10` failed cleanly, `0` timeouts).
- Auditing the remaining failures showed that our local `tb21` checkout had been cloned without `git-lfs`, so `7` tasks had `133`-byte Git-LFS pointer stubs inside `tests/` instead of real verifier files (`build-pov-ray`, `make-doom-for-mips`, `make-mips-interpreter`, `pytorch-model-recovery`, `sam-cell-seg`, `train-fasttext`, and `video-processing`). After hydrating all `32` LFS files at commit `3e235dff68` from `harborframework/terminal-bench-2.1`, re-running those `7` tasks passed `5 / 7` (`train-fasttext` missed the `0.62` accuracy bar at `0.618`, and `video-processing` failed cleanly).
- Two Debian 11 (`bullseye`) tasks (`qemu-alpine-ssh` and `qemu-startup`) failed `apt-get install -y curl` because `deb.debian.org` returned HTTP `404` for `bullseye-security`. Adding the `archive.debian.org` fallback in Harbor's `apt-get` helper let both tasks run cleanly, and both passed (`2 / 2`).
- The `12` clean failures across all `88` tasks were `configure-git-webserver`, `count-dataset-tokens`, `dna-assembly`, `dna-insert`, `filter-js-from-html`, `gpt2-codegolf`, `model-extraction-relu-logits`, `mteb-leaderboard`, `raman-fitting`, `torch-pipeline-parallelism`, `train-fasttext`, and `video-processing`.

| Model (`n=88` OpenEvals Terminal-Bench 2.1, NemoChonk / Breadchonk 95B) | File size | Pass rate | `95%` CI | Agent timeouts | Notes |
| --- | ---: | ---: | --- | ---: | --- |
| OpenEvals `NemoChonk-Nano-95B UD-Q4_K_XL` (llama.cpp, H200) | `~58 GB` | `87.5%` (`77 / 88`) | `78.8%` to `93.0%` | `0` | Datacenter H200 reference |
| `eumesmobernas` Breadchonk v5.0 37G (ours, Radiance, RX 9070 XT) | `37.04 GiB` | `86.4%` (`76 / 88`) | `77.7%` to `92.0%` | `0` | 100% local RX 9070 XT + 32 GB RAM (`--override-cpus 6`, `512K i6r`, `96.6%` cache hit, `11.0 h`) |
| OpenEvals `NemoChonk-Nano-95B Native MXFP4` (vLLM, H200) | `~55 GB` | `79.5%` (`70 / 88`) | `69.9%` to `86.7%` | `0` | Stock NemoChonk without Breadchonk v5.0 fine-tune |

### Muse Glimmer 1.5 30B (`16.66 GiB`, including disclosed 2nd pass on timeouts)

The table below compares Muse Glimmer 1.5 builds on the exact same 88 tasks and `Pi` `xhigh` harness configuration. Every OpenEvals row ran 4 parallel slots on an H200 or RTX PRO 6000 with `0` agent timeouts on stock Glimmer. Our first pass hit `7` agent timeouts (`68 / 88 = 77.3%`) from `-n 12` decode contention on the MI300X (`5` tasks) and `cpus=1` container limits on our 6-core 7600X (`2` tasks). Re-running only those `7` timed-out tasks locally on our RX 9070 XT (`-n 1`, `--override-cpus 8`, `524K i6r`) recovered `3 / 7` (`cobol-modernization`, `gpt2-codegolf`, `largest-eigenval`) for **`71 / 88` (`80.7%*`)**, with `2` timeouts remaining. Our build also uses the `Coder393-EfficientThink` checkpoint rather than stock Glimmer.

| Model (`n=88` OpenEvals Terminal-Bench 2.1, Muse Glimmer 1.5 30B) | File size | Pass rate | `95%` CI | Agent timeouts | Notes |
| --- | ---: | ---: | --- | ---: | --- |
| OpenEvals `Muse-Glimmer-1.5-30B Q8_0` (llama.cpp) | `~32 GB` | `80.7%` (`71 / 88`) | `72.3%` to `89.1%` | `0` | 8-bit reference (H200, 4 slots) |
| OpenEvals `Muse-Glimmer-1.5-30B Ora 2.5bpw` (llama.cpp) | `~12 GB` | `80.7%` (`71 / 88`) | `72.3%` to `89.1%` | `0` | Post-quantization QAD/RCO training (not one-shot PTQ) |
| `eumesmobernas` Glimmer Calib `IQ4R-S` (ours, Radiance, 2nd pass on timeouts\*) | `16.66 GiB` | `80.7%*` (`71 / 88`) | `71.2%` to `87.6%` | `2` | `68 / 88` pass 1 + `3 / 7` recovered locally (`-n 1`, `8` vCPU); `93.7%` cache hit (`122.8M` in, `1.82M` out), `0` infra errors |
| OpenEvals `Muse-Glimmer-1.5-30B NVFP4` (vLLM) | `~18 GB` | `78.4%` (`69 / 88`) | `69.6%` to `87.2%` | `0` | Blackwell FP4 (RTX PRO 6000, 4 slots) |
| `eumesmobernas` Glimmer Calib `IQ4R-S` (ours, pass 1 raw) | `16.66 GiB` | `77.3%` (`68 / 88`) | `67.5%` to `84.8%` | `7` | `84.0%` non-timeout (`68 / 81`), `0` infra errors; `92.2%` cache hit (`113.6M` in, `1.76M` out) |
| OpenEvals `Muse-Glimmer-1.5-30B NVFP4` (llama.cpp) | `~18 GB` | `75.9%` (`66 / 87`) | `66.7%` to `85.0%` | `0` | Blackwell FP4 (RTX PRO 6000, 4 slots) |
| OpenEvals `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (llama.cpp) | `~20 GB` | `74.7%` (`65 / 87`) | `65.4%` to `84.0%` | `0` | Does not fit inside 16 GB VRAM with long context |

### Versus top OpenEvals model families (`tb21.json`, `n=88`)

Across all `116` entries on the OpenEvals Terminal-Bench 2.1 leaderboard, our `37.04 GiB` `Breadchonk v5.0` build scores `86.4%` (`76 / 88`), trailing H200 `NemoChonk-Nano-95B UD-Q4_K_XL` (`87.5%`) by one task, while our `16.66 GiB` Glimmer build ties `Muse-Glimmer-1.5-30B Q8_0` (`~32 GB`) at `80.7%*`:

| OpenEvals model family (best row per family, `n=88`) | Serving class | Pass rate |
| --- | --- | ---: |
| `DeepSeek-V4.1-Flash FP8` | Cloud API | `89.8%` |
| `NemoChonk-Nano-95B UD-Q4_K_XL` | H200 (`~58 GB`) | `87.5%` |
| `eumesmobernas` Breadchonk v5.0 37G (ours, 0 timeouts) | 16 GB RX 9070 XT + 32 GB RAM (`37.04 GiB`) | `86.4%` (`76 / 88`) |
| `Muse-Glimmer-1.5-30B Q8_0` | H200 (`~32 GB`) | `80.7%` |
| `eumesmobernas` Glimmer Calib `IQ4R-S` (ours, 2nd pass on timeouts\*) | 16 GB RX 9070 XT (`16.66 GiB`) | `80.7%*` (`77.3%` pass 1) |
| `GLM-5.4 MXFP8` | Cloud API | `78.4%` |
| `Qwen3.8-Flash-Next UD-Q4_K_XL` | H200 | `76.1%` |
| `Hy4.1-flash Uncensored AD-Q5_K-Q4_K` (`220B`) | H200 | `75.9%` |
| `Qwen4 Swift FP8` | vLLM on H200 | `75.0%` |
| `Qwen4-35B-A3B NVFP4` | vLLM on RTX PRO 6000 | `72.7%` |
| `Inkling 2 Mini FP4` | Cloud API | `64.8%` |

### Host split and engineering notes

1. Pass 1 ran `80` of the `88` tasks on a patched `gfx942` MI300X (`-n 12`, `bf16` KV cache) and `8` tail tasks on our local RX 9070 XT (`524K i6r` KV cache, `0 MiB` swap). Pass 2 re-ran only the `7` timed-out tasks locally on our RX 9070 XT (`-n 1`, `--override-cpus 8`). Final settled split: `75` tasks on MI300X pass 1 (`63 / 75 = 84.0%`), `6` on RX 9070 XT pass 1 (`5 / 6 = 83.3%`), and `7` on RX 9070 XT pass 2 (`3 / 7 = 42.9%`: `cobol-modernization`, `gpt2-codegolf`, and `largest-eigenval` passed; `make-doom-for-mips` and `raman-fitting` completed cleanly and missed 1 of 3 tests each; `extract-moves-from-video` and `train-fasttext` still timed out).
2. `Ora 2.5bpw` (`80.7%`) uses gradient-based post-quantization distillation rather than one-shot PTQ. Keep both our raw pass 1 (`68 / 88 = 77.3%`) and timeout pass 2 (`71 / 88 = 80.7%*`) scores visible together, because retrying timed-out tasks at `T=1.0` adds a second sample on that subset and single-seed `n=88` runs carry a roughly `±8` percentage-point `95%` CI.
3. Two Debian 11 (`bullseye`) tasks (`qemu-alpine-ssh` and `qemu-startup`) failed container setup because `deb.debian.org` returned HTTP `404` for `curl`. Adding a temporary fallback to `archive.debian.org` in Harbor's apt command let both tasks run cleanly, and both passed (`2 / 2`).
4. On the MI300X, profiling Radiance `libcdna` revealed that `attn_paged_kernel` used a scalar loop at `64K` context (`~11 tok/s/stream`) and our `gfx942` int8 MFMA shim zero-padded half of `v_mfma_i32_16x16x32_i8`. Adding `mfma_i8_k32` and MFMA split-KV paged attention raised `64K` decode speed to `71.7 tok/s/stream` (`~6x` faster) and `8`-parallel `19K` decode from `307` to `479 agg tok/s` with bit-exact greedy parity.
5. During pass 2, `make-doom-for-mips` initially failed with HTTP `400` (`max_completion_tokens: disagrees with max_tokens`) when `Pi` crossed `225K` tokens and lowered `max_completion_tokens` while `llama-swap` injected `max_tokens?: 32768`. Removing `max_tokens?:` from the Radiance entries in `llama-swap.yaml` fixed this permanently, because Radiance already resolves omitted limits to the remaining context window.

## Local RX 9070 XT n=15 Terminal-Bench 2.0 knob ablation

These runs test the first `15` deterministic tasks of `terminal-bench@2.0` inside rootless Podman on one RX 9070 XT (`0 MiB` swap). Because `n=15` has wide confidence intervals, treat this table as a direct internal knob comparison rather than a leaderboard tie against `n=88`.

| Local RX 9070 XT run (`terminal-bench@2.0`, first `15` tasks) | Harness and configuration | Passed (`n=15`) | `95%` Wilson CI | Non-timeout rate | Prefix cache hit rate |
| --- | --- | ---: | --- | ---: | ---: |
| `eumesmobernas` Glimmer Calib (`16.66 GiB`, `524K i6r`) | `Pi`, `xhigh`, `16K` out, `-n 1` | `12 / 15` (`80.0%`) | `54.8%` to `93.0%` | `12 / 14` (`85.7%`) | `97.8%` (`20.92M / 21.40M`) |
| `eumesmobernas` Glimmer Calib (`16.66 GiB`, `524K i6r`) | `terminus-2`, `medium`, `-n 3` | `10 / 15` (`66.7%`) | `41.7%` to `84.8%` | `10 / 13` (`76.9%`) | `92.9%` (`4.67M / 5.03M`) |
| `eumesmobernas` Breadchonk v4.0 (`37.04 GiB`, `512K i6r`) | `Pi`, `high`, uncapped, `32K` out, `-n 1` | `11 / 15` (`73.3%`) | `48.0%` to `89.1%` | `11 / 14` (`78.6%`) | `93.4%` (`6.06M / 6.49M`) |
| `eumesmobernas` Breadchonk v4.0 (`37.04 GiB`, `512K i6r`) | `Pi`, `high`, `6K` thinking cap, `16K` out | `10 / 15` (`66.7%`) | `41.7%` to `84.8%` | `10 / 14` (`71.4%`) | `93.1%` (`6.49M / 6.97M`) |
| `eumesmobernas` Breadchonk v3.0 (`37.04 GiB`, `512K i6r`) | `terminus-2`, `low`, `-n 1` (stopped at `10`) | `3 / 10` (`30.0%`) | `10.8%` to `60.3%` | `3 / 9` (`33.3%`) | Not recorded |

### Complete 15-task local matrix (with Breadchonk v5.0 from the full n=88 run)

| Task | Breadchonk v5 `xhigh` (`6` vCPU) | Glimmer `Pi xhigh` (`1` vCPU) | Breadchonk v4 uncapped (`32K`) | Breadchonk v4 (`6K` cap) |
| --- | :---: | :---: | :---: | :---: |
| `adaptive-rejection-sampler` | PASS | FAIL | FAIL | FAIL |
| `bn-fit-modify` | PASS | PASS | PASS | FAIL |
| `break-filter-js-from-html` | PASS | PASS | PASS | PASS |
| `build-cython-ext` | PASS | PASS | PASS | PASS |
| `build-pmars` | PASS | PASS | PASS | PASS |
| `build-pov-ray` | PASS | PASS | FAIL | PASS |
| `caffe-cifar-10` | PASS | TIMEOUT | TIMEOUT | TIMEOUT |
| `cancel-async-tasks` | PASS | PASS | PASS | PASS |
| `chess-best-move` | PASS | PASS | FAIL | FAIL |
| `circuit-fibsqrt` | PASS | PASS | PASS | PASS |
| `cobol-modernization` | PASS | PASS | PASS | PASS |
| `code-from-image` | PASS | PASS | PASS | PASS |
| `compile-compcert` | PASS | PASS | PASS | PASS |
| `configure-git-webserver` | FAIL | FAIL | PASS | FAIL |
| `constraints-scheduling` | PASS | PASS | PASS | PASS |

## What the local knob ablation proved

1. Removing `thinking-token-budget: 6144` on `Breadchonk v4.0` improved both score and efficiency. Radiance forces `[/THINK]` immediately on the cap token without a wrap-up prompt, which cut reasoning mid-sentence on hard tasks. Dropping the cap and raising `max_tokens` to `32768` lifted `Breadchonk v4.0` from `10 / 15` to `11 / 15` (`78.6%` non-timeout) while reducing total output tokens from `108.2K` to `105.7K` with zero runaway loops.
2. Setting `reasoning_effort=low` severely harmed multi-step terminal planning (`3 / 10` on `Breadchonk v3.0`), because the model rushed out in roughly `450` output tokens per step. Keep `reasoning-effort: high` (`medium=high`) as the production default for `Breadchonk v4.0`.
3. `caffe-cifar-10` timed out on all four earlier 1-vCPU local runs because CPU Caffe training inside a 1-vCPU Podman container exceeds the wall-clock limit. Lifting the container limit with `--override-cpus 6` let `Breadchonk v5.0` pass `caffe-cifar-10` cleanly in `611` seconds and finish all `88` tasks with `0` timeouts.
4. For weight-quantization fidelity against untouched BF16 and native MXFP4 teachers across 7 out-of-distribution domains, read [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md).

## Reproducible local Harbor command

```bash
export PODMAN_COMPOSE_WARNING_LOGS=false
export OPENAI_API_KEY="$(tr -d '\n' < ~/.config/local-ai/radiance.key)"

harbor run \
  -p ~/local-ai/tb21/tasks \
  --exclude-task-name install-windows-3.11 \
  -e podman \
  -a pi \
  -m openai/nemochonk-95b \
  --base-url http://host.containers.internal:18081/v1 \
  --api-format openai_chat_completions \
  --override-cpus 6 \
  --timeout-multiplier 2.5 \
  --ak reasoning_effort=xhigh \
  --ak max_output_tokens=32768 \
  --ak context_window=262144 \
  -n 1 -y
```

## Credits

- Benchmark harness and tasks: Harbor (`harbor-framework/harbor`), `terminal-bench-2.1` (`@3e235df`), `Pi` coding agent (`@mariozechner/pi-coding-agent`), and the OpenEvals Local LLM Leaderboard (`OpenEvals/local-llm-leaderboard`).
- Fine-tunes and community recipes: `nerkyor` (`Coder393`), `gostar77` (Glimmer Hessians), `chleba` (`breadchonk-nano-95b` `v3.0`, `v4.0`, and `v5.0`), `dannybastos`, `danielcherubini`, and `StillDeadcode/radiance`.
