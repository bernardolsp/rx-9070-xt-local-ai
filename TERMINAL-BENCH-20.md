# Terminal-Bench 2.1 (full n=88) and 2.0 (local n=15) validation

This page records two sets of Harbor `Pi` agent tests on our custom `eumesmobernas/*` Radiance quantizations:

1. A full `n=88` OpenEvals-matched Terminal-Bench 2.1 run (`harborframework/terminal-bench-2.1@3e235df`, `Pi`, `xhigh`, `2.5x` time limits, `262,144`-token context, excluding `install-windows-3.11`) on our `16.66 GiB` Muse Glimmer 1.5 build.
2. Local `n=15` Terminal-Bench 2.0 knob ablations on one desktop PC with a 16 GB AMD Radeon RX 9070 XT (`gfx1201`), a 6-core Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM (`0 MiB` swap).

![Terminal-Bench 2.1 and 2.0 Validation](assets/radiance-terminal-bench-20.png)

## Preliminary full n=88 OpenEvals Terminal-Bench 2.1 results

The table below compares models on the exact same 88 tasks and `Pi` `xhigh` harness configuration. Treat our `n=88` row as a preliminary first-pass run: every OpenEvals row ran 4 parallel slots on an H200 or RTX PRO 6000 with `0` agent timeouts on stock Glimmer, whereas our run hit `7` agent timeouts under `-n 12` concurrency and uses the `Coder393-EfficientThink` checkpoint.

| Model (`n=88` OpenEvals Terminal-Bench 2.1) | File size | Pass rate | `95%` CI | Agent timeouts | Notes |
| --- | ---: | ---: | --- | ---: | --- |
| OpenEvals `Muse-Glimmer-1.5-30B Q8_0` (llama.cpp) | `~32 GB` | `80.7%` (`71 / 88`) | `72.3%` to `89.1%` | `0` | 8-bit reference (H200, 4 slots) |
| OpenEvals `Muse-Glimmer-1.5-30B Ora 2.5bpw` (llama.cpp) | `~12 GB` | `80.7%` (`71 / 88`) | `72.3%` to `89.1%` | `0` | Post-quantization QAD/RCO training (not one-shot PTQ) |
| OpenEvals `Muse-Glimmer-1.5-30B NVFP4` (vLLM) | `~18 GB` | `78.4%` (`69 / 88`) | `69.6%` to `87.2%` | `0` | Blackwell FP4 (RTX PRO 6000, 4 slots) |
| `eumesmobernas` Glimmer Calib `IQ4R-S` (ours, Radiance, prelim) | `16.66 GiB` | `77.3%` (`68 / 88`) | `67.5%` to `84.8%` | `7` | `84.0%` non-timeout (`68 / 81`), `0` infra errors; `92.2%` cache hit (`113.6M` in, `1.76M` out) |
| OpenEvals `Muse-Glimmer-1.5-30B NVFP4` (llama.cpp) | `~18 GB` | `75.9%` (`67 / 88`) | `66.7%` to `85.0%` | `0` | Blackwell FP4 (RTX PRO 6000, 4 slots) |
| OpenEvals `Muse-Glimmer-1.5-30B UD-Q4_K_XL` (llama.cpp) | `~20 GB` | `74.7%` (`66 / 88`) | `65.4%` to `84.0%` | `0` | Does not fit inside 16 GB VRAM with long context |

### Host split and engineering notes

1. We ran `80` of the `88` tasks on a patched `gfx942` MI300X (`bf16` KV cache, `63 / 80 = 78.8%`) and completed the final `8` tail tasks on our local RX 9070 XT (`524K i6r` KV cache, `0 MiB` swap, `5 / 8 = 62.5%`).
2. `Ora 2.5bpw` (`80.7%`) uses gradient-based post-quantization distillation rather than one-shot PTQ, and only 3 tasks out of 88 separate `68 / 88` (`77.3%`) from `71 / 88` (`80.7%`). On single-attempt `T=1.0` runs, even the same `NVFP4` weights differed by 2 tasks between vLLM (`78.4%`) and `llama.cpp` (`75.9%`).
2. Two Debian 11 (`bullseye`) tasks (`qemu-alpine-ssh` and `qemu-startup`) failed container setup because `deb.debian.org` returned HTTP `404` for `curl`. Adding a temporary fallback to `archive.debian.org` in Harbor's apt command let both tasks run cleanly, and both passed (`2 / 2`).
3. On the MI300X, profiling Radiance `libcdna` revealed that `attn_paged_kernel` used a scalar loop at `64K` context (`~11 tok/s/stream`) and our `gfx942` int8 MFMA shim zero-padded half of `v_mfma_i32_16x16x32_i8`. Adding `mfma_i8_k32` and MFMA split-KV paged attention raised `64K` decode speed to `71.7 tok/s/stream` (`~6x` faster) and `8`-parallel `19K` decode from `307` to `479 agg tok/s` with bit-exact greedy parity.

## Local RX 9070 XT n=15 Terminal-Bench 2.0 knob ablation

These runs test the first `15` deterministic tasks of `terminal-bench@2.0` inside rootless Podman on one RX 9070 XT (`0 MiB` swap). Because `n=15` has wide confidence intervals, treat this table as a direct internal knob comparison rather than a leaderboard tie against `n=88`.

| Local RX 9070 XT run (`terminal-bench@2.0`, first `15` tasks) | Harness and configuration | Passed (`n=15`) | `95%` Wilson CI | Non-timeout rate | Prefix cache hit rate |
| --- | --- | ---: | --- | ---: | ---: |
| `eumesmobernas` Glimmer Calib (`16.66 GiB`, `524K i6r`) | `Pi`, `xhigh`, `16K` out, `-n 1` | `12 / 15` (`80.0%`) | `54.8%` to `93.0%` | `12 / 14` (`85.7%`) | `97.8%` (`20.92M / 21.40M`) |
| `eumesmobernas` Glimmer Calib (`16.66 GiB`, `524K i6r`) | `terminus-2`, `medium`, `-n 3` | `10 / 15` (`66.7%`) | `41.7%` to `84.8%` | `10 / 13` (`76.9%`) | `92.9%` (`4.67M / 5.03M`) |
| `eumesmobernas` Breadchonk v4.0 (`37.04 GiB`, `512K i6r`) | `Pi`, `high`, uncapped, `32K` out, `-n 1` | `11 / 15` (`73.3%`) | `48.0%` to `89.1%` | `11 / 14` (`78.6%`) | `93.4%` (`6.06M / 6.49M`) |
| `eumesmobernas` Breadchonk v4.0 (`37.04 GiB`, `512K i6r`) | `Pi`, `high`, `6K` thinking cap, `16K` out | `10 / 15` (`66.7%`) | `41.7%` to `84.8%` | `10 / 14` (`71.4%`) | `93.1%` (`6.49M / 6.97M`) |
| `eumesmobernas` Breadchonk v3.0 (`37.04 GiB`, `512K i6r`) | `terminus-2`, `low`, `-n 1` (stopped at `10`) | `3 / 10` (`30.0%`) | `10.8%` to `60.3%` | `3 / 9` (`33.3%`) | Not recorded |

### Complete 15-task local matrix

| Task | Glimmer `Pi xhigh` | Breadchonk v4 uncapped (`32K`) | Breadchonk v4 (`6K` cap) | Breadchonk v3 `T2 low` |
| --- | :---: | :---: | :---: | :---: |
| `adaptive-rejection-sampler` | FAIL | FAIL | FAIL | FAIL |
| `bn-fit-modify` | PASS | PASS | FAIL | FAIL |
| `break-filter-js-from-html` | PASS | PASS | PASS | PASS |
| `build-cython-ext` | PASS | PASS | PASS | PASS |
| `build-pmars` | PASS | PASS | PASS | PASS |
| `build-pov-ray` | PASS | FAIL | PASS | FAIL |
| `caffe-cifar-10` | TIMEOUT | TIMEOUT | TIMEOUT | TIMEOUT |
| `cancel-async-tasks` | PASS | PASS | PASS | FAIL |
| `chess-best-move` | PASS | FAIL | FAIL | FAIL |
| `circuit-fibsqrt` | PASS | PASS | PASS | FAIL |
| `cobol-modernization` | PASS | PASS | PASS | Not run |
| `code-from-image` | PASS | PASS | PASS | Not run |
| `compile-compcert` | PASS | PASS | PASS | Not run |
| `configure-git-webserver` | FAIL | PASS | FAIL | Not run |
| `constraints-scheduling` | PASS | PASS | PASS | Not run |

## What the local knob ablation proved

1. Removing `thinking-token-budget: 6144` on `Breadchonk v4.0` improved both score and efficiency. Radiance forces `[/THINK]` immediately on the cap token without a wrap-up prompt, which cut reasoning mid-sentence on hard tasks. Dropping the cap and raising `max_tokens` to `32768` lifted `Breadchonk v4.0` from `10 / 15` to `11 / 15` (`78.6%` non-timeout) while reducing total output tokens from `108.2K` to `105.7K` with zero runaway loops.
2. Setting `reasoning_effort=low` severely harmed multi-step terminal planning (`3 / 10` on `Breadchonk v3.0`), because the model rushed out in roughly `450` output tokens per step. Keep `reasoning-effort: high` (`medium=high`) as the production default for `Breadchonk v4.0`.
3. `caffe-cifar-10` timed out on all four local runs because CPU Caffe training inside a 1-vCPU Podman container exceeds the local wall-clock limit on a 6-core 7600X.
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
  -m openai/glimmer-1.5-30b \
  --base-url http://host.containers.internal:18081/v1 \
  --api-format openai_chat_completions \
  --timeout-multiplier 2.5 \
  --ak reasoning_effort=xhigh \
  --ak max_output_tokens=32768 \
  --ak context_window=262144 \
  -n 1 -y
```

## Credits

- Benchmark harness and tasks: Harbor (`harbor-framework/harbor`), `terminal-bench-2.1` (`@3e235df`), `Pi` coding agent (`@mariozechner/pi-coding-agent`), and the OpenEvals Local LLM Leaderboard (`OpenEvals/local-llm-leaderboard`).
- Fine-tunes and community recipes: `nerkyor` (`Coder393`), `gostar77` (Glimmer Hessians), `chleba` (`breadchonk-nano-95b` `v3.0` and `v4.0`), `dannybastos`, `danielcherubini`, and `StillDeadcode/radiance`.
