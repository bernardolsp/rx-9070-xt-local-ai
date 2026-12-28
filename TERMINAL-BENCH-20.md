# Terminal-Bench 2.0 validation on one RX 9070 XT

This page records end-to-end Terminal-Bench 2.0 agent runs on one desktop PC with a 16 GB AMD Radeon RX 9070 XT (`gfx1201`), a 6-core Ryzen 5 7600X CPU, and 32 GB of DDR5-6000 RAM (`0 MiB` swap). We ran the first 15 deterministic tasks of `terminal-bench@2.0` inside rootless Podman containers using both Harbor's `terminus-2` harness and Harbor's built-in `Pi` harness (to replicate the methodology of the OpenEvals Local LLM Leaderboard).

![Terminal-Bench 2.0 Validation on RX 9070 XT](assets/radiance-terminal-bench-20.png)

## Summary results against OpenEvals leaderboard context

| Local model (RX 9070 XT, unified Radiance `v2.13.0+` Wave 4) | Harness and effort | Passed (`n=15`) | Non-timeout pass rate | Prefix cache hit rate | OpenEvals TB 2.1 context (`Pi`, `n=88`, cloud GPU) |
| --- | --- | ---: | ---: | ---: | --- |
| `eumesmobernas` Glimmer 1.5 Calib (`16.66 GiB`, `524K i6r`) | `Pi`, `xhigh`, `-n 1` | `12 / 15` (`80.0%`) | `12 / 14` (`85.7%`) | `97.8%` (`20.92M / 21.40M`) | `Q8_0` `80.7%`, `NVFP4` `75.9` to `78.4%`, `UD-Q4_K_XL` `74.7%` |
| `eumesmobernas` Glimmer 1.5 Calib (`16.66 GiB`, `524K i6r`) | `terminus-2`, `medium`, `-n 3` | `10 / 15` (`66.7%`) | `10 / 13` (`76.9%`) | `92.9%` (`4.67M / 5.03M`) | Two CPU-starved build timeouts at `-n 3` (`caffe-cifar-10` and `compile-compcert`) |
| `eumesmobernas` Breadchonk v4.0 (`37.04 GiB`, `512K i6r`) | `Pi`, `high`, `-n 1` | `10 / 15` (`66.7%`) | `10 / 14` (`71.4%`) | `93.1%` (`6.49M / 6.97M`) | Native `MXFP4` `79.5%`, `GSQ-RCO IQ2_XS` `81.6%`, `UD-Q4_K_XL` `86.4%` |
| `eumesmobernas` Breadchonk v3.0 (`37.04 GiB`, `512K i6r`, partial) | `terminus-2`, `low`, `-n 1` | `3 / 10` (`30.0%`) | `3 / 9` (`33.3%`) | Diagnostic abort | Stopped early after logs showed `low` effort rushed multi-step plans |

## Per-task pass matrix (first 15 deterministic tasks)

| Task | Glimmer `Pi xhigh` | Glimmer `T2 med` | Breadchonk v4 `Pi high` | Breadchonk v3 `T2 low` |
| --- | --- | --- | --- | --- |
| `adaptive-rejection-sampler` | FAIL | FAIL | FAIL | FAIL |
| `bn-fit-modify` | PASS | PASS | FAIL | FAIL |
| `break-filter-js-from-html` | PASS | PASS | PASS | PASS |
| `build-cython-ext` | PASS | PASS | PASS | PASS |
| `build-pmars` | PASS | PASS | PASS | PASS |
| `build-pov-ray` | PASS | PASS | PASS | FAIL |
| `caffe-cifar-10` | TMO | TMO | TMO | TMO |
| `cancel-async-tasks` | PASS | PASS | PASS | FAIL |
| `chess-best-move` | PASS | FAIL | FAIL | FAIL |
| `circuit-fibsqrt` | PASS | PASS | PASS | FAIL |
| `cobol-modernization` | PASS | PASS | PASS | N/A |
| `code-from-image` | PASS | PASS | PASS | N/A |
| `compile-compcert` | PASS | TMO | PASS | N/A |
| `configure-git-webserver` | FAIL | FAIL | FAIL | N/A |
| `constraints-scheduling` | PASS | PASS | PASS | N/A |

## What these runs showed

1. Calibrated `3.4 bpw` Glimmer reached `12 / 15` (`80.0%`, `95%` Wilson CI `54.8%` to `93.0%`, or `12 / 14 = 85.7%` non-timeout) once we switched from `terminus-2` at `medium` effort (`-n 3`) to Harbor `Pi` at `xhigh` effort (`-n 1`). It solved both `compile-compcert` and `chess-best-move`, and served `97.8%` of its `21.40M` input tokens from Radiance PR `#1823` reply-snapshot cache.
2. Reasoning effort and agent harness mattered more than small quantization differences on Breadchonk. At `reasoning_effort=low`, Breadchonk generated roughly `450` tokens per turn and marked `build-pov-ray` complete before copying the source files. Moving to `Breadchonk v4.0` with `Pi` and `reasoning_effort=high` (capped by `thinking-token-budget: 6144`) raised the pass rate from `30.0%` to `66.7%` (`71.4%` non-timeout), flipped `build-pov-ray`, `cancel-async-tasks`, and `circuit-fibsqrt` to PASS, and solved `compile-compcert`.
3. CPU core count caused every timeout on `caffe-cifar-10`. That task trains a Caffe CNN on CPU inside the container and hit `AgentTimeoutError` on all 4 runs regardless of model. Running `-n 1` instead of `-n 3` eliminated CPU contention during Coq and OCaml builds and fixed `compile-compcert` on both models.

## Honest limits of this measurement

1. Our local runs cover the first 15 deterministic tasks of `terminal-bench@2.0`, whereas the OpenEvals Local LLM Leaderboard evaluates 88 tasks of `terminal-bench@2.1` on cloud GPUs. On `n=15`, the `95%` Wilson confidence intervals are wide (`54.8%` to `93.0%` for `12 / 15`, and `41.7%` to `84.8%` for `10 / 15`). Because both sample size and task set differ, the OpenEvals rows serve strictly as directional context rather than a direct leaderboard tie.
2. `Breadchonk v3.0` (`terminus-2`, `low`) was aborted after 10 tasks once trajectory inspection confirmed that `low` reasoning effort caused premature stops. We moved directly to `Breadchonk v4.0` at `high` effort with `Pi`.
3. For full weight-quantization fidelity against untouched BF16 and native MXFP4 teachers across 7 out-of-distribution domains, read [KLD-AND-KV-ANALYSIS.md](KLD-AND-KV-ANALYSIS.md).

## How to reproduce with Harbor `Pi` and rootless Podman

Export `PODMAN_COMPOSE_WARNING_LOGS=false` so Podman does not print a compose banner into Harbor's agent setup command, and point `--base-url` at `http://host.containers.internal:18081/v1` so the `Pi` process inside the rootless container reaches `llama-swap` on the host:

```sh
export DOCKER_HOST="unix:///run/user/$(id -u)/podman/podman.sock"
export PODMAN_COMPOSE_WARNING_LOGS=false
export OPENAI_API_KEY="$(tr -d '\n' < ~/.config/local-ai/radiance.key)"

harbor run \
  -d terminal-bench@2.0 \
  -e podman \
  -a pi \
  -m openai/glimmer-1.5-30b \
  --base-url http://host.containers.internal:18081/v1 \
  --api-format openai_chat_completions \
  --ak reasoning_effort=xhigh \
  --ak context_window=262144 \
  -l 15 -n 1 -y
```

## Credits

- Benchmark harness and tasks: Harbor (`harbor-framework/harbor`), `Pi` coding agent (`@earendil-works/pi-coding-agent`), and the OpenEvals Local LLM Leaderboard (`OpenEvals/local-llm-leaderboard`).
- Fine-tunes and community recipes: `nerkyor` (`Coder393`), `gostar77` (Glimmer Hessians), `chleba` (`breadchonk-nano-95b` `v3.0` and `v4.0`), `dannybastos`, `danielcherubini`, and `StillDeadcode/radiance`.
