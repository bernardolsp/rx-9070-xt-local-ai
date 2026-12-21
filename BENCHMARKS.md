# What we measured on the RX 9070 XT

Links: [overview](README.md), [agent TL;DR](TLDR.md), [per-model results](models/README.md), [practical guide](GUIDE.md), [Openbot feature](openbot-eval/README.md), and [download the data](results/overview.csv).

Start with the task closest to yours. Each section explains what we counted and what could go wrong. Expand the longer tables to see individual runs.

| Question | Where to look |
|---|---|
| How long did two bug fixes take? | [Repository repairs](#oh-my-pi-repository-tasks) and [Strata memory use](#strata-repository-timing-and-memory) |
| Did the code pass its tests? | [Four Python functions](#python-coding-checks) and [larger output budgets](#coding-with-a-larger-output-budget) |
| Can the model find an exact value in a long log? | [Radiance](#qwen4-on-radiance), [tool calls](#agent-sessions) and [a lookup tool](#read-only-lookup-control) |
| How fast is the engine? | [Fixed workloads](#fixed-workloads), [server generation](#server-decode) and [streaming chat](#streaming-chat) |
| Did predicting several tokens at once help? | [Draft acceptance](#draft-acceptance) and [DFlash with a long prompt](#long-prefix-dflash-comparison) |
| How much energy did it use? | [Coding runs](#coding-power-and-memory) and [CPU and GPU power](#host-power) |
| Which files and builds did we use? | [Weights](#weights), [Glimmer quality](#glimmer-quant-quality) and [failed setups](#unsuccessful-configurations) |

## How to read the tables

The **Seconds** column tells you how long you waited. The rate in **tokens per second (t/s)** tells you how fast the model processed pieces of text. A faster model can take longer if it writes more.

- **Prefill (PP)** means reading new input. **Decode (TG)** means generating output, including reasoning.
- **Agent t/s** divides the output by the whole job time, including tools. **Decode t/s** counts only generation time.
- **Capacity** is the space available for the conversation. **Reused** counts tokens the engine already processed and kept in its cache.
- **GPU Wh** measures energy used by the graphics card. **W** measures power at a given moment or averaged over an interval.

The [overview CSV](results/overview.csv) has 144 records. Some engine experiments have extra measurements here. Run names connect related rows across tables. A blank or dash means the measurement was unavailable or didn’t apply.

[Split KV results](models/split-kv.md) compare two cache layouts at matched prompt depths. `swa` identifies the patched engine, not the layout. `kv_swa` records an explicit sliding-window override. Blank means no override. The `swa-*-uniform` controls use Q4_0 throughout.

## Coding tasks

### oh-my-pi repository tasks

**Inkling on Nib at low effort finished both fixes in 30.08 s.** Glimmer at low effort took 36.17 s. Both passed all 40 tests. The full table includes [earlier control runs](GUIDE.md#addendum). See [why Cascade got credit for just one fix](openbot-eval/REPAIRS.md).

Each agent started with fresh copies of two broken projects. The invoice code already passed 7 of 18 hidden tests. The shuttle code passed 4 of 16. We counted a repair only if the agent changed the requested source, stayed in scope, ran the tests, passed every visible and hidden case and exited cleanly.

**Seconds** covers both agent sessions, excluding model loading and hidden grading. **Longest call** is the largest single reply in tokens. [Test setup](README.md#test-system-and-methods) · [oh-my-pi version](results/omp-release.tsv)

<details>
<summary>Compare all 20 setups on both fixes</summary>

| Run | Profile | Capacity | Effort / temp | Repairs | Tools | Output | Longest call | Decode t/s | Agent t/s | Seconds | GPU Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen-direct-r1 | qwen-code | 65536 | off / T=0.7 | 2/2 | 14 | 2598 | 585 | 132.8 | 94.0 | 27.63 | 1.02 |
| nib-low-1 | nib | 307200 | low / T=1 | 2/2 | 11 | 3453 | 1908 | 136.5 | 114.8 | 30.08 | 2.35 |
| nib-none-1 | nib | 307200 | none / T=1 | 2/2 | 12 | 4135 | 2517 | 139.4 | 117.0 | 35.34 | 2.75 |
| code-long-r1 | code-long | 65536 | low / T=0 | 2/2 | 11 | 2113 | 583 | 84.8 | 58.4 | 36.17 | 2.59 |
| swa-g3-low-r1 | glimmer-swa | 131072 | low / T=0 | 2/2 | 11 | 2292 | 579 | 83.4 | 57.7 | 39.73 | 2.73 |
| swa-ink-low-r1 | inkling-swa | 307200 | low / T=0 | 2/2 | 9 | 3177 | 1337 | 64.7 | 52.6 | 60.41 | 3.87 |
| swa-g3-high-r1 | glimmer-swa | 131072 | high / T=1 | 2/2 | 13 | 4453 | 2121 | 73.1 | 61.0 | 72.95 | 5.51 |
| swa-ink-high-r1 | inkling-swa | 307200 | high / T=1 | 2/2 | 14 | 8317 | 3981 | 59.7 | 53.2 | 156.35 | 9.90 |
| code-fixed-r1 | code-fixed | 65536 | low / T=0 | 2/2 | 12 | 2634 | 737 | 82.1 | 60.8 | 43.35 | 3.27 |
| inkling-r1 | inkling | 65536 | low / T=0 | 2/2 | 8 | 2279 | 1206 | 65.2 | 50.0 | 45.58 | 2.98 |
| qwen-high-r1 | qwen-code | 65536 | high / T=1 | 2/2 | 14 | 7344 | 1997 | 145.7 | 125.8 | 58.38 | 3.46 |
| everyday-r1 | everyday | 65536 | low / T=0 | 2/2 | 13 | 1973 | 513 | 36.1 | 30.5 | 64.75 | 5.12 |
| nib-high-1 | nib | 307200 | high / T=1 | 2/2 | 15 | 8250 | 4146 | 136.1 | 122.9 | 67.13 | 5.38 |
| code-base-r1 | code-base | 65536 | low / T=0 | 2/2 | 12 | 2290 | 615 | 38.4 | 32.9 | 69.69 | 5.63 |
| qwen-code-r1 | qwen-code | 65536 | low / T=0 | 2/2 | 14 | 10046 | 5574 | 157.5 | 138.7 | 72.44 | 4.42 |
| qwen-r1 | qwen | 65536 | low / T=0 | 2/2 | 17 | 9207 | 3123 | 113.3 | 102.8 | 89.55 | 5.69 |
| glimmer-high-r1 | code-long | 65536 | high / T=1 | 2/2 | 12 | 6219 | 1916 | 70.8 | 62.9 | 98.94 | 7.81 |
| maya-stage65-r2 | maya | 65536 | high / T=1.0 | 2/2 | 14 | 5565 | 1896 | 51.7 | 46.1 | 120.66 | 5.84 |
| nemo-low-1 | nemo | 65536 | low / T=1.0 | 2/2 | 12 | 4107 | 1713 | 45.0 | 30.6 | 134.28 | 6.3 |
| inkling-high-r1 | inkling | 65536 | high / T=1 | 2/2 | 14 | 7987 | 3105 | 62.0 | 56.6 | 141.12 | 9.33 |
| nemo-high-2 | nemo | 65536 | high / T=1.0 | 2/2 | 12 | 7292 | 3541 | 46.7 | 39.8 | 183.16 | 9.69 |
| nemo-high-1 | nemo | 65536 | high / T=1.0 (control) | 2/2 | 13 | 8096 | 3042 | 44.8 | 37.6 | 215.54 | 10.11 |
| nemo-long-high-1 | nemo-long | 307200 | high / T=1.0 | 2/2 | 15 | 12870 | 3916 | 33.4 | 30.6 | 420.17 | 15.69 |
| cascade-1 | cascade | 65536 | thinking / T=1 | 1/2 | 28 | 26674 | 9443 | 83.9 | 71.7 | 372.22 | 9.32 |

</details>

<details>
<summary>Inspect the 40 individual repairs and their test results</summary>

**Scope** checks that the target changed, other original files stayed intact and no extra top-level files appeared. **Test run** records whether the agent invoked unittest through its shell. **Visible** shows the grader’s own rerun of those examples. An expected failure before the fix can count as a tool error. **Requests** counts model calls. **Peak input** includes cached tokens.

| Run | Task | Hidden | Scope | Test run | Visible | Requests | Tools | Tool errors | Peak input | Output | Seconds | GPU Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cascade-1 | credit | 18/18 | pass | yes | 3/3 | 8 | 10 | 2 | 10719 | 6030 | 88.555 | 2.164 |
| cascade-1 | shuttle | 16/16 | pass | yes | 3/3 | 14 | 18 | 7 | 26654 | 20644 | 283.666 | 7.152 |
| code-base-r1 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 6612 | 1052 | 34.83 | 2.784 |
| code-base-r1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 7204 | 1238 | 34.857 | 2.848 |
| code-fixed-r1 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 7205 | 1299 | 23.191 | 1.729 |
| code-fixed-r1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 7313 | 1335 | 20.155 | 1.537 |
| code-long-r1 | credit | 18/18 | pass | yes | 3/3 | 4 | 5 | 0 | 6827 | 952 | 19.418 | 1.347 |
| code-long-r1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 7146 | 1161 | 16.748 | 1.242 |
| everyday-r1 | credit | 18/18 | pass | yes | 3/3 | 6 | 7 | 0 | 6649 | 1094 | 37.536 | 2.959 |
| everyday-r1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 7049 | 879 | 27.21 | 2.157 |
| glimmer-high-r1 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 8600 | 2811 | 48.073 | 3.714 |
| glimmer-high-r1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 9181 | 3408 | 50.862 | 4.093 |
| inkling-high-r1 | credit | 18/18 | pass | yes | 3/3 | 7 | 7 | 0 | 8551 | 3184 | 60.301 | 3.978 |
| inkling-high-r1 | shuttle | 16/16 | pass | yes | 3/3 | 7 | 7 | 0 | 10192 | 4803 | 80.818 | 5.353 |
| inkling-r1 | credit | 18/18 | pass | yes | 3/3 | 4 | 4 | 0 | 6339 | 714 | 19.24 | 1.269 |
| inkling-r1 | shuttle | 16/16 | pass | yes | 3/3 | 4 | 4 | 0 | 7365 | 1565 | 26.343 | 1.711 |
| maya-stage65-r2 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 7390 | 2288 | 51.949 | 2.448 |
| maya-stage65-r2 | shuttle | 16/16 | pass | yes | 3/3 | 7 | 8 | 1 | 8331 | 3277 | 68.715 | 3.389 |
| nemo-high-1 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 7605 | 2611 | 90.467 | 3.775 |
| nemo-high-1 | shuttle | 16/16 | pass | yes | 3/3 | 6 | 7 | 0 | 10810 | 5485 | 125.071 | 6.337 |
| nemo-high-2 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 7465 | 2395 | 71.57 | 3.743 |
| nemo-high-2 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 9520 | 4897 | 111.586 | 5.948 |
| nemo-long-high-1 | credit | 18/18 | pass | yes | 3/3 | 6 | 7 | 0 | 8009 | 2951 | 114.394 | 3.867 |
| nemo-long-high-1 | shuttle | 16/16 | pass | yes | 3/3 | 7 | 8 | 1 | 14032 | 9919 | 305.773 | 11.825 |
| nemo-low-1 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 6001 | 806 | 54.086 | 2.204 |
| nemo-low-1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 8796 | 3301 | 80.19 | 4.1 |
| nib-high-1 | credit | 18/18 | pass | yes | 3/3 | 7 | 8 | 0 | 8224 | 2866 | 22.743 | 1.774 |
| nib-high-1 | shuttle | 16/16 | pass | yes | 3/3 | 6 | 7 | 0 | 10940 | 5384 | 44.39 | 3.603 |
| nib-low-1 | credit | 18/18 | pass | yes | 3/3 | 4 | 5 | 0 | 6709 | 1060 | 8.978 | 0.672 |
| nib-low-1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 8268 | 2393 | 21.106 | 1.675 |
| nib-none-1 | credit | 18/18 | pass | yes | 3/3 | 6 | 6 | 0 | 6968 | 1313 | 11.281 | 0.835 |
| nib-none-1 | shuttle | 16/16 | pass | yes | 3/3 | 5 | 6 | 0 | 8665 | 2822 | 24.055 | 1.92 |
| qwen-code-r1 | credit | 18/18 | pass | yes | 3/3 | 6 | 7 | 0 | 7918 | 2722 | 23.654 | 1.186 |
| qwen-code-r1 | shuttle | 16/16 | pass | yes | 3/3 | 6 | 7 | 1 | 13131 | 7324 | 48.783 | 3.23 |
| qwen-direct-r1 | credit | 18/18 | pass | yes | 3/3 | 6 | 7 | 0 | 6434 | 1158 | 15.044 | 0.532 |
| qwen-direct-r1 | shuttle | 16/16 | pass | yes | 3/3 | 6 | 7 | 1 | 6910 | 1440 | 12.584 | 0.487 |
| qwen-high-r1 | credit | 18/18 | pass | yes | 3/3 | 5 | 6 | 0 | 7880 | 3266 | 27.365 | 1.628 |
| qwen-high-r1 | shuttle | 16/16 | pass | yes | 3/3 | 7 | 8 | 1 | 9168 | 4078 | 31.011 | 1.837 |
| qwen-r1 | credit | 18/18 | pass | yes | 3/3 | 6 | 7 | 0 | 8448 | 2962 | 31.627 | 1.909 |
| qwen-r1 | shuttle | 16/16 | pass | yes | 3/3 | 9 | 10 | 3 | 12125 | 6245 | 57.925 | 3.779 |

</details>

### Strata repository timing and memory

The [Strata experiments](STRATA-NEMO.md) tracked how much memory remained available during each fix. The 20 GiB runs include swap traffic and reads across the entire drive, including other programs. Monitoring excluded startup. We didn’t collect those counters for automatic placement.

The engine reports prompt and generation time separately. Reasoning tokens are part of the output. Repeated requests can count the same cached text several times.

| Run | Task | Prompt s | Decode s | Reasoning | Cached tokens | Min available MiB | Swap in MiB | Swap out MiB | NVMe GiB |
|---|---|---|---|---|---|---|---|---|---|
| nemo-high-1 | credit | 23.96 | 65.25 | 2000 | 23861 | – | – | – | – |
| nemo-high-1 | shuttle | 7.89 | 115.43 | 4535 | 39898 | – | – | – | – |
| nemo-high-2 | credit | 17.73 | 52.78 | 1802 | 23827 | 6848 | 0.03 | 0.0 | 19.347 |
| nemo-high-2 | shuttle | 7.09 | 103.45 | 4189 | 32424 | 6273 | 0.05 | 0.24 | 14.382 |
| nemo-long-high-1 | credit | 12.52 | 100.66 | 2319 | 30403 | 6528 | 0.0 | 0.01 | 36.303 |
| nemo-long-high-1 | shuttle | 19.89 | 284.61 | 7812 | 56555 | 5253 | 0.04 | 5.45 | 67.679 |
| nemo-low-1 | credit | 33.67 | 18.65 | 373 | 21374 | 7534 | 154.41 | 804.77 | 27.446 |
| nemo-low-1 | shuttle | 6.43 | 72.6 | 2233 | 29895 | 7344 | 12.23 | 0.0 | 18.777 |

### Python coding checks

**Glimmer passed all four tasks in 33.2 s with adaptive drafting.** A repeat took 33.4 s. With drafting off or fixed at 15 tokens, the same build passed only one of 36 scheduling cases.

We tested four functions covering free time slots, escaped fields, a cache with expiration and eviction, and scheduling. Each had to pass **36 of 36** unseen cases. The tests check behavior. They tell us little about code style, algorithmic complexity or editing a repository.

- Each attempt used greedy decoding, seed 42 and up to 1,792 tokens including reasoning. We chose low effort where available. Cascade used thinking mode.
- **Capped** counts unfinished replies. **Seconds** includes prompt processing and reasoning, excluding load time and grading.
- `mtp2` uses two-token prediction. `code-g3` and `adapt-repeat` use our adaptive patch. `off` and `fixed15` use the same executable with different draft settings.

| Run | Weights | Engine | Free slots | Escaped fields | TTL + LRU | Scheduling | Tasks passed | Seconds | Capped |
|---|---|---|---|---|---|---|---|---|---|
| code-qw | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 36/36 | 36/36 | 0/36 | 0/36 | 2/4 | 44.53 | 2 |
| code-qw-mtp2 | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 36/36 | 36/36 | 0/36 | 0/36 | 2/4 | 35.67 | 2 |
| code-g4 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 36/36 | 36/36 | 36/36 | 36/36 | 4/4 | 73.55 | 0 |
| code-g3 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 36/36 | 36/36 | 36/36 | 36/36 | 4/4 | 33.2 | 0 |
| code-ki | Glimmer KLDQ IQ3_S | llama.cpp Vulkan | 36/36 | 36/36 | 36/36 | 1/36 | 3/4 | 77.37 | 0 |
| code-ink | Inkling 2 Mini UD-Q3_K_XL | llama.cpp ROCm | 36/36 | 36/36 | 0/36 | 0/36 | 2/4 | 78.84 | 2 |
| code-cas | NVIDIA Cascade 3 Q4_0 experts Q8_0 | llama.cpp Vulkan | 0/36 | 0/36 | 0/36 | 0/36 | 0/4 | 81.55 | 4 |
| code-nemo | NemoChonk Nano UD-IQ2_XXS | llama.cpp Vulkan | 36/36 | 36/36 | 0/36 | 0/36 | 2/4 | 146.76 | 2 |
| code-g3-off | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 36/36 | 36/36 | 36/36 | 1/36 | 3/4 | 66.11 | 0 |
| code-g3-fixed15 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 36/36 | 36/36 | 36/36 | 1/36 | 3/4 | 40.6 | 0 |
| code-g3-adapt-repeat | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 36/36 | 36/36 | 36/36 | 36/36 | 4/4 | 33.4 | 0 |

### Coding with a larger output budget

**More room didn’t guarantee a finished answer.** Qwen4 still ran out of space on both problems when we raised the cap to 4,096 tokens and kept low effort and temperature zero (`budget-qw`). Direct answers (`sample-qw-off`) finished both but missed 28 of 36 cache cases.

Qwen4 used two-token prediction throughout. The other sampled runs used the [high-effort settings](SAMPLING.md), with adaptive drafting for `sample-g3`. Each setup got one attempt per task.

Cascade had a different budget. Its 2/4 score covers all four functions at 16,384 tokens each with seed 42. The two task columns below show just the cache and scheduling results.

| Run | Weights | Engine | TTL + LRU | Scheduling | Tasks passed | Seconds | Capped |
|---|---|---|---|---|---|---|---|
| sample-qw-off | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 8/36 | 36/36 | 1/2 | 10.99 | 0 |
| sample-qw | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 0/36 | 0/36 | 0/2 | 63.14 | 2 |
| sample-g4 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 36/36 | 0/36 | 1/2 | 223.69 | 1 |
| budget-qw | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 0/36 | 0/36 | 0/2 | 58.14 | 2 |
| sample-g3 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 0/36 | 0/36 | 0/2 | 141.51 | 2 |
| code-cas-long | NVIDIA Cascade 3 Q4_0 experts Q8_0 | llama.cpp Vulkan | 0/36 | 5/36 | 2/4 | 339.21 | 0 |

### Coding power and memory

These four-function runs include startup, grading and shutdown. That makes the timing window longer than in the [function test table](#python-coding-checks). We sampled GPU power about every 250 ms and summed energy over the run. Output includes reasoning. Models split text differently and some stopped mid-answer.

See [host power](#host-power) for CPU measurements.

| Run | Context | K/V | Output | Seconds | Mean GPU W | GPU Wh | Peak MiB | Peak junction °C |
|---|---|---|---|---|---|---|---|---|
| code-qw | 65536 | q8_0 | 4850 | 54.5 | 179.8 | 2.72 | 14512 | 75.0 |
| code-qw-mtp2 | 65536 | q8_0 | 4927 | 40.9 | 204.5 | 2.32 | 15188 | 80.0 |
| code-g4 | 65536 | f16 | 2593 | 81.5 | 270.3 | 6.12 | 15511 | 85.0 |
| code-g3 | 8192 | q8_0 | 2599 | 41.9 | 229.4 | 2.67 | 15060 | 85.0 |
| code-ki | 524288 | q8_0 | 3140 | 84.3 | 278.1 | 6.51 | 15809 | 88.0 |
| code-ink | 8192 | f16 | 5296 | 84.8 | 240.8 | 5.67 | 13783 | 84.0 |
| code-cas | 8192 | f16 | 7168 | 91.2 | 89.0 | 2.25 | 15501 | 68.0 |
| code-nemo | 8192 | f16 | 5072 | 158.7 | 67.5 | 2.98 | 14607 | 60.0 |
| code-g3-off | 8192 | q8_0 | 2466 | 72.8 | 274.0 | 5.54 | 13016 | 88.0 |
| code-g3-fixed15 | 8192 | q8_0 | 2686 | 45.2 | 265.4 | 3.33 | 15058 | 88.0 |
| code-g3-adapt-repeat | 8192 | q8_0 | 2599 | 37.9 | 251.4 | 2.65 | 15060 | 87.0 |

## Model files and long prompts

### Weights

We checked each download below against its SHA-256 digest. The table shows the first part of each digest. The [full list](results/models.txt) also includes the Radiance model file. See [engine builds](results/engines.tsv) for the software versions.

<details>
<summary>See the 26 files, publisher links and checksum prefixes</summary>

| File | Publisher | SHA-256 prefix |
|---|---|---|
| [Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | meta-models | ded20b3bb3e9 |
| [dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) | meta-models | f60ab6dee108 |
| [Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2f2d818a542e31d00203291df69713c8fbbf11bf/Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf) | unsloth | 8a52c27e22b8 |
| [Inkling-2-Mini-UD-Q3_K_XL.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q3_K_XL.gguf) | unsloth | e2d03e8c92ac |
| [dspark-Inkling-2-Mini-Q8_0.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf) | unsloth | 3da00cf7c31b |
| [NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf) | unsloth | 72a642e0b534 |
| [Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q3_K_M.gguf](https://huggingface.co/Akahsizrr/Muse-Glimmer-1.5-30B-KLDQ-v4-GGUF/blob/ceddba8cf73e74c76dae1dfb22422260ef6536ac/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q3_K_M.gguf) | Akahsizrr | e66a6417707b |
| [Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf](https://huggingface.co/Akahsizrr/Muse-Glimmer-1.5-30B-KLDQ-v4-GGUF/blob/ceddba8cf73e74c76dae1dfb22422260ef6536ac/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf) | Akahsizrr | ba47aae11691 |
| [Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | ISTA-DASLab | 6c9edd5ee791 |
| [Muse-Glimmer-1.5-30B-TQ_M.gguf](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQ/blob/75d3cb97f547d0ef5c77f651de86edc5b1770e2f/Muse-Glimmer-1.5-30B-TQ_M.gguf) | YTan2000 | 5005af703cd5 |
| [Qwen4-35B-A3B-ngram-Q8_0.gguf](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | ISTA-DASLab | 537fac733dd3 |
| [Qwen4-35B-A3B-Compact.strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/7075570aadec5c33168c9295521d032bc2b83c48/Qwen4-35B-A3B-Compact.strata) | strata-engine | 57bd0ebba181 |
| [Inkling-2-Mini-UD-Q3_K_XL.gguf_file](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Old_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file) | unsloth | f72f396d1b47 |
| [Inkling-2-Mini-UD-Q4_K_XL.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf) | unsloth | e64276656f07 |
| [model.ptn](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/native-int4/model.ptn) | meta-models | 2beb74572cfe |
| [dflash2.ptn](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/native-int4/dflash2.ptn) | meta-models | 3d4b1b19bfe8 |
| [cascade-3-Q4_0-experts-Q8_0.gguf](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/blob/9f05e941b64ea074ffef4bc4db71739ec5228a4d/cascade-3-Q4_0-experts-Q8_0.gguf) | Jpluethe | 7c339b1f80e0 |
| [dflash2-Qwen4-35B-A3B-Q8_0.gguf](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/blob/90c21e219ee542ceaf02bb5e55adaf34688e7c56/dflash2-Qwen4-35B-A3B-Q8_0.gguf) | foobarbif | 1e439e77bc50 |
| [Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/blob/376876d5c1a89df5d7987fa0c2bcbf125e920f3d/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf) | maternion | fb1401ea6354 |
| [NemoChonk-Nano-95B-A7B-Compact.strata](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/blob/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36/NemoChonk-Nano-95B-A7B-Compact.strata) | strata-engine | 27d479070590 |
| [NemoChonk-Nano-95B-A7B-DMTP5.strata](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/blob/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36/NemoChonk-Nano-95B-A7B-DMTP5.strata) | strata-engine | af6e03223b72 |
| [Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/blob/f0da1097633dd7c2f5733e4077cff861be122245/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf) | ISTA-DASLab | 8a3515374c3c |
| [mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf.Q2_K.gguf](https://huggingface.co/DevQuasar/mistralai.NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/21302295e1bb49bb05077b905d95b808941ce03a/Q2_K/mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf.Q2_K.gguf) | DevQuasar | 3ae5257bf3ab |
| [mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) | unsloth | 634a6f417421 |
| [model.safetensors](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/model.safetensors) | incoai | 217980ab00d1 |
| [NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/blob/89cb2ae0efe74029f0112f2d41bcd91a1a1f5025/Maya-S/NemoChonk-Nano-95B-A7B-Preview-Maya-S-IQ2_M.gguf) | peasantsmith | 72fc45471a23 |

</details>

### Qwen4 on Radiance

Radiance (v2.11.0) is a standalone Linux HIP engine for AMD RDNA4 (`gfx1201`) and Strix Halo GPUs that loads `.rad` containers with bundled DFlash2 drafting and tiered experts across VRAM, RAM, and disk. It is our preferred setup for Qwen4-35B-A3B long prompts and autonomous coding.

At 400,090 input tokens, Radiance reached the first token in 67.24 s and found two of three labels. Strata needed about 141 s and returned an empty list twice. Use a search tool to make sure that exact identifiers are right.

We run a patched 2.11.0 build with the two chain-room decode switches from [issue #1481](https://codeberg.org/StillDeadcode/radiance/issues/1481). On this card they raise decode by 15.0% on code and 15.4% on prose with prefill unchanged; see [the model page](models/qwen4-35b-a3b/radiance-iq4r-v4.md#decode-switches-on-2.11.0).


| Input tokens | Capacity | Radiance prefill t/s | Radiance first token | Strata first token | Radiance labels | Strata labels |
|---:|---:|---:|---:|---:|---:|---:|
| 36,864 | 65,536 | 8,874 | 4.16 s | 11.45 s | 1/1 | 1/1 |
| 250,094 | 262,144 | 7,305 | 34.26 s | — | 2/3 | — |
| 300,078 | 307,200 | 6,902 | 43.51 s | 105.53 s | 3/3 | 0/3 |
| 400,090 | 458,752 | 5,952 | 67.24 s | 140.97 s | 2/3 | 0/3 |

#### Did the answers parse?

**All three long Radiance responses failed strict JSON parsing.** The model put Markdown fences around each array. Once we removed those fences, the 250K answer missed the last label, the 300K answer had all three and the 400K answer missed the first.

Each Radiance row used a fresh server with a loaded model, an arithmetic warmup and zero prompt reuse. We sent token IDs directly at temperature zero with thinking off. The long prompts requested three labels from 6%, 51% and 94% of a synthetic build log. The records change with length. One sample per length cannot establish a reliable recall limit. The [staged tool sessions](#agent-sessions) below used a different method.

#### What happened on the next question?

The 400K lookup generated 36 tokens at 83.5 t/s. A follow-up asking for a Python parser reused 397,312 of 400,073 input tokens. It reached first token in 0.88 s and decoded at 163.1 t/s. Generation stopped at the 512-token limit and the code was ungraded.

<details>
<summary>Radiance and Strata settings, background activity and repeat timing</summary>

We built [Radiance 2.11.0](https://codeberg.org/StillDeadcode/radiance/src/commit/127f164786e107d2c93c7021d9711db1c06a4a43) for text with HIP 7.1 and Clang 21 on gfx1201. The [IQ4R-V4 weights with DFlash2](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4/tree/06609aefa644dce1b3dfeb87b3e08f3f7c23bf4b) ran with INT8 KV, draft depth three, tiered experts, a 12 GiB host pool and disk-backed n-grams. We adapted the [single-slot configuration](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks/blob/main/configs/radiance-qwen4-pi-448.yaml) with 4,096-token batches, 32 checkpoint slots and 256 MiB GPU headroom. The [Openbot run](openbot-eval/README.md) used this setup at 307,200 capacity with high-effort sampling.

Strata used GSQ-RCO IQ3_XXS, INT8 KV, 7,168-token batches and two-token speculation. The long runs kept 32,768 KV cells per QSA layer on the GPU. We retained the default RoPE settings despite a warning about a 262,144-token training limit.

CPU compilation and a download overlapped the 300K and first 400K Strata tests. The repeat at 400K ran with one compiler process remaining and the download finished. First-token time differed by 0.08 s. The comparison covers both deployments, including their different weights and drafting methods.

</details>

### Agent sessions

**Qwen4 on Vulkan got the tool call right at 250,272 tokens and wrong at 300,278.** These requests reused earlier text. The [Radiance test](#qwen4-on-radiance) started each lookup with an empty prompt cache.

We placed labels 6%, 51% and 94% of the way through a synthetic log. Qwen4 and Glimmer split the same line into different numbers of tokens, so we adjusted the line count to keep input lengths comparable.

1. **Call** checks the tool name, exact labels and their order.
2. **Receipt** checks the next response after a simulated tool result. It can pass even after a wrong call.
3. **Crosscheck** asks for the labels in reverse order with more explicit instructions. We never supply the answers.

Input includes cached tokens and chat formatting. Prompt speed covers new tokens. Elapsed time includes reading and generation for that request. Greedy Glimmer used low effort unless marked otherwise.

<details>
<summary>Inspect all 45 calls, receipts and crosschecks</summary>

| Run | Quant | Cap | K/V | Step | Input | Reused | Prompt t/s | Decode t/s | Seconds | Exact |
|---|---|---|---|---|---|---|---|---|---|---|
| g4-64 | Meta Glimmer INT4 Q4_K | 65536 | f16/f16 | call | 8752 | 0 | 1094.2 | 34.3 | 12.143 | pass |
| g4-64 | Meta Glimmer INT4 Q4_K | 65536 | f16/f16 | receipt | 8845 | 8753 | 373.3 | 35.8 | 0.729 | pass |
| g4-64 | Meta Glimmer INT4 Q4_K | 65536 | f16/f16 | call | 30746 | 8717 | 1100.0 | 35.2 | 23.713 | pass |
| g4-64 | Meta Glimmer INT4 Q4_K | 65536 | f16/f16 | receipt | 30839 | 30747 | 382.8 | 34.8 | 0.747 | pass |
| g4-64 | Meta Glimmer INT4 Q4_K | 65536 | f16/f16 | call | 60748 | 30711 | 980.6 | 33.7 | 34.498 | pass |
| g4-64 | Meta Glimmer INT4 Q4_K | 65536 | f16/f16 | receipt | 60841 | 60749 | 341.3 | 32.3 | 0.833 | pass |
| g4-320 | Meta Glimmer INT4 Q4_K | 327680 | q8_0/q4_0 | call | 120752 | 0 | 767.1 | 33.0 | 162.042 | pass |
| g4-320 | Meta Glimmer INT4 Q4_K | 327680 | q8_0/q4_0 | receipt | 120845 | 120753 | 274.7 | 30.5 | 0.954 | pass |
| g4-320 | Meta Glimmer INT4 Q4_K | 327680 | q8_0/q4_0 | call | 250756 | 120717 | 485.4 | 29.2 | 272.449 | fail |
| g4-320 | Meta Glimmer INT4 Q4_K | 327680 | q8_0/q4_0 | receipt | 250849 | 250757 | 150.0 | 28.5 | 1.345 | pass |
| g4-320 | Meta Glimmer INT4 Q4_K | 327680 | q8_0/q4_0 | call | 300750 | 250721 | 388.1 | 28.7 | 133.547 | fail |
| g4-320 | Meta Glimmer INT4 Q4_K | 327680 | q8_0/q4_0 | receipt | 300843 | 300751 | 155.9 | 28.5 | 1.349 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | call | 120752 | 0 | 949.7 | 38.3 | 131.128 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | receipt | 120845 | 120753 | 351.4 | 38.1 | 0.793 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | crosscheck | 120779 | 120718 | 161.8 | 38.5 | 4.102 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | call | 250756 | 120717 | 634.3 | 35.8 | 209.104 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | receipt | 250849 | 250757 | 192.1 | 35.6 | 1.135 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | crosscheck | 250783 | 250722 | 165.9 | 35.7 | 4.851 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | call | 300750 | 250721 | 517.7 | 34.8 | 101.275 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | receipt | 300843 | 300751 | 261.6 | 34.6 | 1.051 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | crosscheck | 300777 | 300716 | 150.3 | 34.9 | 4.742 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | call | 400752 | 300715 | 463.7 | 33.0 | 221.242 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | receipt | 400845 | 400753 | 237.8 | 32.9 | 1.151 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | crosscheck | 400779 | 400718 | 126.6 | 33.1 | 5.595 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | call | 500754 | 400717 | 382.7 | 31.7 | 266.614 | fail |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | receipt | 500847 | 500755 | 127.1 | 31.6 | 1.575 | pass |
| ki-512 | Glimmer KLDQ IQ3_S | 524288 | q8_0/q8_0 | crosscheck | 500781 | 500720 | 109.7 | 31.8 | 6.381 | fail |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | call | 8272 | 0 | 1944.0 | 69.0 | 5.868 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | receipt | 8353 | 8268 | 447.6 | 100.6 | 0.272 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | crosscheck | 8302 | 8012 | 1007.0 | 110.9 | 1.273 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | call | 30272 | 8042 | 2280.3 | 111.3 | 10.734 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | receipt | 30353 | 30268 | 496.3 | 99.1 | 0.258 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | crosscheck | 30302 | 30012 | 728.0 | 103.4 | 1.458 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | call | 60280 | 30042 | 2154.0 | 106.9 | 15.068 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | receipt | 60361 | 60276 | 484.4 | 99.6 | 0.264 | pass |
| qw-agent | Qwen4 GSQ-RCO IQ3_XXS | 65536 | q8_0/q8_0 | crosscheck | 60310 | 60020 | 1018.1 | 96.5 | 1.559 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | call | 120274 | 0 | 1520.0 | 66.6 | 80.781 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | receipt | 120355 | 120270 | 418.1 | 90.0 | 0.309 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | crosscheck | 120304 | 120142 | 293.5 | 85.3 | 1.998 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | call | 250272 | 120172 | 1309.5 | 92.7 | 100.564 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | receipt | 250353 | 250268 | 427.0 | 84.0 | 0.485 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | crosscheck | 250302 | 250140 | 583.0 | 93.3 | 1.663 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | call | 300278 | 250170 | 1197.7 | 89.0 | 43.263 | fail |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | receipt | 300359 | 300274 | 356.4 | 79.2 | 0.598 | pass |
| qw-300 | Qwen4 GSQ-RCO IQ3_XXS | 307200 | q4_0/q4_0 | crosscheck | 300308 | 300146 | 532.2 | 88.0 | 1.847 | fail |

</details>

### Read-only lookup control

**Glimmer got every lookup right when we kept the log outside the model.** Even for 499,996 tokens of records, the largest prompt was just 1,013 tokens.

The model requested three job IDs. The client checked the IDs, fetched those records from a local dictionary and verified the labels before sending a simulated receipt. We used the same data and expected answers as the direct KLDQ test.

Corpus size uses Glimmer’s token count. **Seconds** sums the chat calls. **Index ms** shows the separate cost of building the dictionary.

| Run | Corpus tokens | Records | Index ms | Largest input | Seconds | IDs | Labels | Receipt |
|---|---|---|---|---|---|---|---|---|
| ki-lookup | 119994 | 8571 | 0.92 | 1013 | 8.23 | pass | pass | pass |
| ki-lookup | 249998 | 17857 | 2.19 | 1013 | 7.24 | pass | pass | pass |
| ki-lookup | 299992 | 21428 | 2.34 | 1013 | 7.2 | pass | pass | pass |
| ki-lookup | 399994 | 28571 | 3.53 | 1013 | 7.12 | pass | pass | pass |
| ki-lookup | 499996 | 35714 | 3.87 | 1013 | 7.25 | pass | pass | pass |

## Engine speed

[Fixed tests](#fixed-workloads) · [RustingStrata](#rustingstrata) · [NemoChonk](#nemochonk-compact-on-strata-hip) · [Strata](#strata-hip-on-gfx1201)

### Fixed workloads

These tests separate reading speed from writing speed. `llama-bench` runs prompt processing (PP) and generation (TG) independently, usually three times each. Rates show tokens per second and the sample standard deviation. **µbatch** is the physical batch size. **MiB** shows peak video memory across the device, sampled every 250 ms.

<details>
<summary>Compare 28 fixed workloads</summary>

| Run | GGUF | Engine | KV | µbatch | PP/TG | Depth | Reps | PP t/s | TG t/s | MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| g4-vk | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1142.66 ± 9.2 | 37.04 ± 0.03 | 14554 |
| g4-vk-q8 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | q8_0 | 256 | 512/128 | 0 | 3 | 1115.94 ± 7.51 | 36.33 ± 0.02 | 14564 |
| g4-vk-b512 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | f16 | 512 | 512/128 | 0 | 3 | 1264.3 ± 1.2 | 36.94 ± 0.02 | 14777 |
| g4-weave | Meta Glimmer INT4 Q4_K | Inkweave Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1103.64 ± 1.41 | 36.31 ± 0.01 | 14566 |
| g4-hip | Meta Glimmer INT4 Q4_K | llama.cpp ROCm | f16 | 256 | 512/128 | 0 | 3 | 1344.48 ± 12.19 | 34.23 ± 0.01 | 14889 |
| g4-vk-depth | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | f16 | 512 | 0/128 | 8192 | 3 | – | 36.45 ± 0.03 | 15006 |
| g3-vk | Unsloth Glimmer UD-Q3_K_XL | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1093.46 ± 0.99 | 39.51 ± 0.16 | 13057 |
| g3-hip | Unsloth Glimmer UD-Q3_K_XL | llama.cpp ROCm | f16 | 256 | 512/128 | 0 | 3 | 1328.82 ± 13.78 | 34.65 ± 0.02 | 13392 |
| ink-vk | Inkling 2 Mini UD-Q3_K_XL | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1319.58 ± 141.65 | 65.58 ± 4.3 | 13281 |
| ink-hip | Inkling 2 Mini UD-Q3_K_XL | llama.cpp ROCm | f16 | 256 | 512/128 | 0 | 3 | 1399.47 ± 9.29 | 70.54 ± 0.03 | 13720 |
| nemo-vk22 | NemoChonk Nano UD-IQ2_XXS | llama.cpp Vulkan | f16 | 128 | 512/128 | 0 | 3 | 142.29 ± 3.49 | 18.42 ± 0.15 | 14274 |
| nemo-hip22 | NemoChonk Nano UD-IQ2_XXS | llama.cpp ROCm | f16 | 128 | 512/128 | 0 | 3 | 288.66 ± 8.01 | 8.36 ± 0.03 | 14822 |
| nemo-moe20 | NemoChonk Nano UD-IQ2_XXS | llama.cpp Vulkan | f16 | 128 | 512/128 | 0 | 3 | 167.54 ± 1.08 | 37.48 ± 0.08 | 14580 |
| k3-vk | Glimmer KLDQ Q3_K_M | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1136.13 ± 9.31 | 40.09 ± 0.04 | 12812 |
| ki-vk | Glimmer KLDQ IQ3_S | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1164.53 ± 7.62 | 43.24 ± 0.09 | 11709 |
| nemo-local | NemoChonk Nano UD-IQ2_XXS | llama.cpp local Vulkan | f16 | 128 | 512/128 | 0 | 3 | 146.47 ± 2.88 | 32.58 ± 1.16 | 14579 |
| nemo-kith | NemoChonk Nano UD-IQ2_XXS | llama.cpp + Strix Vulkan patch | f16 | 128 | 512/128 | 0 | 3 | 161.15 ± 7.9 | 36.93 ± 0.6 | 14581 |
| qw-vk | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 3 | 2280.29 ± 273.89 | 113.62 ± 12.41 | 13802 |
| qw-hip | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp ROCm | f16 | 256 | 512/128 | 0 | 3 | 2388.77 ± 12.97 | 70.29 ± 0.6 | 14336 |
| nemo-local-repeat | NemoChonk Nano UD-IQ2_XXS | llama.cpp local Vulkan | f16 | 128 | 512/128 | 0 | 3 | 166.37 ± 0.83 | 36.59 ± 0.37 | 14582 |
| ink-weave | Inkling legacy UD-Q3_K_XL | Inkweave Vulkan | f16 | 256 | 512/128 | 0 | 3 | 1502.79 ± 53.92 | 60.84 ± 1.8 | 13275 |
| qw-vk-warm | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | f16 | 256 | 512/128 | 0 | 5 | 2125.48 ± 437.56 | 116.67 ± 11.61 | 13802 |
| nemo-moe19 | NemoChonk Nano UD-IQ2_XXS | llama.cpp Vulkan | f16 | 128 | 512/128 | 0 | 3 | 172.42 ± 1.51 | 31.42 ± 0.27 | 15468 |
| cas-vk | NVIDIA Cascade 3 Q4_0 experts Q8_0 | llama.cpp Vulkan | f16 | 128 | 512/128 | 0 | 3 | 427.56 ± 0.51 | 96.97 ± 0.36 | 15481 |
| cas-hip | NVIDIA Cascade 3 Q4_0 experts Q8_0 | llama.cpp ROCm | f16 | 128 | 512/128 | 0 | 3 | 933.25 ± 3.42 | 65.02 ± 0.16 | 15828 |
| nemo-hip-ud-plain21-64 | NemoChonk Nano UD-IQ2_XXS | llama.cpp ROCm | f16 | 64 | 512/128 | 0 | 3 | 194.79 ± 30.9 | 14.44 ± 0.16 | 14029 |
| nemo-hip-ud-zen21-64 | NemoChonk Nano UD-IQ2_XXS | llama.cpp ROCm | f16 | 64 | 512/128 | 0 | 3 | 225.86 ± 3.52 | 37.94 ± 0.28 | 14029 |
| nemo-hip-ud-zen20-64 | NemoChonk Nano UD-IQ2_XXS | llama.cpp ROCm | f16 | 64 | 512/128 | 0 | 3 | 226.83 ± 2.75 | 36.0 ± 2.35 | 14914 |

</details>

### RustingStrata

Three paired runs of prefill followed by generation at that depth. Figures are means with min–max in parentheses. The prompts differ from llama-bench.

| Run | File | Backend | PP | TG | Reps | Prompt t/s | Decode t/s |
|---|---|---|---|---|---|---|---|
| ink-rust | Inkling-2-Mini-UD-Q3_K_XL.gguf | vulkan | 512 | 128 | 3 | 1111.3 (800.6–1271.2) | 70.3 (53.7–78.8) |
| qw-rust | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | vulkan | 512 | 128 | 3 | 1968.1 (416.4–2760.6) | 118.7 (102.5–126.9) |

### NemoChonk Compact on Strata HIP

The first table estimates what fits in memory. A row for a large context says nothing about speed or accuracy at that length. The live tests below used an 8,192-token allocation. See [how we set up Strata](STRATA-NEMO.md).

The fixed test reads 4,096 repeated tokens and generates 128. Its inputs differ from `llama-bench`. **SSD reads** counts requests for data from the model file. Linux may already have that data in memory.

For chat we checked exact arithmetic and Python answers. The free-slots function had to pass all 36 hidden cases. A dash means we didn’t check quality.

| Context | Plan | State incl. KV GiB | Experts GiB | Pool slots | Planned VRAM GiB |
|---|---|---|---|---|---|
| 8192 | ncx-plan-8192 | 0.105 | 8.784 | 2822 | 14.625 |
| 65536 | ncx-plan-65536 | 0.651 | 8.231 | 2644 | 14.625 |
| 307200 | ncx-plan-307200 | 2.956 | 5.896 | 1894 | 14.625 |
| 512000 | ncx-plan-512000 | 4.909 | 3.918 | 1258 | 14.625 |

| Run | PP512 t/s | PP4096 t/s | TG128 t/s | Expert hit fraction | SSD reads | Peak VRAM MiB | Min available RAM MiB | Swap increase MiB |
|---|---|---|---|---|---|---|---|---|
| ncx-compact | 218.6 | 456.3 | 48.95 | 0.8041 | 624 | 15167 | 3937 | 941 |

| Run | Prompt | Effort | Temp | Input | Generated | Decode t/s | Finish | Exact |
|---|---|---|---|---|---|---|---|---|
| ncx-chat | arithmetic | low | 0 | 33 | 51 | 20.4 | stop | pass |
| ncx-chat | python | low | 0 | 46 | 76 | 50.9 | stop | pass |
| ncx-chat | code | low | 0 | 45 | 380 | 49.4 | stop | – |
| ncx-chat | prose | low | 0 | 33 | 665 | 48.6 | stop | – |
| ncx-recommended | arithmetic | low | 1.0 | 33 | 48 | 28.93 | stop | pass |
| ncx-recommended | python | low | 1.0 | 46 | 86 | 39.58 | stop | pass |
| ncx-recommended | free_slots | high | 1.0 | 209 | 1404 | 47.57 | stop | pass |

| Run | Prompt | Plain t/s | DMTP-5 t/s | Speedup | Identical |
|---|---|---|---|---|---|
| ncx-mtp | arithmetic | 46.3 | 69.4 | 1.50 | YES |
| ncx-mtp | python | 34.7 | 68.4 | 1.97 | YES |
| ncx-mtp | code | 40.4 | 57.6 | 1.43 | YES |
| ncx-mtp | prose | 39.9 | 55.7 | 1.40 | YES |

### Strata HIP on gfx1201

The first two rows measure speed only. They use 512 synthetic token IDs, a 4,096-token window and no multi-token prediction file. The output repeats itself.

The remaining rows use the same search through 36,864 tokens with a 65,536-token window. We grade the text up to the first turn separator. The streamed run keeps 32,768 positions on the GPU and a copy in main memory. The others keep the full cache on the GPU.

These are averages for Niko1221 Strata v0.2.35, engine 0.1.85. It counts the last input token as part of generation.

| Weights and cache | Repetitions | PP | TG | PP t/s | TG t/s | Exact |
|---|---|---|---|---|---|---|
| GSQ-RCO IQ3_XXS | 3 | 511 | 128 | 891.88 | 142.93 | – |
| Compact .strata | 3 | 511 | 128 | 1397.75 | 122.02 | – |
| GSQ INT8 KV on card | 1 | 36863 | 128 | 1683.14 | 81.51 | pass |
| GSQ INT8 KV streamed | 1 | 36863 | 128 | 1434.89 | 76.92 | fail |
| GSQ INT8 KV, prefill 4096 | 1 | 36863 | 128 | 2805.28 | 74.95 | fail |
| GSQ INT8 KV, prefill 7168 | 1 | 36863 | 128 | 3325.27 | 105.18 | pass |

### tqllm 3.5.0 Vulkan

Unsloth Inkling 2 Mini UD-Q4_K_XL with NVFP4 and Q8_0 experts. Each CLI invocation starts a fresh process. The prompt asks for interval merging in Python. The engine measures 127 decode tokens after the first. This is a separate workload from llama-bench.

| Run | PP | TG | PP t/s | TG t/s |
|---|---|---|---|---|
| tq-ink-q4-1 | 53 | 127 | 4.79422 | 24.2869 |
| tq-ink-q4-2 | 53 | 127 | 6.74784 | 33.4482 |
| tq-ink-q4-3 | 53 | 127 | 7.33084 | 33.4923 |
| Mean | 53 | 127 | 6.29 | 30.41 |

## Chat and drafting

### Server decode

Counting is predictable. It can make a setup look much faster than the same model writing Python. Compare the **Code** column for programming and **Prose** for explanations.

These short completions use greedy decoding after warmup. For the local fork, each cell averages two runs of one prompt. The separate checks cover arithmetic, a Python slice and retrieval. Qwen4 used low effort on the chat checks. The [overview](results/overview.csv) gives prompt lengths, cache settings and memory.

<details>
<summary>Compare 28 server runs by prompt type</summary>

| Run | GGUF | Engine | Context cap | Draft max | Code t/s | Prose t/s | Count t/s | Checks |
|---|---|---|---|---|---|---|---|---|
| g4-vk-8k | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 8192 | 0 | 36.4 | 36.7 | 36.7 | pass/pass/pass |
| g4-vk-d8 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 8192 | 8 | 62.4 | 37.2 | 97.7 | pass/pass/– |
| g4-vk-32k | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 32768 | 0 | 36.3 | 36.6 | 36.7 | pass/pass/pass |
| g4-hip-8k | Meta Glimmer INT4 Q4_K | llama.cpp ROCm | 8192 | 0 | 33.9 | 33.9 | 33.8 | pass/pass/pass |
| g4-vk-d15 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 8192 | 15 | 65.5 | 30.5 | 144.8 | pass/pass/pass |
| g4-vk-8k-control | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 8192 | 0 | 35.7 | 36.1 | 36.1 | pass/pass/pass |
| g3-vk-d8 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp Vulkan | 8192 | 8 | 80.6 | 34.3 | 114.0 | pass/pass/pass |
| g3-vk-d15 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp Vulkan | 32768 | 15 | 84.6 | 23.0 | 167.0 | pass/pass/pass |
| ink-vk-8k | Inkling 2 Mini UD-Q3_K_XL | llama.cpp Vulkan | 8192 | 0 | 60.8 | 67.9 | 68.5 | pass/pass/pass |
| ink-vk-spark | Inkling 2 Mini UD-Q3_K_XL | llama.cpp Vulkan | 8192 | 2 | 46.1 | 55.0 | 105.2 | pass/pass/pass |
| g3-local-fixed8 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 8192 | 8 | 89.4 | 43.5 | 129.8 | pass/pass/– |
| g3-local-adaptive | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 8192 | adaptive | 97.2 | 62.5 | 206.7 | pass/pass/– |
| g3-local-fixed15 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 8192 | 15 | 101.5 | 44.8 | 202.5 | pass/pass/– |
| k3-d8 | Glimmer KLDQ Q3_K_M | llama.cpp Vulkan | 8192 | 8 | 72.8 | 46.9 | 120.6 | pass/pass/pass |
| nemo-moe20-chat | NemoChonk Nano UD-IQ2_XXS | llama.cpp Vulkan | 4096 | 0 | 31.5 | 35.5 | 37.1 | pass/pass/– |
| ki-d8 | Glimmer KLDQ IQ3_S | llama.cpp Vulkan | 8192 | 8 | 80.2 | 45.8 | 132.0 | pass/pass/pass |
| g3-local-prefix7 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 8192 | 15 → 7 | 84.4 | 51.4 | 132.6 | pass/pass/– |
| g3-local-p35 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 8192 | 15 p≥0.35 | 97.6 | 43.1 | 234.6 | pass/pass/– |
| g4-d8-repeat | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 8192 | 8 | 61.7 | 36.7 | 98.6 | pass/pass/pass |
| nemo-local-test | NemoChonk Nano UD-IQ2_XXS | llama.cpp local Vulkan | 8192 | 0 | 28.2 | 29.3 | 33.1 | pass/pass/– |
| nemo-kith-test | NemoChonk Nano UD-IQ2_XXS | llama.cpp + Strix Vulkan patch | 8192 | 0 | 37.1 | 37.2 | 37.4 | pass/pass/– |
| ink-weave-chat | Inkling legacy UD-Q3_K_XL | Inkweave Vulkan | 8192 | 0 | 54.3 | 60.8 | 61.0 | pass/pass/pass |
| qw-vk-low | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 8192 | 0 | 91.4 | 109.8 | 114.1 | pass/pass/– |
| qw-hip-low | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp ROCm | 8192 | 0 | 71.5 | 70.2 | 72.6 | pass/pass/– |
| cas-chat | NVIDIA Cascade 3 Q4_0 experts Q8_0 | llama.cpp Vulkan | 8192 | 0 | 95.3 | 95.7 | 95.8 | fail/fail/pass |
| qw-d7 | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 8192 | 7 | 33.6 | 67.4 | 241.7 | pass/pass/– |
| qw-mtp2 | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 8192 | MTP 2 | 135.8 | 105.4 | 159.8 | pass/pass/– |
| ink-d7 | Inkling 2 Mini UD-Q3_K_XL | llama.cpp Vulkan | 8192 | DFlash 7 | 32.7 | 58.7 | 175.0 | pass/pass/pass |

</details>

### Draft acceptance

Read each fraction as accepted tokens over proposed tokens. For example, Qwen4 with two-token prediction accepted 82 of 89 suggestions for code and 67 of 118 for prose. We summed counts across repetitions for each kind of prompt.

The prefix experiment keeps the full draft block and submits at most seven greedy proposals. The confidence experiment stops when the selector probability drops below 0.35.

<details>
<summary>See draft acceptance for 16 runs</summary>

| Run | Code | Prose | Count |
|---|---|---|---|
| g4-vk-d8 | 104/182 | 85/334 | 112/112 |
| g4-vk-d15 | 109/257 | 89/544 | 119/119 |
| g3-vk-d8 | 106/162 | 83/343 | 112/112 |
| g3-vk-d15 | 108/258 | 80/642 | 119/119 |
| ink-vk-spark | 78/95 | 52/147 | 84/84 |
| g3-local-fixed8 | 212/324 | 166/686 | 224/224 |
| g3-local-adaptive | 216/388 | 172/440 | 236/236 |
| g3-local-fixed15 | 218/486 | 170/1194 | 238/238 |
| k3-d8 | 105/168 | 85/329 | 112/112 |
| ki-d8 | 105/174 | 88/298 | 112/112 |
| g3-local-prefix7 | 206/328 | 170/570 | 222/222 |
| g3-local-p35 | 218/470 | 156/624 | 238/238 |
| g4-d8-repeat | 104/182 | 85/334 | 112/112 |
| qw-d7 | 90/253 | 64/429 | 110/118 |
| qw-mtp2 | 82/89 | 67/118 | 84/84 |
| ink-d7 | 107/129 | 79/329 | 111/111 |

</details>

### Long-prefix DFlash comparison

Drafting made little difference on the first request, which spent most of its time reading the log. On the counting follow-up, reusing 34,507 tokens brought the time to 3.55 s without drafting and 1.55 s with it.

We used Unsloth UD-Q3_K_XL, Vulkan and Q8_0 KV. The first code task starts with an uncached log. Subsequent tasks share a prefix. Each generates 128 tokens. Decode rate excludes prefill while elapsed seconds include it.

| Run | Task | Draft | Reused | Fresh | PP t/s | TG t/s | Seconds |
|---|---|---|---|---|---|---|---|
| g3-32k-d0 | Code | 0 | 0 | 34528 | 998.5 | 37.5 | 38.08 |
| g3-32k-d0 | Prose | 0 | 34507 | 28 | 175.9 | 37.8 | 3.54 |
| g3-32k-d0 | Count | 0 | 34507 | 29 | 181.3 | 37.7 | 3.55 |
| g3-32k-d8 | Code | 8 | 0 | 34528 | 973.9 | 40.7 | 38.59 |
| g3-32k-d8 | Prose | 8 | 34507 | 28 | 105.6 | 47.2 | 2.97 |
| g3-32k-d8 | Count | 8 | 34507 | 29 | 105.5 | 100.7 | 1.55 |

### Streaming chat

This is how long the client waited, including prompt processing and reasoning. The CPU-only Meta checks used shorter prompts. Rates use reported completion tokens divided by total seconds. Capped responses can end mid-answer. These figures are separate from raw decode.

<details>
<summary>See all 18 replies, completion times and accuracy checks</summary>

| Run | Prompt | Seconds | Tokens | Total t/s | Finish | Exact |
|---|---|---|---|---|---|---|
| g4-hip-chat | code | 5.735 | 192 | 33.48 | length | – |
| g4-hip-chat | prose | 5.767 | 192 | 33.3 | length | – |
| g4-hip-chat | arithmetic | 2.317 | 75 | 32.36 | stop | pass |
| g4-hip-chat | python | 3.771 | 124 | 32.88 | stop | pass |
| g4-mag-32k | code | 5.996 | 192 | 32.02 | length | – |
| g4-mag-32k | prose | 6.03 | 192 | 31.84 | length | – |
| g4-mag-32k | arithmetic | 2.442 | 75 | 30.72 | stop | pass |
| g4-mag-32k | python | 3.977 | 124 | 31.18 | stop | pass |
| g4-vk-chat | code | 5.364 | 192 | 35.79 | length | – |
| g4-vk-chat | prose | 5.366 | 192 | 35.78 | length | – |
| g4-vk-chat | arithmetic | 2.18 | 75 | 34.4 | stop | pass |
| g4-vk-chat | python | 3.524 | 124 | 35.19 | stop | pass |
| muse-cpu-host | arithmetic | 13.871 | 74 | 5.34 | stop | pass |
| muse-cpu-off | arithmetic | 22.563 | 74 | 3.28 | stop | pass |
| muse-gpu-off | code | 5.995 | 192 | 32.03 | length | – |
| muse-gpu-off | prose | 5.994 | 192 | 32.03 | length | – |
| muse-gpu-off | arithmetic | 2.421 | 74 | 30.57 | stop | pass |
| muse-gpu-off | python | 3.922 | 123 | 31.36 | stop | pass |

</details>

## Quality, power and failures

### Glimmer quant quality

WikiText-2 raw test split, first 32 chunks of 512 tokens, Vulkan. Lower perplexity indicates better next-token prediction on this sample. It does not measure tool use or coding quality.

| GGUF stem | Perplexity | Reported uncertainty |
|---|---|---|
| Muse-Glimmer-1.5-30B-INT4-Q4_K | 6.2467 | 0.17878 |
| Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S | 6.2162 | 0.17728 |
| Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q3_K_M | 6.1878 | 0.17653 |
| Muse-Glimmer-1.5-30B-UD-Q3_K_XL | 6.2498 | 0.17957 |

### Host power

During sustained prompt processing, the CPU and GPU together averaged 333.1 W. We estimated this from amdgpu PPT and changes in CPU package energy. The rest of the computer and power supply losses are outside these readings. The idle sample was taken between jobs with model downloads active. The short Glimmer sample includes time between tasks. Sustained is a minute of large-prompt processing.

| Sample | Seconds | GPU mean W | CPU mean W | Combined mean W | Combined peak W |
|---|---|---|---|---|---|
| glimmer | 5.4 | 247.0 | 33.5 | 280.5 | 328.0 |
| idle | 5.4 | 5.5 | 25.0 | 30.5 | 33.4 |
| sustained | 58.0 | 302.7 | 30.4 | 333.1 | 356.3 |

## Muse Glimmer 1.5 IQ4R Turbo on Radiance (21 December 2026)

Full configuration, parity checks, standalone suites, and Vulkan packed-Q4 comparisons live in [models/muse-glimmer-1.5-30b/radiance-iq4r.md](models/muse-glimmer-1.5-30b/radiance-iq4r.md). Combining orthogonal 15-node masked-tree decode, 32-WGP parallel split prefill, Radiance PR #1517 op fusions, PR #1565 `kChained[]` + `RADIANCE_AQL_CHAIN_ROOM=0` + `RADIANCE_I8_CHAIN_ALL=1`, PRs #1503/#1532/#1533/#1562/#1497, host-mapped BF16 selector tables, and `batch=64` inside the same 16 GB VRAM / 65,536-token INT8 KV envelope:

| Workload (65,536 slot, INT8 KV) | Baseline IQ4R (`batch=48`) | Turbo IQ4R (`batch=64`) | Change |
|---|---:|---:|---:|
| Workday 8-request coding suite (168 checks) | 126.2 s, 134.8 t/s (8/8) | **85.2 s, 210.7 t/s (8/8)** | **-32.5% wall (+56.3% decode)** |
| Short Python code (512 tok, greedy) | 197.1 t/s (`34.57 ms`) | **242.8 t/s (`32.39 ms`)** | **+23.2%** |
| 4,096 cold prefill / decode (greedy) | 976.3 / 386.6 t/s | **1,204.6 / 471.7 t/s** | **+23.4% / +22.0%** |
| 32,768 cold prefill / decode (greedy) | 743.4 / 252.4 t/s | **1,099.8 / 450.1 t/s** | **+47.9% / +78.3%** |
| 60,000 cold prefill / decode (greedy) | 639.3 / 199.2 t/s | **1,044.6 / 435.5 t/s** | **+63.4% / +118.6% (2.19×)** |
| Sampled code (`T=1, p=0.95, k=64`, 3 seeds) | 104.4 t/s (linear `verify16`) | **129.7 t/s** (masked tree) | **+24.2%** |

For comparison on the same 8-request Workday suite, Qwen4-35B-A3B on Radiance finished in 85.6 s at 217.7 decode t/s but passed 5/8 requests (159/168 checks).

### Unsuccessful configurations

These runs failed before producing a complete result. Configuration errors and memory limits can both cause failure.

| Run | Engine | Model | Status |
|---|---|---|---|
| g4-hip-d8 | llama.cpp ROCm | Meta Glimmer INT4 Q4_K | Failed |
| qw-vk-chat | llama.cpp Vulkan | Qwen4 GSQ-RCO IQ3_XXS | Failed |
| qw-hip-chat | llama.cpp ROCm | Qwen4 GSQ-RCO IQ3_XXS | Failed |
| nemo-236-* (Strata v0.2.36) | Strata v0.2.36 HIP | NemoChonk Compact | Regressed (see [STRATA-NEMO.md](STRATA-NEMO.md)) |
