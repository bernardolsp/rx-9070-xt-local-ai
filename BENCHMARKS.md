# RX 9070 XT benchmark tables

[Overview CSV](results/overview.csv) · [Openbot trial](openbot-eval/README.md) · [Test system and scope](README.md)

The 126 overview records cover several workloads. Supplemental tables also include engine-specific measurements. Run names identify configurations within the experiment. The same name can appear in several tables. Empty cells indicate measurements that were unavailable or inapplicable.

[Repository repairs](#oh-my-pi-repository-tasks) · [Function tests](#python-coding-checks) · [Weights](#weights) · [Long context](#agent-sessions) · [Fixed workloads](#fixed-workloads) · [Draft acceptance](#draft-acceptance) · [Server decode](#server-decode) · [Failures](#unsuccessful-configurations)

### oh-my-pi repository tasks

[Test setup](README.md#test-system-and-methods) · [Release digest](results/omp-release.tsv). Each run starts from the broken code in a fresh checkout. Credit started at 7/18 and shuttle at 4/16. Scope checks that the target file changed, other original files stayed intact and no extra top-level files were left. Test run records whether the agent invoked unittest through the bash tool. Visible scores the same examples separately on the submitted source. Tool errors can include the expected failing baseline. Hidden cases grade the final target independently. Requests counts model calls. Peak input includes prompt cache hits. Output counts completion tokens, including reasoning. Seconds cover the entire agent process, excluding model load and hidden grading. GPU Wh integrates sampled board power for the sandbox run.

The paired summary credits a repair only if it passes every visible and hidden case, changes only the requested source, invokes the tests and ends without an agent error. Longest call is the largest completion in tokens. Decode t/s divides predicted tokens by cumulative decode time. Agent t/s includes reading prompts, tool work and model calls. The capacity column shows the configured context window. Times exclude loading.

| Run | Profile | Capacity | Effort / temp | Repairs | Tools | Output | Longest call | Decode t/s | Agent t/s | Seconds | GPU Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen-direct-r1 | qwen-code | 65536 | off / T=0.7 | 2/2 | 14 | 2598 | 585 | 132.8 | 94.0 | 27.63 | 1.02 |
| nib-low-1 | nib | 307200 | low / T=1 | 2/2 | 11 | 3453 | 1908 | 136.5 | 114.8 | 30.08 | 2.35 |
| nib-none-1 | nib | 307200 | none / T=1 | 2/2 | 12 | 4135 | 2517 | 139.4 | 117.0 | 35.34 | 2.75 |
| code-long-r1 | code-long | 65536 | low / T=0 | 2/2 | 11 | 2113 | 583 | 84.8 | 58.4 | 36.17 | 2.59 |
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

### Strata repository timing and memory

The native Strata API reports prompt and generation time separately. Reasoning counts tokens in the completion usage field. Cache hits are summed across calls and may count the same prefix more than once. The 20 GiB expert RAM runs also sample system-wide memory, swap traffic and whole-drive NVMe reads during the agent process. These counters exclude model startup and include other programs. Dashes indicate the earlier automatic RAM control without this monitor. [Setup and caveats](STRATA-NEMO.md).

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

One greedy chat completion per task, seed 42 and a 1,792-token generation cap including reasoning. All models use low effort where supported. Cascade uses thinking mode. The suffix mtp2 denotes the built-in two-token draft. The code-g3 and adapt-repeat runs use the local adaptive patch. The off and fixed15 runs use that same executable with no draft and a 15-token fixed draft respectively. Each function is tested on 36 held-out cases. A task passes only at 36/36. Total time covers the model requests including prompt processing and reasoning. It excludes model loading and grading. Capped counts unfinished generations. These are custom functional checks. They do not grade algorithmic complexity, code style, repository editing or autonomous tool loops.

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

Cascade uses seed 42 and a 16,384-token limit on all four tasks. The earlier cache and scheduling runs allow 4,096 tokens. All Qwen runs here use two-token MTP. The budget-qw control keeps the original low effort and temperature zero, changing only the output cap for those two tasks. The sample-qw-off run uses direct answers. The other sampled runs use the high-effort [sampling settings](SAMPLING.md). The sample-g3 run has adaptive drafting enabled. Each setting gets one attempt per task.

| Run | Weights | Engine | TTL + LRU | Scheduling | Tasks passed | Seconds | Capped |
|---|---|---|---|---|---|---|---|
| sample-qw-off | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 8/36 | 36/36 | 1/2 | 10.99 | 0 |
| sample-qw | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 0/36 | 0/36 | 0/2 | 63.14 | 2 |
| sample-g4 | Meta Glimmer INT4 Q4_K | llama.cpp Vulkan | 36/36 | 0/36 | 1/2 | 223.69 | 1 |
| budget-qw | Qwen4 GSQ-RCO IQ3_XXS | llama.cpp Vulkan | 0/36 | 0/36 | 0/2 | 58.14 | 2 |
| sample-g3 | Unsloth Glimmer UD-Q3_K_XL | llama.cpp local Vulkan | 0/36 | 0/36 | 0/2 | 141.51 | 2 |
| code-cas-long | NVIDIA Cascade 3 Q4_0 experts Q8_0 | llama.cpp Vulkan | 0/36 | 5/36 | 2/4 | 339.21 | 0 |

### Coding power and memory

Four-task runs only. These longer timing windows include model startup, grading and shutdown. GPU energy integrates the power sensor at roughly 250 ms intervals. Output tokens include reasoning. Different tokenizers and unfinished submissions limit comparisons. See [host power](#host-power) for separate CPU package measurements.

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

### Weights

SHA-256 checks passed for the downloads below. Each link points to the exact revision. See [digests](results/models.txt) and [engine builds](results/engines.tsv).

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

### Agent sessions

Qwen4 and Glimmer tokenize the same row differently. The runs target the same token counts, so row counts vary. The synthetic log contains three requested labels at 6%, 51% and 94% depth. Call checks the tool name, exact values and order. Receipt checks the next turn using a simulated tool response, even after incorrect arguments. Crosscheck asks for the same labels in reverse order using more explicit matching instructions and no supplied answers. The calls are simulated. Greedy Glimmer uses low reasoning effort unless the run specifies otherwise. Input includes cached tokens and the chat template. Prompt speed covers new tokens. Wall time includes both phases of inference for that request.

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

### Read-only lookup control

The corpus stays outside the model. The model asks for three job IDs. The client checks them against the request, fetches only the three records from a local dictionary, then verifies the exact labels before sending a mock receipt. The data and expected labels match the direct KLDQ test. Corpus size uses the measured Glimmer tokenization of the log. Seconds sum all chat calls and exclude index construction. This measures a tool-assisted workflow separately from direct long-context recall.

| Run | Corpus tokens | Records | Index ms | Largest input | Seconds | IDs | Labels | Receipt |
|---|---|---|---|---|---|---|---|---|
| ki-lookup | 119994 | 8571 | 0.92 | 1013 | 8.23 | pass | pass | pass |
| ki-lookup | 249998 | 17857 | 2.19 | 1013 | 7.24 | pass | pass | pass |
| ki-lookup | 299992 | 21428 | 2.34 | 1013 | 7.2 | pass | pass | pass |
| ki-lookup | 399994 | 28571 | 3.53 | 1013 | 7.12 | pass | pass | pass |
| ki-lookup | 499996 | 35714 | 3.87 | 1013 | 7.25 | pass | pass | pass |

### Fixed workloads

llama-bench with three repetitions unless specified. Prompt processing (PP) and token generation (TG) are separate runs. Rates in tokens/s, with sample standard deviation. The physical batch is listed as µbatch. VRAM is device-wide peak sampled every 250 ms.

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

### RustingStrata

Three paired runs of prefill followed by generation at that depth. Figures are means with min–max in parentheses. The prompts differ from llama-bench.

| Run | File | Backend | PP | TG | Reps | Prompt t/s | Decode t/s |
|---|---|---|---|---|---|---|---|
| ink-rust | Inkling-2-Mini-UD-Q3_K_XL.gguf | vulkan | 512 | 128 | 3 | 1111.3 (800.6–1271.2) | 70.3 (53.7–78.8) |
| qw-rust | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | vulkan | 512 | 128 | 3 | 1968.1 (416.4–2760.6) | 118.7 (102.5–126.9) |

### NemoChonk Compact on Strata HIP

[Strata settings](STRATA-NEMO.md). The first table contains plans only. No long-context quality or speed measurements are implied. Full-model runs below it start with an 8,192-token allocation. The fixed benchmark generates 128 tokens after the 4,096-token prefill. Its stream of repeated input tokens and its depth differ from llama-bench. SSD reads count engine fetches from the mapped pack, which can be served from the OS page cache. The chat checks score exact arithmetic and Python answers. Free slots requires all 36 hidden cases. A dash means no quality check.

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

Niko1221 Strata v0.2.35, engine 0.1.85. Means across the listed runs. The first two use 512 synthetic token IDs, 4,096 context and no MTP sidecar. Strata counts the final input token in its decoding path. The synthetic output is repetitive. Treat this as throughput only. All subsequent runs use the same 36,864-token record search at 65,536 context. The streamed run retains 32,768 positions on GPU with an additional host copy. The rest keep the full cache on GPU. Only the text before the first turn separator is scored.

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

### Server decode

Greedy short raw completions after warmup. Three prompts cover Python, explanatory prose and counting. Qwen4 uses low reasoning effort on chat checks. Counting is deliberately predictable. For the local fork, each cell averages two runs of the same prompt. Check columns cover arithmetic, a Python slice and retrieval. An en dash means untested. See [full overview](results/overview.csv) for measured prompt lengths, cache settings and memory.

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

### Draft acceptance

Accepted over proposed tokens, summed by prompt type across repetitions. The prefix experiment keeps the full draft block and submits at most seven greedy proposals. The confidence experiment stops when the selector probability drops below 0.35.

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

### Long-prefix DFlash comparison

Unsloth UD-Q3_K_XL, Vulkan and Q8_0 KV. The first code task follows a cold log. Subsequent tasks share a prefix. Each generates 128 tokens. Decode rate excludes prefill while elapsed seconds include it.

| Run | Task | Draft | Reused | Fresh | PP t/s | TG t/s | Seconds |
|---|---|---|---|---|---|---|---|
| g3-32k-d0 | Code | 0 | 0 | 34528 | 998.5 | 37.5 | 38.08 |
| g3-32k-d0 | Prose | 0 | 34507 | 28 | 175.9 | 37.8 | 3.54 |
| g3-32k-d0 | Count | 0 | 34507 | 29 | 181.3 | 37.7 | 3.55 |
| g3-32k-d8 | Code | 8 | 0 | 34528 | 973.9 | 40.7 | 38.59 |
| g3-32k-d8 | Prose | 8 | 34507 | 28 | 105.6 | 47.2 | 2.97 |
| g3-32k-d8 | Count | 8 | 34507 | 29 | 105.5 | 100.7 | 1.55 |

### Streaming chat

The CPU-only Meta checks use a shorter prompt set. Client wall time including prefill and reasoning. Rates use reported completion tokens divided by total seconds. Capped responses can end mid-answer. These figures are separate from raw decode.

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

### Glimmer quant quality

WikiText-2 raw test split, first 32 chunks of 512 tokens, Vulkan. Lower perplexity indicates better next-token prediction on this sample. It does not measure tool use or coding quality.

| GGUF stem | Perplexity | Reported uncertainty |
|---|---|---|
| Muse-Glimmer-1.5-30B-INT4-Q4_K | 6.2467 | 0.17878 |
| Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S | 6.2162 | 0.17728 |
| Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q3_K_M | 6.1878 | 0.17653 |
| Muse-Glimmer-1.5-30B-UD-Q3_K_XL | 6.2498 | 0.17957 |

### Host power

Approximate watts from amdgpu PPT and CPU package energy deltas. Includes only those two sensors. The idle sample was taken between jobs with model downloads active. The short Glimmer sample includes time between tasks. Sustained is a minute of large-prompt processing. These are not wall readings.

| Sample | Seconds | GPU mean W | CPU mean W | Combined mean W | Combined peak W |
|---|---|---|---|---|---|
| glimmer | 5.4 | 247.0 | 33.5 | 280.5 | 328.0 |
| idle | 5.4 | 5.5 | 25.0 | 30.5 | 33.4 |
| sustained | 58.0 | 302.7 | 30.4 | 333.1 | 356.3 |

### Unsuccessful configurations

These runs failed before producing a complete result. Configuration errors and memory limits can both cause failure.

| Run | Engine | Model | Status |
|---|---|---|---|
| g4-hip-d8 | llama.cpp ROCm | Meta Glimmer INT4 Q4_K | Failed |
| qw-vk-chat | llama.cpp Vulkan | Qwen4 GSQ-RCO IQ3_XXS | Failed |
| qw-hip-chat | llama.cpp ROCm | Qwen4 GSQ-RCO IQ3_XXS | Failed |
