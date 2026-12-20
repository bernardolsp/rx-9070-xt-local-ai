# Local coding agents on a Radeon RX 9070 XT

What can one 16 GB GPU and 32 GB of system RAM handle? We measured inference speed, long-context recall and coding tasks ranging from a single Python function to a feature spanning a server and three clients.

## Which model would we use?

**For repeated agentic coding rounds, start with local Glimmer 1.5 30B and a reviewer.** It produced the quickest full Openbot submission in 16m 12s. Inkling took 62m 16s and earned the highest score. Every submission missed part of the end-to-end scenario, so give the next round a specific failing check. We timed the initial attempts. The reviewer-guided retry is our recommendation for the next experiment.

For **short edits in conversation**, Inkling on Nib with effort set to `none` was fastest. For **small fixes with comprehensive tests**, Qwen4 direct led, closely followed by Inkling at `low` effort with tools.

[Read the practical guide](GUIDE.md) for the tested settings, a three-round example with a human or stronger model directing the work, and the tradeoffs behind each recommendation.

## Results at a glance

| Workload | Observed result | What to watch |
|---|---|---|
| [Three changes to one function](openbot-eval/DIALOGUE.md) | Inkling 2 Mini on Nib with effort set to none passed each stage in 4.63 s total. | The model saw its earlier answers. The final 30 checks include the earlier examples. |
| [Two small repository repairs](BENCHMARKS.md#oh-my-pi-repository-tasks) | Qwen4 direct with two-token MTP finished both in 27.63 s. Inkling on Nib at low effort took 30.08 s. | Both passed all 40 checks. Each pair used a fresh agent for each task. |
| [Openbot feature](openbot-eval/README.md) | Local Glimmer finished in 16m 12s. Inkling scored 72.5/100 in 62m 16s. | Server tests alone missed client notifications and cross-device failures. |
| [Long-context tool use](BENCHMARKS.md#agent-sessions) | Qwen4 returned the right labels at 250,272 input tokens and missed at 300,278. | The allocated window was 307,200 tokens. This was a staged synthetic retrieval test with prefix reuse. |
| [Mistral on limited memory](openbot-eval/SPEED.md#maya-s-on-hip) | Staged Maya-S finished both short repairs in 120.66 s. Compact at the same 65K capacity took 183.16 s. | Startup is excluded. The larger Openbot task was never scored on these configurations. |

## Why throughput can mislead

On Openbot, Qwen4 generated 81.0 tokens per second including tool time. Local Glimmer averaged 45.9, but finished about 30 minutes earlier because it generated 44,578 tokens to Qwen4’s 224,482. Inkling spent nearly 14 minutes summarizing its own history. Output totals include reasoning and summaries. Tokenizers differ across models.

The [Openbot report](openbot-eval/README.md) compares three local deployments and one hosted Glimmer run through Stencil. It includes a [100-point rubric](openbot-eval/RUBRIC.md), a separate acceptance test, [per-run measurements](openbot-eval/runs.csv) and [throughput by prompt size](openbot-eval/depth.csv). Each deployment had one scored attempt. These comparisons describe the tested software, weights and settings together.

## Test system and methods

- Radeon RX 9070 XT with 16 GB VRAM, Ryzen 5 7600X and two 16 GB DDR5-6000 modules.
- Ubuntu 26.04.1, Mesa RADV 26.2.4 and HIP builds targeting gfx1201. One GPU workload ran at a time.
- [Model revisions and checksums](results/models.txt), [engine builds](results/engines.tsv), [sampling settings](SAMPLING.md) and [Strata memory measurements](STRATA-NEMO.md) document the tested configurations. Some profiles used experimental local builds.
- [oh-my-pi 19.8.4](results/omp-release.tsv) ran the repository tasks. Each short repair started from a broken Python fixture for invoice credit allocation or shuttle boarding. The agent could read, edit, write and use a shell in isolation. A separate grader checked 18 and 16 hidden cases respectively, plus three visible cases per task.

## Explore the measurements

The [benchmark notebook](BENCHMARKS.md) contains task scores, prefill and decode rates, draft acceptance, energy use and failed configurations. The [overview CSV](results/overview.csv) contains 126 records. Its 40 repository rows represent individual tasks. Three server configurations failed and one Cascade session hit the agent limit despite passing the tests. The [repair comparison](openbot-eval/REPAIRS.md) shows why that session earned no repair credit.

Run `python3 verify.py` with Python 3.10 or newer to check the published tables against the CSVs. It uses only the standard library. The measurements are a snapshot from December 2026. Raw conversations, generated patches, credentials, host configuration and internal launchers are excluded. This release supports analysis of the recorded results. Reproducing the full inference environment requires separate setup.
