# Choosing a local coding agent

Links: [results](README.md), [agent TL;DR](TLDR.md), [per-model results](models/README.md), [Openbot evaluation](openbot-eval/README.md), and [sampling configuration](SAMPLING.md).

Keep thinking enabled. Based on the [Hugging Face Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (`DeepSWE-113` + `Terminal-Bench 2.1` at `262K`) and our **128K–458K** multi-turn agentic coding workloads on a single 16 GB RX 9070 XT + 32 GB RAM, **start with [Muse Glimmer 1.5 30B `IQ4R-S-V4 i8head` on Radiance `v2.13.0` Turbo](models/muse-glimmer-1.5-30b/radiance-iq4r.md) for almost everything**: it loads in `3.52 s`, backs **`458K–500K` full `INT8` KV** on 16 GB VRAM (with INT8 vision in host RAM and `0` swap), hits **`100/100`** on `infra-code-v1` (`medium`) in `86.0 s` at **`216.2 decode t/s`** (`341.5` peak), **`138–160 t/s` @ `245K`**, and **`131–142 t/s` @ `350K` with `3/3` exact Fieldpost recall**. Keep [**NemoChonk-Nano-95B `EXL3 SC2.60bpw`**](models/nemochonk-nano-95b/exllamav3-rdna4.md) (`128K–256K`, `76.5/100` #1 local Openbot, `87–89` #1 DevBench blind judge, `106.6–127.9 t/s`) for heavy multi-file/Infra/UI tasks, [**Glimmer EXL3-KFC `3.35bpw`**](models/muse-glimmer-1.5-30b/exl3-256k.md) (`256K`, with our [`gfx1201` WMMA + Tree-16 + FP64 RoPE patches](patches/README.md)) when you need `batch=2` concurrency or faster cold prefill, and [**Qwen4-35B-A3B on Radiance `v2.13.0`**](models/qwen4-35b-a3b/radiance-iq4r-v4.md) (`307K`, `8.4K` prefill, `#1573` `high`-effort fix) only for `batch=3` or maximum cold-prefill throughput.

In [Openbot](openbot-eval/README.md#about-openbot), hiding a chat for one person meant tracing a preference from a phone to the server, desktop, and browser. Qwen4 on Radiance tied for the top review score (72.5/100) and finished in 23m 42s (87.55 Wh), though its patch still let some unwanted alerts through.

Sections: [choose a reasoning level](#choosing-a-reasoning-level), [when to choose another model](#when-to-choose-another-model), [compare first attempts](#first-attempts), [try a guided retry](#how-to-run-a-guided-retry), and [exact configuration](#what-we-tuned).

## Choosing a reasoning level

Use **high effort** when the agent has to work out what might break. A small change to notification rules can affect an owner, an admin and a regular member differently. Give the agent time to trace those paths, then test them independently.

Try **low effort** when the work is narrow and you want quick feedback. Inkling on Nib fixed the [invoice and shuttle bugs](openbot-eval/REPAIRS.md) in 30.08 seconds at low effort and 67.13 seconds at high effort. Both passed all 40 checks.

Qwen4 went the other way on those same repairs. The low-effort run generated 7,324 tokens on the shuttle fix alone. High effort used about that many for both jobs.

| Qwen4 on Vulkan | Both repairs | Output tokens | Decode tokens/s | GPU energy |
|---|---:|---:|---:|---:|
| Low effort | 72.44 s | 10,046 | 157.5 | 4.42 Wh |
| High effort | 58.38 s | 7,344 | 145.7 | 3.46 Wh |

Effort doesn’t set a hard limit on reply length. We also changed [sampling settings](#qwen4-settings-and-long-context) between runs and made one attempt per setup. Compare elapsed time and test results for the work you actually do.

We used Radiance at high effort for [Openbot](openbot-eval/README.md#trial-design) and at temperature zero with thinking off for [cold long-context lookups](BENCHMARKS.md#qwen4-on-radiance). The small repairs, chat exercise, and four Python functions ran on llama.cpp Vulkan. We have not repeated those smaller tests on Radiance or compared reasoning levels on Openbot.

## When to choose another model

| If you need… | We’d try | Why |
|---|---|---|
| Almost any coding session (`0–655K` `i6r` · `0–976K` `i4r`) | [Glimmer 1.5 `IQ4R-S-V4 i8head` on Radiance `v2.13.0` Turbo + `rotkv`](models/muse-glimmer-1.5-30b/radiance-iq4r.md) | `3.51 s` load, `100/100` `infra-code` (`216.2 t/s`), `100%` `3/3` exact @ `350K`, `82–94 t/s` @ `600K` (`i6r`) and **`81–94 t/s` @ `750K` (`i4r`, `~1M` max)**, `0` swap. |
| Quick revisions to one function in chat | Glimmer, low effort | It passed [all three rounds](openbot-eval/DIALOGUE.md) in 13.72 s. Qwen4 on Vulkan at high effort took 22.57 s. |
| A first patch to review as soon as possible | [Local Glimmer](#first-attempts) | It finished Openbot 7m 30s before Qwen4 on Radiance. Its patch left the owner’s desktop and server out of sync. We haven’t timed the follow-up fixes. |
| A complete function within a tight output limit | [Glimmer with adaptive drafting](BENCHMARKS.md#python-coding-checks) | At 1,792 tokens per function, Glimmer passed 4/4. Qwen4 on Vulkan passed 2/4 and ran out of space twice. |
| Small repairs with tools | [Inkling on Nib](#inkling-effort-and-prompt-reuse), effort `low` | It finished both fixes in 30.08 s. Glimmer at low effort took 36.17 s. |

## First attempts

We asked each agent to implement “Hide for me” across the [Openbot server and three clients](openbot-eval/README.md). **First edit** tells you when the agent first tried changing code. **Finished** tells you when you could review the whole patch.

| Deployment | First edit | Finished | Output tokens | Summaries | Review |
|---|---:|---:|---:|---:|---:|
| Local Glimmer | 2m 54s | 16m 12s | 44,578 | 0 | 64.5/100 |
| Local Glimmer, split KV | 3m 00s | 17m 47s | 49,665 | 0 | 70.5/100 |
| Qwen4 on Radiance | 3m 19s | 23m 42s | 146,540 | 1 | 72.5/100 |
| Hosted Glimmer via Stencil | 5s | 27m 40s | 67,654 | 1 | 61/100 |
| Qwen4 on Vulkan | 3m 42s | 46m 10s | 224,482 | 2 | 70/100 |
| Inkling on Nib | 5m 22s | 62m 16s | 273,009 | 3 | 72.5/100 |

Glimmer passed all 30 server delivery checks. But an owner could hide a chat on the server and still see it on desktop. Qwen4 on Radiance took another 7m 30s, got that round trip right and scored eight points higher. Both patches still needed work.

A **summary** is what the agent writes to make room when the conversation gets long. Glimmer needed none. Inkling spent 13m 51s writing three. The [run data](openbot-eval/runs.csv) also records tool errors and how much text each model read.

We scored one first attempt per setup. A quick first patch could take longer to correct. We haven’t measured time to acceptance or compared human reviewers with model reviewers.

## How to run a guided retry

Here’s how we’d follow up on [Glimmer’s sync bug](openbot-eval/README.md#what-broke). A human or a second model can review the diff and run the checks. Give one agent the edits at a time. We ran one GPU workload at a time on the 16 GB card.

These are example prompts for a future run.

1. **Give the worker a testable slice.** Start with the smallest path that crosses the relevant components.

   > Implement personal hide and restore for the owner. Hide through the server, read the result from desktop, then restore from desktop and read it back from the server. Add a second member and prove their state stays unchanged. Return the diff, tests run and anything you could not verify.

2. **Have the reviewer reproduce the failure independently.** Use fresh reads and a second identity. A test that calls the same helper twice can miss two stores disagreeing. If the reviewer reproduces Glimmer's failure, send back the observation.

   > Server hide succeeds, but a fresh desktop read still shows the agent. Trace how each side identifies the owner. Add a failing round-trip test first, then fix the mismatch. Keep the shared hide action and the other member's settings unchanged.

3. **Check the whole user journey before accepting.** Keep earlier tests and add one check at a time for the remaining behavior.

   > Send a question while the owner's phone is closed. Confirm only the other member receives it. Check previews, badges, sounds and management access separately. Restore on desktop and verify the prior alert rules return. List any checks that used a simulated device.

If the agent keeps reading the same files, save the diff and the smallest failing example. Start a fresh conversation with those two things. Count review time, restarts and failed attempts when you measure **time to acceptance**. Use the [two-member test](openbot-eval/RUBRIC.md#two-member-acceptance-exercise) before merging.

## What we tuned

The **context window** holds instructions, code, tool results and replies. The **KV cache** stores work the model has already done on that text. **Drafting** lets a faster predictor propose several tokens for the main model to check together. A token is a piece of text, sometimes just part of a word.

[Qwen4](#qwen4-settings-and-long-context) · [Glimmer](#glimmer-drafting-and-context) · [Inkling](#inkling-effort-and-prompt-reuse) · [Mistral](#mistral-on-32-gb-of-ram)

### Glimmer drafting and context

With Glimmer, letting the number of draft tokens change during a request gave us the shortest [repair time](BENCHMARKS.md#oh-my-pi-repository-tasks). All three setups passed. They also generated different amounts of text.

| Drafting mode | Both repairs |
|---|---:|
| Off | 69.69 s |
| Fixed at 15 tokens | 43.35 s |
| Adaptive, 4 to 15 tokens | 36.17 s |

If you don’t have the experimental patch, try the fixed setting. Our adaptive version started at eight tokens. It doubled the window after two rounds in a row with at most one rejection each. It halved the window after two rounds below one-third acceptance. The main model checked the drafts the same way throughout.

Both setups below used Unsloth UD-Q3_K_XL on llama.cpp Vulkan and allowed 16,384 output tokens per call, including reasoning.

| Job | Context | KV cache | Effort | Sampling |
|---|---:|---|---|---|
| Short repairs | 65,536 | Q8_0 | Low | Temperature 0 |
| Openbot | 307,200 | Q4_0 | High | Temperature 1, top P 0.95, top K 64 |

### Inkling effort and prompt reuse

For short edits, start with `low`. Choose whether to give the model tools separately. For a text-only conversation, omit the tools.

We used GSQ IQ3_S on Nib HIP with dense attention, FP8 prefill, Q4_0 KV, a 307,200-token slot and DFlash 2 at a 0.8 threshold. Sampling used temperature 1, top P 1, top K 0 and min P 0.

| Effort | Three text turns | Two tool-assisted repairs | Repair output tokens | GPU energy on repairs |
|---|---:|---:|---:|---:|
| `low` | 30.10 s | 30.08 s | 3,453 | 2.35 Wh |
| `high` | 59.71 s | 67.13 s | 8,250 | 5.38 Wh |

Both settings passed each [text stage](openbot-eval/DIALOGUE.md) and both [repairs](openbot-eval/REPAIRS.md). Only high effort had a scored Openbot attempt.

Keep stable instructions and tool schemas first. Append the new requirement or failure at the end. In a [controlled prefix test](openbot-eval/SPEED.md#reusing-a-changed-prefix), restoring a cached prefix cut two follow-ups from 22.24 s cold to 3.01 s warm. That was a synthetic replay with an experimental snapshot, so budget separately for a real handoff.

### Qwen4 settings and long context

**Small fixes.** Our [repair runs](BENCHMARKS.md#oh-my-pi-repository-tasks) used GSQ-RCO IQ3_XXS on Vulkan, Q8_0 KV, a 65,536-token context and two-token prediction (MTP).

- **Low** kept thinking on and used greedy decoding at temperature zero.
- **High** used the [Qwen4 thinking settings](SAMPLING.md#sampling-settings) at temperature 1.

**Openbot.** We used [Radiance with IQ4R-V4 and DFlash2](BENCHMARKS.md#qwen4-on-radiance), INT8 KV and 307,200 tokens. We requested high effort with thinking preserved, temperature 1, top P 0.95, top K 20 and min P 0.

**Long logs.** Use a lookup tool to check exact IDs. The [Vulkan test](BENCHMARKS.md#agent-sessions) used Q4_0 KV and a 307,200-token slot. Qwen4 found the labels at 250,272 input tokens and missed at 300,278.

### Mistral on 32 GB of RAM

Use **[ExLlamaV3 RDNA4 (`SC2.60bpw`)](models/nemochonk-nano-95b/exllamav3-rdna4.md)** instead of Strata or Maya when running NemoChonk-Nano-95B on 16 GB VRAM + 32 GB RAM. With 6 Zen 4 AVX-512 VBMI CPU threads (`EXL3_MOE_HOST_CORES=0`), `--shm-size=1g`, and saved heterogeneous `expert_stats` (`EXL3_MOE_SPLIT_BALANCE=1`, `SPLIT=352` at `128K`), it reaches **106.7–127.9 tok/s solo decode** and **2,321 tok/s prefill** with zero swap growth, passing **144/144** coding cases and **`100/100`** on [infra-code-v1](models/infra-code-bench.md) at `low` effort with a `16K` output cap. Do **not** default NemoChonk (or Qwen4) to `high` effort on single-turn coding/infra — both regressed (`100 → 90` and `99 → 78`) by overthinking past `16,384` tokens, while `low` with a generous `16K` cap outperformed both `low/4K` and `high/16K`.

For earlier Strata/Maya comparisons: Strata v0.2.35 [65K profile](STRATA-NEMO.md#oh-my-pi-on-strata) ran at `45–47 t/s`, [Maya-S](openbot-eval/SPEED.md#maya-s-on-hip) passed both repairs in `120.66 s` at `51.7 t/s`, and [Strata v0.2.36](STRATA-NEMO.md) regressed on 307K decode and 65K repair tool calls.

## Addendum

### Earlier tests with thinking disabled

We kept these runs so readers can account for the faster times in the raw tables. We exclude them from our coding recommendations.

- **Qwen4 on Vulkan** finished the [two repairs](BENCHMARKS.md#oh-my-pi-repository-tasks) in 27.63 s and passed all 40 checks. On the [first chat turn](openbot-eval/DIALOGUE.md) it passed only 4 of 8 cases. High effort passed all 8.
- **Inkling on Nib** with effort `none` passed the three chat turns in 4.63 s and took 35.34 s with tools on the two repairs. Low effort finished the repairs in 30.08 s.
- **Qwen4 on Radiance** used temperature zero for a separate [log lookup](BENCHMARKS.md#qwen4-on-radiance). It found all three labels at 300K and two at 400K. All three long answers failed strict JSON parsing.

The [Qwen4 direct](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) repair run used `enable_thinking: false`, temperature 0.7, top P 0.8, top K 20, min P 0 and presence penalty 1.5. The tested template rejected combining that flag with low effort.

## Recommended production recipes and fixes

Summary of verified per-model configs, patches, sampling, and thinking-budget rules from [infra-code-v1](models/infra-code-bench.md) (18 arms) and the 7 scored [Openbot trials](openbot-eval/README.md):

- **Muse Glimmer 1.5 30B (Stock or Uncensored IQ4R, Radiance Turbo):** build Radiance v2.11.0 with PRs `#1503`, `#1517`, `#1532`, `#1533`, `#1562`, `#1497`, `#1565` (`kChained[]`), masked tree + 32-WGP split prefill, `selector-gtt`, compact U3/U4 DFlash2 draft, `RADIANCE_AQL_CHAIN_ROOM=0`, `RADIANCE_I8_CHAIN_ALL=1`, `batch=64`, `headroom=96`, `65,536` `i8` KV. Official sampling: `T=1.0, top_p=0.95, top_k=64` (no penalties). Best effort: **`medium` (`strength=32`), no hard cap** (`100/100` in `83.9 s`, `3.0×` faster than `high`), `low` for sub-minute interactive coding (`99/100` in `43.6–49.0 s`), or `high` + `thinking_token_budget: 2560` (`100/100` in `142.9 s`).
- **NemoChonk-Nano-95B (`SC2.60bpw`, ExLlamaV3 RDNA4):** run rootless Podman `exl3-rdna4` (ExLlamaV3 v1.7.5 + RDNA4 patches, ROCm 7.2.4) with `--shm-size=1g`, `EXL3_MOE_HOST_CORES=0` (all 6 Zen 4 AVX-512 VBMI physical threads), `EXL3_MOE_SPLIT_BALANCE=1` with warmed `expert_stats`, `DRAFT=mtp`, `VISION=0`, and an SSE retry wrapper for empty Mistral `tool_calls` parse warnings on autonomous runs. Official sampling: `T=1.0`, **`top_p=1.0`**, **`min_p=0.005`**, `top_k=0` (never lower `top_p` to `0.95` — triggers endless loops; always pass `min_p=0.005`). Best effort: **`low` + `max_tokens: 16384`** uncapped (`100/100` in `241.7 s`); for `high`, pair with TabbyAPI **`reasoning_budget_tokens: 6144–8192`** + `reasoning_budget_message` (rescued `90 → 100/100`, `-20.5%` wall time); for autonomous Openbot (`256K`, `SPLIT=368`, `compact_at=196K`), `low` + `6144` budget + retry guard scored **`76.5/100` (#1)** at `110.9` decode t/s.
- **Qwen4-35B-A3B (`IQ4R-V4` + DFlash2, Radiance):** `radiance-knobs-build` with `RADIANCE_AQL_CHAIN_ROOM=0`, `RADIANCE_I8_CHAIN_ALL=1` (`+15%` decode), `expert_tiered`, `host-pool-mib: 12288`, `ngram-placement: disk`, `307,200` `i8` KV. Official thinking sampling: `T=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0, preserve_thinking: true`. Use **`low` + `16K` cap** for single-turn coding/infra (`99/100` in `96.3 s`); abrupt hard thinking caps did not rescue `high` (`78/100`, Radiance 2.11.0 issue `#1573` — track PR `#1578` `RADIANCE_QSA_PAIR=0`).
- **General rule:** tune **effort** first with a generous `16K` output cap and avoid DRY/presence penalties inside thinking. Use hard thinking caps only with a graceful wrap-up cue (`reasoning_budget_message`) or as a high-ceiling loop guard.

## Multi-model hotswitching on one 16 GB GPU

Radiance's built-in fleet (`docs/MULTIMODEL.md`) can swap `.rad` models (Glimmer + Qwen4) on one port, but cannot manage NemoChonk's Podman ExLlamaV3 container. To keep **all three model families available simultaneously** to coding harnesses behind a single OpenAI endpoint on one 16 GB card, use [**`llama-swap`**](https://github.com/mostlygeek/llama-swap) (`v285+`, single static Go binary):

- Manages both native Radiance binaries and rootless Podman containers (`cmd` + `cmdStop: "podman rm -f ..."`), guaranteeing single-GPU exclusivity and idle unloading (`ttl`).
- Supports `filters.setParams` and `filters.setParamsByID` to inject model-specific sampling/budgets (`min_p: 0.005`, `reasoning_budget_tokens`) and expose instant zero-reload effort aliases (`glimmer:low`, `glimmer:medium`, `nemochonk:low`, `nemochonk:high`, `qwen4:low`).
- Ships a built-in Web UI with live logs, manual load/unload controls, runtime profiles, request activity metrics, and native Linux `sysmon`/`sysfs`/`rocm-smi` GPU performance monitoring.
