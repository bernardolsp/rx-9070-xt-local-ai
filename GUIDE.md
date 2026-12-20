# Choosing a local coding agent

[Results](README.md) · [Full Openbot evaluation](openbot-eval/README.md) · [Sampling settings](SAMPLING.md)

**If a human or stronger model can review the diff and steer the next attempt, our first choice for a substantial repository task is local Glimmer 1.5 30B.** It got to a reviewable change fastest on Openbot. For a small, precisely specified change, the best choice depends on what the worker can do and how cheaply you can check it.

| Work you want to delegate | Start with | Why we would pick it |
|---|---|---|
| Explore a repository, edit several files, return a patch for review | Local Glimmer with adaptive DFlash-2 | It finished Openbot in 16m 12s. It also completed both [short repairs](BENCHMARKS.md#oh-my-pi-repository-tasks) in 36.17 s at low effort. |
| Revise one function as you add requirements, without tools | Inkling 2 Mini on Nib, effort `none` | It passed all three [dialogue stages](openbot-eval/DIALOGUE.md) in 4.63 s total. Glimmer low took 13.72 s. |
| Fix a narrow bug with a strong test suite | Qwen4 direct with two-token MTP | Both repairs passed in 27.63 s. Keep the tests close. It passed only 8/36 cases on the separate [cache exercise](BENCHMARKS.md#coding-with-a-larger-output-budget). |
| Run short tool-assisted edits while keeping Inkling loaded | Inkling on Nib, effort `low` | Both repairs passed in 30.08 s. Switching models for a small timing difference can cost more than it saves. |
| Give one agent a long, uninterrupted attempt with quality as the priority | Inkling on Nib, effort `high`, followed by independent review | It earned 72.5/100 on Openbot and got owner sync and recipient selection right. It still exposed previews and alerts. |

## Why Glimmer for repeated attempts?

[Openbot](openbot-eval/README.md) required changes across server storage, desktop, browser and mobile. The useful question for a reviewer is how long it takes to get a diff back and what still needs fixing.

| Deployment | First edit | Finished | Output tokens | Summaries | Review |
|---|---:|---:|---:|---:|---:|
| Local Glimmer | 2m 54s | 16m 12s | 44,578 | 0 | 64.5/100 |
| Hosted Glimmer via Stencil | 5s | 27m 40s | 67,654 | 1 | 61/100 |
| Qwen4 | 3m 42s | 46m 10s | 224,482 | 2 | 70/100 |
| Inkling on Nib | 5m 22s | 62m 16s | 273,009 | 3 | 72.5/100 |

Local Glimmer returned its submission **29m 58s before Qwen4** and **46m 04s before Inkling**. It generated far fewer tokens and avoided summarizing its history. Inkling's summaries alone took 13m 51s. The [run data](openbot-eval/runs.csv) includes tool errors, prompt volume and time spent on summaries.

On the [two smaller repositories](BENCHMARKS.md#oh-my-pi-repository-tasks), Glimmer low also finished ahead of Qwen4 with low effort and MTP, 36.17 s versus 72.44 s. Switching Qwen4 to direct answers reversed that ordering. That is why we would choose by workload and the strength of the tests.

A faster first pass leaves time for a reviewer to find a concrete failure and request a focused correction. The tradeoff was real. Glimmer passed all 30 server recipient checks while desktop and server disagreed about the owner's preference. Inkling handled that round trip correctly.

**What we measured.** Each deployment had one scored first attempt. The separate three-turn exercise added requirements without giving test feedback. We did not measure time to an accepted patch after reviewer feedback, compare human and model reviewers, or run concurrent agents on the GPU. The fastest first pass could still take longer to correct.

## How to run a guided retry

For a multi-agent workflow, give a human or stronger model the reviewer role. The reviewer defines acceptance, inspects evidence and decides what to fix next. Let one local worker own the edits at a time. On this 16 GB card we ran a single GPU workload at once. A reviewer can work from a focused diff, test results and a short description of the remaining failure.

Here is how we would divide the Openbot task. These example prompts are a proposed follow-up to the [observed failures](openbot-eval/README.md#what-broke).

1. **Give the worker a testable slice.** Start with the smallest path that crosses the relevant components.

   > Implement personal hide and restore for the owner. Hide through the server, read the result from desktop, then restore from desktop and read it back from the server. Add a second member and prove their state stays unchanged. Return the diff, tests run and anything you could not verify.

2. **Have the reviewer reproduce the failure independently.** Use fresh reads and a second identity. A test that calls the same helper twice can miss two stores disagreeing. If the reviewer reproduces Glimmer's failure, send back the observation.

   > Server hide succeeds, but a fresh desktop read still shows the agent. Trace how each side identifies the owner. Add a failing round-trip test first, then fix the mismatch. Keep the shared hide action and the other member's settings unchanged.

3. **Check the whole user journey before accepting.** Keep earlier tests and add one check at a time for the remaining behavior.

   > Send a question while the owner's phone is closed. Confirm only the other member receives it. Check previews, badges, sounds and management access separately. Restore on desktop and verify the prior alert rules return. List any checks that used a simulated device.

If the worker repeats the same reads or stops making edits, pause and narrow the task. Save the current diff and the smallest failing example. Start a fresh round if the history has become mostly tool output. Track **elapsed time through acceptance**, including review, restarts and failed attempts. Keep the [scenario verdict](openbot-eval/RUBRIC.md) separate from the numeric score.

## What we tuned

### Glimmer drafting and context

We used Unsloth UD-Q3_K_XL on llama.cpp Vulkan. For short repairs we used a 65,536-token context, Q8_0 KV cache, low effort and temperature zero. The full Openbot run used 307,200 tokens, Q4_0 KV, high effort, temperature 1, top P 0.95 and top K 64. Both allowed 16,384 output tokens per call, including reasoning.

Our experimental DFlash-2 change started with eight draft tokens. When the target accepted all but at most one token twice in a row, the draft window doubled up to a maximum of 15. Two rounds below one-third acceptance halved the window, down to a minimum of four. Target verification stayed the same. On the [repair pair](BENCHMARKS.md#oh-my-pi-repository-tasks), no drafting took 69.69 s, fixed 15 took 43.35 s and adaptive took 36.17 s. All passed. Output lengths differed, so the timing includes more than the drafting cost. Fixed 15 is the measured fallback for this pair if the experimental patch is unavailable.

### Inkling effort and prompt reuse

We used GSQ IQ3_S on Nib HIP with dense attention, FP8 prefill, Q4_0 KV, a 307,200-token slot and DFlash 2 at a 0.8 threshold. Sampling used temperature 1, top P 1, top K 0 and min P 0.

| Effort | Three text turns | Two tool-assisted repairs | Repair output tokens | GPU energy on repairs |
|---|---:|---:|---:|---:|
| `none` | 4.63 s | 35.34 s | 4,135 | 2.75 Wh |
| `low` | 30.10 s | 30.08 s | 3,453 | 2.35 Wh |
| `high` | 59.71 s | 67.13 s | 8,250 | 5.38 Wh |

All three passed each [text stage](openbot-eval/DIALOGUE.md) and both [repairs](openbot-eval/REPAIRS.md). Only high effort had a scored Openbot attempt. For text-only requests, omit tools or set `tool_choice` to `none`. Setting `reasoning_effort` to `none` still allowed tool calls in the agent tests.

Keep stable instructions and tool schemas first. Append the new requirement or failure at the end. In a [controlled prefix test](openbot-eval/SPEED.md#reusing-a-changed-prefix), restoring a cached prefix cut two follow-ups from 22.24 s cold to 3.01 s warm. That was a synthetic replay with an experimental snapshot, so budget separately for a real handoff.

### Qwen4 direct and long context

For the short repairs we used GSQ-RCO IQ3_XXS on Vulkan, Q8_0 KV, 65,536 tokens and two-token multi-token prediction (MTP). We disabled thinking and set temperature 0.7, top P 0.8, top K 20 and presence penalty 1.5. With low effort and greedy sampling, the MTP pair took 72.44 s. Changing both reasoning and sampling prevents attributing the difference to one switch.

The [long-context test](BENCHMARKS.md#agent-sessions) used a different profile. With Q4_0 KV and a 307,200-token slot, Qwen4 found the requested labels at 250,272 input tokens and missed at 300,278. Give the worker relevant files and exact failing cases. Verify identifiers before acting on them.

### Mistral on 32 GB of RAM

For NemoChonk Compact we limited host expert memory to 20 GiB and used a 15 GiB GPU budget. The [65K profile](STRATA-NEMO.md#oh-my-pi-on-strata) was faster for the short repair pair than the 307K profile. In a separate [Maya-S experiment](openbot-eval/SPEED.md#maya-s-on-hip), staging uploads through an 8 MiB pinned buffer let the model load in about 21 s. We kept drafting off because it slowed the short screen. The staged model passed both repairs in 120.66 s excluding load. We have no scored full-feature run for it.
