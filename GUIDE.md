# Choosing a local coding agent

[Results](README.md) · [Full Openbot evaluation](openbot-eval/README.md) · [Sampling settings](SAMPLING.md)

**We’d start with Qwen4 on Radiance and keep thinking on for feature work.** In [Openbot](openbot-eval/README.md#about-openbot), hiding a chat for one person meant tracing a preference from a phone to the server, desktop and browser. Qwen4 at high effort tied for the best review score and finished in 23m 42s. Its patch still let some unwanted alerts through.

For a smaller job, ask one question first. **How will I know the fix is right?** If you can reproduce the bug and check the result in seconds, a quick first attempt can be worthwhile. If you need the model to work out what could break, keep thinking on.

[When to turn thinking off](#why-we-sometimes-turn-thinking-off) · [When to choose another model](#when-to-choose-another-model) · [Compare first attempts](#first-attempts) · [Try a guided retry](#how-to-run-a-guided-retry) · [Exact settings](#what-we-tuned)

## Why we sometimes turn thinking off

Suppose an invoice allocates a credit to the wrong line. You have a failing test, you know the expected amounts and you can check the other invoices after the fix. That’s when we’d try **direct mode**. Qwen4 skips the separate reasoning step and can still read the code, edit it and run the tests.

We tried three settings on the same [invoice and shuttle repairs](openbot-eval/REPAIRS.md). All three passed **40 out of 40 checks**. The direct run finished about 31 seconds sooner than high effort because it generated far less text. Its generation rate was actually slower.

| Qwen4 on Vulkan | Both repairs | Output tokens | Decode tokens/s | GPU energy |
|---|---:|---:|---:|---:|
| Thinking off | 27.63 s | 2,598 | 132.8 | 1.02 Wh |
| Low effort | 72.44 s | 10,046 | 157.5 | 4.42 Wh |
| High effort | 58.38 s | 7,344 | 145.7 | 3.46 Wh |

**Why did low effort take longest?** It generated 7,324 tokens on the shuttle fix alone. An effort setting doesn’t put a hard limit on reply length. We also changed [sampling settings](#qwen4-direct-and-long-context) between runs. With one attempt per setting, we can’t say how much time the thinking switch alone saved.

**Where would we keep thinking on?** Consider a small change to notification rules. It might affect an owner, an admin and another member differently. In the [first round of our chat test](openbot-eval/DIALOGUE.md), Qwen4 direct passed only 4 of 8 cases. High effort passed all 8. Direct mode caught up on the next turn. If we’d accepted the first answer, we’d have missed those four failures.

Our rule of thumb is to try direct mode when a mistake is cheap to catch. Run the tests and inspect the diff. If a test still fails, give the failing case to the model with thinking enabled. For unclear requirements, permissions or changes across devices, start with thinking enabled and review the result independently.

**What we’ve measured so far.** These small Qwen4 tests used llama.cpp on Vulkan. We haven’t repeated the repairs, chat exercise or four Python functions on Radiance. The [Radiance Openbot run](openbot-eval/README.md#trial-design) used high effort. Its score tells us how that setup performed on one feature. We haven’t compared reasoning levels on Openbot.

## When to choose another model

| If you need… | We’d try | Why |
|---|---|---|
| Quick revisions to one function in chat | [Inkling on Nib](#inkling-effort-and-prompt-reuse), effort `none` | It passed [all three rounds](openbot-eval/DIALOGUE.md) in 4.63 s total. Qwen4 direct took 14.86 s. |
| A first patch to review as soon as possible | [Local Glimmer](#first-attempts) | It finished Openbot 7m 30s before Qwen4 on Radiance. Its patch left the owner’s desktop and server out of sync. We haven’t timed the follow-up fixes. |
| A complete function within a tight output limit | [Glimmer with adaptive drafting](BENCHMARKS.md#python-coding-checks) | At 1,792 tokens per function, Glimmer passed 4/4. Qwen4 on Vulkan passed 2/4 and ran out of space twice. |
| Small repairs while Inkling is already loaded | [Inkling on Nib](#inkling-effort-and-prompt-reuse), effort `low` | Both fixes took 30.08 s. Switching to Qwen4 could cost more than the 2.45 s difference. |

## First attempts

We asked each agent to implement “Hide for me” across the [Openbot server and three clients](openbot-eval/README.md). **First edit** tells you when the agent first tried changing code. **Finished** tells you when you could review the whole patch.

| Deployment | First edit | Finished | Output tokens | Summaries | Review |
|---|---:|---:|---:|---:|---:|
| Local Glimmer | 2m 54s | 16m 12s | 44,578 | 0 | 64.5/100 |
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

[Qwen4](#qwen4-direct-and-long-context) · [Glimmer](#glimmer-drafting-and-context) · [Inkling](#inkling-effort-and-prompt-reuse) · [Mistral](#mistral-on-32-gb-of-ram)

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

Use `none` for quick chat turns and `low` for small repairs with tools. Both settings still allow tool calls. For text only, omit the tools or set `tool_choice` to `none`.

We used GSQ IQ3_S on Nib HIP with dense attention, FP8 prefill, Q4_0 KV, a 307,200-token slot and DFlash 2 at a 0.8 threshold. Sampling used temperature 1, top P 1, top K 0 and min P 0.

| Effort | Three text turns | Two tool-assisted repairs | Repair output tokens | GPU energy on repairs |
|---|---:|---:|---:|---:|
| `none` | 4.63 s | 35.34 s | 4,135 | 2.75 Wh |
| `low` | 30.10 s | 30.08 s | 3,453 | 2.35 Wh |
| `high` | 59.71 s | 67.13 s | 8,250 | 5.38 Wh |

All three passed each [text stage](openbot-eval/DIALOGUE.md) and both [repairs](openbot-eval/REPAIRS.md). Only high effort had a scored Openbot attempt.

Keep stable instructions and tool schemas first. Append the new requirement or failure at the end. In a [controlled prefix test](openbot-eval/SPEED.md#reusing-a-changed-prefix), restoring a cached prefix cut two follow-ups from 22.24 s cold to 3.01 s warm. That was a synthetic replay with an experimental snapshot, so budget separately for a real handoff.

### Qwen4 direct and long context

**Small fixes.** All three [repair runs](BENCHMARKS.md#oh-my-pi-repository-tasks) used GSQ-RCO IQ3_XXS on Vulkan, Q8_0 KV, a 65,536-token context and two-token prediction (MTP).

- **Direct** used `enable_thinking: false`, temperature 0.7, top P 0.8, top K 20 and presence penalty 1.5.
- **Low** kept thinking on and used greedy decoding at temperature zero.
- **High** used the [Qwen4 thinking settings](SAMPLING.md#sampling-settings) at temperature 1.

In the tested llama.cpp template, use one control at a time. Combining low effort with disabled thinking caused a template error.

**Openbot.** We used [Radiance with IQ4R-V4 and DFlash2](BENCHMARKS.md#qwen4-on-radiance), INT8 KV and 307,200 tokens. We requested high effort with thinking preserved, temperature 1, top P 0.95, top K 20 and min P 0.

**Long logs.** In a separate lookup test with thinking off, Radiance recovered all three labels at 300K but only two at 400K. Validate the response format before using it in automation.

The [Vulkan long-context test](BENCHMARKS.md#agent-sessions) used a different profile. With Q4_0 KV and a 307,200-token slot, Qwen4 found the requested labels at 250,272 input tokens and missed at 300,278. Give the worker relevant files and exact failing cases. Verify identifiers before acting on them.

### Mistral on 32 GB of RAM

For small jobs, start at 65K. With NemoChonk Compact we limited host expert memory to 20 GiB and used a 15 GiB GPU budget. The [65K profile](STRATA-NEMO.md#oh-my-pi-on-strata) was faster for the short repair pair than the 307K profile.

In a separate [Maya-S experiment](openbot-eval/SPEED.md#maya-s-on-hip), staging uploads through an 8 MiB pinned buffer let the model load in about 21 s. We kept drafting off because it slowed the short screen. The staged model passed both repairs in 120.66 s excluding load. We have no scored full-feature run for it.
