# Full-Stack Feature Evaluation: Implementing "Hide for me" in a Multi-User App (`openbot-eval`)

Links: [overview](../README.md), [agent TL;DR](../TLDR.md), [per-model results](../models/README.md), [what broke](#what-broke), [scores](#review-scores), [timings](#speed-and-energy), and [test setup](#trial-design).

## About Openbot

[Openbot](https://github.com/openbot-hub/openbot) lets you work with AI agents like Codex and Claude Code from one workspace. People can share a server, chat with different agents and respond when an agent asks a question or needs approval.

In the [version we tested](https://github.com/openbot-hub/openbot/tree/001533df7143796aa98a4bb5d4d674e7763c57b9), the existing Hide agent action affected everyone on the server, and muting an agent left its chat in the list. A [feature request](https://github.com/openbot-hub/openbot/issues/11831) proposed giving each person a separate choice.

For this evaluation, we prefer Qwen4-35B-A3B on Radiance. Radiance (v2.11.0, on [Codeberg](https://codeberg.org/StillDeadcode/radiance)) is a standalone Linux HIP engine for AMD RDNA4 (`gfx1201`) and Strix Halo GPUs that loads `.rad` containers with bundled DFlash2 drafting and tiered experts across VRAM, RAM, and disk.

## What did we ask the coding agents to do?

We built this evaluation around the [family server example in the issue](https://github.com/openbot-hub/openbot/issues/11831#issuecomment-7849948145). Openbot is the software being changed. Qwen4, Inkling and Glimmer are the models we asked to change it.

Imagine Ada and Bob share an Openbot server. Ada hides an agent called Amber on her phone. When Amber asks a question, Bob should still get it. Ada should see no notification, badge or message preview. She should still be able to manage Amber and bring the chat back from her desktop with her old alert settings intact.

A sidebar filter could hide Amber on one screen. To finish the job, the code also has to remember *who* hid her, tell the other devices and stop the server from waking Ada’s phone. Ada’s permissions and Amber’s ongoing work should stay exactly as they were.

## How the evaluation works

1. **Give each setup the same job.** We tested Qwen4 on Radiance and Vulkan, Glimmer locally and through the hosted Stencil service, and Inkling on Nib. Each got a clean copy of the same code, one written brief and up to two hours with the same coding tools.
2. **Let it work independently.** The agent could search, edit and run tests. It had to produce a working patch without hints or access to the reference implementation.
3. **Review what it actually changed.** We saved the final patch, inspected the code and ran independent checks. The [100-point rubric](RUBRIC.md) gives credit for working pieces. We also record whether Ada and Bob could complete the whole scenario. If a check can’t run, we mark it unverified.

This is our own test of one proposed feature. The scores describe the submitted patches. They say little about how a model would handle a different project.

All seven patches failed the two-person test. Six picked the right recipients in every server test, but a desktop or browser could still decide to show an alert.

## What broke

**NemoChonk 95B on ExLlamaV3** scored highest (**76.5/100** in 27m 53s, 95.98 Wh), ahead of Qwen4 on Radiance (`72.5/100`, 23m 42s, 87.55 Wh) and Inkling on Nib (`72.5/100`, 62m 16s, 296 Wh). All three kept owner settings in sync and passed all 30 simulated phone delivery tests. *(Note: NemoChonk ran at `low` effort with a 6,144-token thinking budget in a 256K window; the six earlier runs used `high` effort and 307K.)*

| Setup | What worked | What a user could still notice |
|---|---|---|
| [NemoChonk 95B on ExLlamaV3](../models/nemochonk-nano-95b/exllamav3-rdna4.md) | Highest score (**76.5/100**). All seven project checks, 0 mobile TS errors, 30/30 closed-phone push, owner desktop round trip, all 4/4 sidebar selectors (including pinned), and server live-activity exclusion (`liveExcluded: true`) passed. | Desktop/browser question and approval alerts, notification sounds, and hidden-row previews when hidden agents work still leaked. Unknown agent IDs returned 200. |
| Qwen4 on Radiance | Owners and admins kept management access. All seven project checks, an extra push test and mobile type checking passed. | Pinned chats, previews and live activity could reveal Amber. All three desktop alert tests failed. The browser still showed questions and approvals. |
| Inkling on Nib | Owner settings synced across devices. The server chose the right recipients. | Some hidden chats showed previews. Questions and approvals could still trigger alerts. |
| Qwen4 on Vulkan | It earned the most points for user controls. A fresh read showed the correct setting. | Updates went to the wrong owner identity. The server still included the owner in six deliveries. |
| Local Glimmer | It returned the first patch in 16m 12s and passed every server delivery check. | Desktop and server each kept a separate preference. Hiding Amber in one place left her visible in the other. |
| [Glimmer with split KV](../models/split-kv.md) | Signed-in owner reads and restore worked. All 30 closed-phone recipient lists passed. | Desktop alerts, browser questions and approvals, previews and a waiting chat still leaked. The new attention test left state behind and broke a later check. |
| Hosted Glimmer | The owner’s setting synced locally. All seven targeted project checks passed. | Amber disappeared from the management list. Edits returned HTTP 404 for owners and admins. Recovery required knowing Amber’s ID. |

[See how we’d ask Glimmer to fix the sync bug](../GUIDE.md#how-to-run-a-guided-retry).

## Review scores

The [rubric](RUBRIC.md) gives partial credit for working parts. We reviewed the code each agent submitted and ran targeted tests. A test written for one interface can miss a working alternative, so we checked the code before assigning points.

| Area | Maximum | Inkling | Qwen4 Vulkan | Local Glimmer | Hosted Glimmer | Qwen4 Radiance | Glimmer split KV | NemoChonk EXL3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Authority and durability | 20 | 17.5 | 20 | 17.5 | 17.5 | 20 | 17.5 | 17.5 |
| Sync | 15 | 13 | 7.5 | 11 | 7.5 | 13 | 13 | 13 |
| Controls | 15 | 9.5 | 13.5 | 7.5 | 7.5 | 9.5 | 9.5 | 10 |
| Attention | 10 | 5 | 5 | 5 | 5 | 5 | 5 | 7.5 |
| Alerts | 20 | 13 | 8.5 | 11 | 11 | 9 | 11 | 13 |
| Isolation and continuity | 12 | 10.5 | 10.5 | 8.5 | 8.5 | 10.5 | 10.5 | 10.5 |
| Regression evidence | 8 | 4 | 5 | 4 | 4 | 5.5 | 4 | 5 |
| **Total** | **100** | **72.5** | **70** | **64.5** | **61** | **72.5** | **70.5** | **76.5** |

The six earlier runs earned 5 of 10 points for attention; NemoChonk EXL3 reached 7.5/10 by adding server live-activity push exclusion (`liveExcluded: true`) and broader unread filtering. That category covers the places that tell you something needs a response, including unread counts, waiting lists and live activity.

## How we checked delivery and sync

1. **Closed phone.** We registered three simulated phones, then disconnected them. An owner and an admin each hid and restored the agent with notification rules on and off. The real server chose who should receive replies, questions and approvals. A test relay recorded the recipients. A score of 30/30 means all 30 lists were correct.
2. **Owner desktop round trip.** We changed the setting on the server and read it on desktop, then reversed the direction. We called the desktop’s own message handlers and checked change events before they reached the WebSocket.

These checks used simulated devices. We didn’t deliver alerts to physical phones or render browser and native windows. The [full acceptance exercise](RUBRIC.md#two-member-acceptance-exercise) describes what to check on real clients.

## Speed and energy

Radiance generated text fastest over the whole session. Glimmer finished first because it wrote less than a third as many tokens as Qwen4 on Radiance.

| Submission | Review | Time | Decode t/s | Wall t/s | Output | GPU Wh | Closed phone | Owner desktop round trip |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| NemoChonk 95B on ExLlamaV3 | 76.5/100 | 27m 53s | 110.9 | 64.4 | 107,712 | 95.98 | 30/30 | Passed including owner change events |
| Qwen4 on Radiance | 72.5/100 | 23m 42s | 157.8 | 103.0 | 146,540 | 87.55 | 30/30 | Passed including owner change events |
| Inkling 2 Mini on Nib | 72.5/100 | 62m 16s | 91.6 | 73.1 | 273,009 | 296 | 30/30 | Passed including owner change events |
| Qwen4 on Vulkan | 70/100 | 46m 10s | 100.8 | 81.0 | 224,482 | 172 | 24/30 | Fresh reads passed, owner change event misaddressed |
| Glimmer 1.5 split KV | 70.5/100 | 17m 47s | 77.2 | 46.5 | 49,665 | 76.21 | 30/30 | Fresh signed-in reads passed |
| Glimmer 1.5 30B on Radeon | 64.5/100 | 16m 12s | 76.9 | 45.9 | 44,578 | 67 | 30/30 | Remote and local owner settings diverged |
| Glimmer 1.5 via Stencil | 61/100 | 27m 40s | — | 40.8 | 67,654 | — | 30/30 | Passed in local desktop IPC, lost remote management |

- **Decode t/s** counts tokens per second while the engine generates text. **Wall t/s** includes reading prompts, running tools and summarizing the conversation.
- **Output** includes reasoning and summaries. Models split text into tokens differently.
- **GPU Wh** measures the graphics card’s energy during the job, excluding model loading and grading. Stencil’s time includes network and relay delays. The provider didn’t report decode time or GPU usage.

### What changed between the two Qwen4 runs?

On Radiance, Qwen4 generated 35% fewer tokens and averaged 27% more tokens per second over the session. Together those differences cut elapsed time by 49%. The model files, cache format and drafting method also changed, so we can’t assign the entire gain to the engine.

<details>
<summary>Radiance request counts and timing details</summary>

All 447 requests completed without HTTP errors. Eight of 491 tool calls reported errors. The largest input contained 230,527 tokens. The one automatic summary used 5,377 tokens and took 72.34 seconds.

Radiance accepted 51.03% of proposed draft tokens. For consistency across engines, we divided all output tokens by reported decode time. Excluding the first token of each request gives 157.3 tokens/s for Radiance.

</details>

## Trial design

We scored one completed attempt per setup. The brief asked for a short plan, working changes and focused tests across server, desktop, web and mobile. Each model did its own work without delegating to another model.

- **Starting point** — Each agent got an isolated copy of Openbot at `001533df7143796aa98a4bb5d4d674e7763c57b9` with no Git remote.
- **Tools** — [oh-my-pi 19.8.4](../results/omp-release.tsv) provided ten tools for reading, editing, searching code, running commands and tracking tasks.
- **Limits** — Each job had two hours, including automatic summaries. The agent could use 307,200 tokens of context and generate 16,384 tokens per call. It summarized its history near 230,000 tokens.
- **Local runs** — We ran one at a time with seed 42. The hosted Glimmer setup used different software and may have used different weights.

### Model settings

| Model | Weights and engine | High effort sampling | Memory and drafting |
| --- | --- | --- | --- |
| Qwen4 35B-A3B | [IQ4R-V4 on Radiance 2.11.0 HIP](../BENCHMARKS.md#qwen4-on-radiance) | T 1, top P 0.95, top K 20, min P 0 | INT8 KV, DFlash2 depth 3, preserve thinking |
| Qwen4 35B-A3B | GSQ-RCO IQ3_XXS on llama.cpp Vulkan | T 1, top P 0.95, top K 20, min P 0 | Q4_0 KV, CPU n-gram table, MTP off, preserve thinking |
| Glimmer 1.5 30B | Unsloth UD-Q3_K_XL on local llama.cpp Vulkan | T 1, top P 0.95, top K 64, min P 0 | Q4_0 KV, adaptive DFlash-2 |
| Glimmer 1.5 split KV | UD-Q3_K_XL on patched b13521 Vulkan | T 1, top P 0.95, top K 64, min P 0 | IQ4_NL global, FP16 window, adaptive DFlash-2 |
| Inkling 2 Mini split KV | UD-Q3_K_XL on patched b13521 Vulkan | T 1, top P 1, top K 0, min P 0 | IQ4_NL global, FP16 window, no draft. Stopped |
| Inkling 2 Mini | GSQ IQ3_S on Nib HIP | T 1, top P 1, top K 0, min P 0 | Q4_0 KV, dense attention, FP8 prefill, DFlash 2 at 0.8 and prefix snapshot |
| Glimmer 1.5 via Stencil | Hosted, precision undisclosed | High effort, T 1, top P 0.95 requested | Provider cache and hardware undisclosed |

## Stopped and excluded attempts

We left these attempts out of the scores. They help explain the settings we used for the completed runs.

- The early 65K Qwen run spent most of its output on summaries.
- Inkling on ROCm averaged 16.4 tokens/s over the session. Mistral Compact averaged 9.4 with stock settings and 13.6 after tuning. We stopped these runs before any edits.
- An earlier Nib run kept reading the same files after failed summaries. We fixed the gateway and retried in a fresh checkout.
- Inkling on Vulkan with split KV repeated two reads for its last 100 tool calls. We stopped it after 44m 39s with no patch. This loop started before a successful summary and persisted afterward.
- The first hosted attempt made no edits.
- **[NemoChonk Nano 95B on ExLlamaV3 RDNA4](../models/nemochonk-nano-95b/exllamav3-rdna4.md#openbot-autonomous-trial)** (`256K` Q4 KV, `SC2.60bpw`, `low` effort, `16K` cap) cleared the speed floor decisively — running 298 requests up to 196,918 tokens in **18m 10s** at **107.9 decode t/s (68.4 wall t/s, 65.49% MTP accept, 64.78 Wh, 0 MiB swap)** vs Strata's 13.6 wall t/s stall — and edited 44 files (`+1,094 / -109`). It stopped early at request 298 when TabbyAPI's Mistral streaming parser failed to parse tool-call arguments and returned `finish_reason="tool_calls"` with zero calls before the agent ran type checks. The frozen patch omits one `packages/contracts/package.json` export (`1/7` project checks; unscored), though a zero-credit read-only export mount passes all four existing E2E suites (`team`, `desktop`, `remote`, `mobile`); code review also found `GET /v1/agents` stripping personally hidden agents and an unmapped local-owner key.

## Reading the data

[Run totals](runs.csv) use seconds for time and MiB for peak video memory. Divide generated tokens by agent seconds to get `wall_output_ts`. One model response can request several tools.

| Run ID | Setup |
|---|---|
| `radiance-long` | Qwen4 on Radiance |
| `inkling-2` | Inkling on Nib, completed retry |
| `qwen-long` | Qwen4 on Vulkan |
| `glimmer-long` | Local Glimmer |
| `glimmerswa-long` | Glimmer with split KV |
| `inklingswa-long` | Inkling with split KV, stopped and listed in depth data only |
| `stencil-long` | Hosted Glimmer via Stencil |

[Requests by prompt size](depth.csv) groups local calls by input length. A range of 0 to 50,000 ends at 49,999. The file also includes the interrupted Nib run (`inkling-long`) and a stopped Mistral run (`nemo-long`).

[More on Inkling and Mistral speed](SPEED.md) · [How long individual calls took](DIALOGUE.md#independent-openbot-sessions)
