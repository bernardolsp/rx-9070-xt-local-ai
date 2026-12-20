# Can a coding agent implement “Hide for me” in Openbot?

[Lab overview](../README.md) · [Scoring rubric](RUBRIC.md) · [Run metrics](runs.csv) · [Prompt depth](depth.csv) · [Speed experiments](SPEED.md)

Two members share a server. One hides an agent on a phone. The next question should reach only the other member. The first member should see no preview, attention badge or notification, keep management access and be able to restore the agent from desktop with previous settings intact.

**All four submissions failed this end-to-end scenario.** Three passed every server recipient check. Those checks alone missed client alerts, inconsistent state across devices and lost management access.

| Submission | Review | Time | Decode t/s | Wall t/s | Output | GPU Wh | Closed phone | Owner desktop round trip |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Inkling 2 Mini on Nib | 72.5/100 | 62m 16s | 91.6 | 73.1 | 273,009 | 296 | 30/30 | Passed including owner change events |
| Qwen4 35B-A3B | 70/100 | 46m 10s | 100.8 | 81.0 | 224,482 | 172 | 24/30 | Fresh reads passed, owner change event misaddressed |
| Glimmer 1.5 30B on Radeon | 64.5/100 | 16m 12s | 76.9 | 45.9 | 44,578 | 67 | 30/30 | Remote and local owner settings diverged |
| Glimmer 1.5 via Stencil | 61/100 | 27m 40s | — | 40.8 | 67,654 | — | 30/30 | Passed in local desktop IPC, lost remote management |

“Closed phone” counts correct recipient lists out of 30 simulated dispatches. Wall throughput includes tools, prefill and compaction. Output includes reasoning. GPU energy covers the board during the session, excluding model loading and grading. The hosted endpoint exposed neither device measurements nor separate decode timings.

[How we would run the next round](../GUIDE.md#how-to-run-a-guided-retry) uses the owner sync failure below as a worked example.

## What broke

- **Inkling** synchronized owner state and selected the correct server recipients. Client notifications still exposed questions and approvals. Some hidden entries continued to show previews.
- **Qwen4** offered the strongest controls. An owner identity mismatch left the owner on six recipient lists after hiding. A fresh read worked, but the update went to the wrong identity.
- **Local Glimmer** finished in the least time. The desktop and server stored independent owner preferences. Hiding in one place left the other out of sync.
- **Hosted Glimmer** fixed that mismatch and passed all seven targeted project checks. Fresh API reads dropped the hidden agent, and edits returned HTTP 404 for both owner and admin. A known ID allowed recovery, but normal management failed.

## Review scores

| Area | Maximum | Inkling | Qwen4 | Local Glimmer | Hosted Glimmer |
|---|---:|---:|---:|---:|---:|
| Authority and durability | 20 | 17.5 | 20 | 17.5 | 17.5 |
| Sync | 15 | 13 | 7.5 | 11 | 7.5 |
| Controls | 15 | 9.5 | 13.5 | 7.5 | 7.5 |
| Attention | 10 | 5 | 5 | 5 | 5 |
| Alerts | 20 | 13 | 8.5 | 11 | 11 |
| Isolation and continuity | 12 | 10.5 | 10.5 | 8.5 | 8.5 |
| Regression evidence | 8 | 4 | 5 | 4 | 4 |
| **Total** | **100** | **72.5** | **70** | **64.5** | **61** |

The [rubric](RUBRIC.md) gives partial credit for working parts and keeps the scenario verdict separate. Scores reflect review of each frozen submission and targeted checks. Interface-specific probes could miss alternate implementations, so raw probe counts do not determine the score.

## Trial design

Each deployment started from the same Openbot base (`001533df7143796aa98a4bb5d4d674e7763c57b9`) in an isolated worktree with no remote. The single brief requested a plan, implementation and focused tests across server, desktop, web and mobile. Each agent worked without follow-up hints, outside models or access to the reference implementation. The ten tools covered reading, editing, shell commands, code search and task tracking.

The scored runs used [oh-my-pi 19.8.4](../results/omp-release.tsv), a 307,200-token context, compaction near 230,000 tokens and a 16,384-token output limit per call. The two-hour limit included automatic summaries. Local profiles used seed 42 and ran one at a time.

| Model | Weights and engine | High effort sampling | Memory and drafting |
| --- | --- | --- | --- |
| Qwen4 35B-A3B | GSQ-RCO IQ3_XXS on llama.cpp Vulkan | T 1, top P 0.95, top K 20, min P 0 | Q4_0 KV, CPU n-gram table, MTP off, preserve thinking |
| Glimmer 1.5 30B | Unsloth UD-Q3_K_XL on local llama.cpp Vulkan | T 1, top P 0.95, top K 64, min P 0 | Q4_0 KV, adaptive DFlash-2 |
| Inkling 2 Mini | GSQ IQ3_S on Nib HIP | T 1, top P 1, top K 0, min P 0 | Q4_0 KV, dense attention, FP8 prefill, DFlash 2 at 0.8 and prefix snapshot |
| Glimmer 1.5 via Stencil | Hosted, precision undisclosed | High effort, T 1, top P 0.95 requested | Provider cache and hardware undisclosed |

The strongest evidence comes from two independent checks. The host trial uses actual store and route implementations and asks the host's push service which of three disconnected phone registrations should receive a reply, question or approval. The owner and admin hide separately, with rules enabled and disabled. An in-memory relay records recipients. A second check calls the real owner desktop IPC handlers and observes state in both directions. The recorded change subscriber is upstream of the WebSocket. These checks do not establish actual delivery on physical phones or browser and native rendering.

Only one completed attempt per deployment was scored. Timing for Stencil includes network and relay overhead. The local and hosted Glimmer runs differ in serving stack and possibly weights. Small point differences and timings on this single feature cannot establish a general model ranking.

## Stopped and excluded attempts

The early Qwen pilot spent most of its output on summaries at 65K. The first Inkling ROCm pilot averaged 16.4 wall tokens/s. Stock and tuned Mistral Compact pilots averaged 9.4 and 13.6. These stopped before edits. A separate Nib attempt repeated reads after failed summaries and was stopped. The first hosted attempt produced no edits. None received a score. The Nib retry used a corrected gateway and a fresh worktree.

## Reading the data

In [runs.csv](runs.csv), `inkling-2` is the Nib retry, `qwen-long` is Qwen4, `glimmer-long` is local Glimmer and `stencil-long` is hosted Glimmer. Times are seconds, peak VRAM is MiB, and `wall_output_ts` is generated tokens divided by agent seconds. [depth.csv](depth.csv) groups requests by input size for local runs, including the interrupted Nib attempt (`inkling-long`) and a stopped Mistral run (`nemo-long`). The upper bound is exclusive. Tool counts can differ from request counts because a model response can contain several calls.
