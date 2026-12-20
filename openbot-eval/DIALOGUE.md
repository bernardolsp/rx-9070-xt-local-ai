# Three rounds of coding feedback

The first message requests a Python function to choose notification recipients after personal hides, retaining order and suppressing duplicates. The second adds rules and event types. The third adds a legacy owner identifier, priority among conflicting settings and restore semantics. This deliberately isolates a problem the large repository trials exposed. It uses synthetic examples, no Openbot source and no reference code.

Each profile starts once, receives the same three messages, and sees its own previous visible answers. The first message also says to use plain Python without imports, side effects or input mutation. We omit private reasoning from replay and count its tokens in elapsed generation. No tools are available to the model. Requests allow 16,384 output tokens, seed 42 and a fresh chat per profile. Prompt caching is enabled. Each profile uses its own [sampling settings](../SAMPLING.md). The quick profiles and high-effort profiles answer different latency questions.

After each turn the isolated runner receives the submitted function and JSON arguments via stdin. The judge runs under a separate identity with no network, home directory or writable project. Expected values remain outside it. The comparison checks exact order and rejects input mutation. If the third submission fails, the script can give one failing example and recheck once. That extra turn is outside the three-turn total and its exposed example is no longer held out. Only counts, timings, failure indexes and digests are retained. The model's answer never becomes a host shell command.

The test measures whether the model preserves requirements as a user adds detail. The first three prompts give no grading feedback. The eight examples from the first turn recur on the next two turns. Report final correctness out of 30. The three rounds are dependent. One conversation cannot establish the benefit of prompting versus a single combined request, conversational preference, device behavior or repository-scale reasoning.

One conversation per profile. Each answer replaces the prior function. Each test set includes the prior examples. The third score covers 30 unique cases. Times include prompt processing and reasoning. Startup and grading are separate.

| Profile | Hide | Rules | Owner | Seconds by turn | Total s | Output tokens | Load s | Extra fix |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Glimmer low | 8/8 | 18/18 | 30/30 | 3.65 / 5.33 / 4.75 | 13.72 | 1,273 | 9.47 | — |
| Qwen4 direct | 4/8 | 18/18 | 30/30 | 5.53 / 4.42 / 4.91 | 14.86 | 1,519 | 9.82 | — |
| Inkling none on Nib | 8/8 | 18/18 | 30/30 | 0.59 / 1.34 / 2.70 | 4.63 | 899 | 2.10 | — |
| Inkling low on Nib | 8/8 | 18/18 | 30/30 | 5.46 / 9.35 / 15.29 | 30.10 | 3,978 | 9.11 | — |
| Glimmer high | 8/8 | 18/18 | 30/30 | 22.21 / 27.19 / 48.62 | 98.02 | 7,241 | 9.50 | — |
| Qwen4 high with MTP | 8/8 | 18/18 | 30/30 | 7.61 / 8.05 / 6.92 | 22.57 | 3,098 | 5.97 | — |
| Inkling high on Nib | 8/8 | 18/18 | 30/30 | 4.55 / 23.33 / 31.83 | 59.71 | 7,758 | 9.81 | — |

## Independent Openbot sessions

These calls came from autonomous tools on the much larger feature. They are different from waiting for a complete user-facing reply. Medians exclude summaries. The last two columns restrict the comparison to calls generating 256 to 768 tokens, including reasoning.

| Model | Calls | Median tokens | Median s | First edit s | Calls in range | Median s in range |
|---|---:|---:|---:|---:|---:|---:|
| Glimmer | 257 | 117 | 2.60 | 174.1 | 42 | 5.88 |
| Qwen4 | 415 | 277 | 3.35 | 222.4 | 146 | 4.94 |
| Inkling | 1,270 | 108 | 1.27 | 322.4 | 172 | 4.39 |
