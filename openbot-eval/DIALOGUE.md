# How fast can a model revise one function in chat?

[Choosing a model](../GUIDE.md) · [Openbot results](README.md)

**Inkling on Nib took 4.63 seconds for all three replies** with effort set to `none`. It passed every check. Qwen4 with thinking off missed four cases on the first turn and recovered on the next, without seeing the test results.

We asked each model to write a Python function that decides who should get a notification. Each message added a requirement.

1. **Hide** — Skip people who hid the agent. Keep the recipient order and remove duplicates.
2. **Rules** — Account for notification rules and different event types.
3. **Owner** — Handle an older owner ID, resolve conflicting settings and support restore.

## Time and correctness by turn

The first three score columns show passing cases. The final 30 include the earlier examples. Total time includes reading the prompt and reasoning. Model startup appears separately under **Load**.

| Profile | Hide | Rules | Owner | Seconds by turn | Total s | Output tokens | Load s | Extra fix |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Glimmer low | 8/8 | 18/18 | 30/30 | 3.65 / 5.33 / 4.75 | 13.72 | 1,273 | 9.47 | — |
| Qwen4 direct | 4/8 | 18/18 | 30/30 | 5.53 / 4.42 / 4.91 | 14.86 | 1,519 | 9.82 | — |
| Inkling none on Nib | 8/8 | 18/18 | 30/30 | 0.59 / 1.34 / 2.70 | 4.63 | 899 | 2.10 | — |
| Inkling low on Nib | 8/8 | 18/18 | 30/30 | 5.46 / 9.35 / 15.29 | 30.10 | 3,978 | 9.11 | — |
| Glimmer high | 8/8 | 18/18 | 30/30 | 22.21 / 27.19 / 48.62 | 98.02 | 7,241 | 9.50 | — |
| Qwen4 high with MTP | 8/8 | 18/18 | 30/30 | 7.61 / 8.05 / 6.92 | 22.57 | 3,098 | 5.97 | — |
| Inkling high on Nib | 8/8 | 18/18 | 30/30 | 4.55 / 23.33 / 31.83 | 59.71 | 7,758 | 9.81 | — |

The fastest high-effort run was Qwen4 with multi-token prediction (MTP) at 22.57 seconds. Each setup saw its own previous answers, so these are three steps in one conversation. We didn’t compare that conversation with a single prompt containing every requirement.

<details>
<summary>Prompts, grading and timing</summary>

Each setup started once with a fresh chat, prompt caching, seed 42 and a limit of 16,384 output tokens per reply. We used the [model’s sampling settings](../SAMPLING.md). The model saw its earlier visible answers. Reasoning counted toward the time but stayed out of subsequent messages.

Each reply replaced the entire function. The first prompt requested plain Python without imports, side effects or input mutation. The model had no tools, Openbot source or reference solution.

After each reply an isolated runner received the function and JSON arguments through standard input. It had a separate identity, no network, no home directory and no writable project. The grader kept the expected values outside the runner and checked exact order and input mutation. The host never ran the reply as a shell command.

If the final function failed, the grader could show one example and try once more. That extra turn would appear in **Extra fix**, outside the total. No run needed it. We retained counts, timings, failure indexes and digests.

</details>

## Independent Openbot sessions

How long does one model call take while an agent works on a larger feature? Inkling had the shortest median call. Among calls that generated 256 to 768 tokens, Qwen4 on Radiance had the shortest median at 3.18 seconds.

These [Openbot](README.md) calls include reasoning and exclude automatic summaries. One call may be just a request to read a file. A complete answer can take many calls.

| Model | Calls | Median tokens | Median s | First edit s | Calls in range | Median s in range |
|---|---:|---:|---:|---:|---:|---:|
| Glimmer | 257 | 117 | 2.60 | 174.1 | 42 | 5.88 |
| Qwen4 on Radiance | 446 | 194.5 | 2.02 | 198.8 | 138 | 3.18 |
| Qwen4 on Vulkan | 415 | 277 | 3.35 | 222.4 | 146 | 4.94 |
| Inkling | 1,270 | 108 | 1.27 | 322.4 | 172 | 4.39 |
