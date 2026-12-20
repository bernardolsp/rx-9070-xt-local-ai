# Two small bugs and 40 tests

[All 20 setups](../BENCHMARKS.md#oh-my-pi-repository-tasks) · [Speed experiments](SPEED.md)

We gave each agent a fresh copy of two broken Python projects. One allocates invoice credits. The other decides who boards a shuttle. The agent could read files, make edits and run tests.

**Qwen4 on Vulkan with thinking off finished both fixes in 27.63 seconds.** High effort on the same setup took 58.38 seconds. [Compare the reasoning settings](../GUIDE.md#why-we-sometimes-turn-thinking-off). Inkling on Nib at low effort took 30.08 seconds. Both passed all 40 tests. The [full comparison](../BENCHMARKS.md#oh-my-pi-repository-tasks) includes Glimmer, Qwen4 and the other controls.

## Why passing every test can still earn 1/2

A repair counts when the agent changes only the requested source, runs the tests, passes all visible and hidden cases, and exits cleanly.

Cascade’s shuttle fix passed all 16 hidden tests and all three visible ones. The agent kept calling tools until the relay stopped it at 14 requests. Only the invoice fix met all four conditions.

## Selected runs

Read **Wall s** for total seconds on both jobs, including prompts and tools. It excludes startup and grading. **Prefill** is time spent reading new input. **Decode** is time spent generating the output. **Agent t/s** spreads those output tokens over the entire job.

The names below match the benchmark records. `nib` and `inkling` are two ways of running Inkling. `nemo` and `maya` are Mistral setups. The invoice grader has 18 hidden cases and the shuttle grader has 16. Each project also has three visible tests.

| Profile | Calls | New input | Prefill s | Output | Decode s | Decode t/s | Agent t/s | Wall s | Hidden / 34 | Visible / 6 | Repairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| inkling-high-r1 | 14 | 7121 | 10.37 | 7987 | 128.86 | 61.98 | 56.6 | 141.12 | 34 | 6 | 2/2 |
| nib-high-1 | 13 | 17026 | 4.6 | 8250 | 60.61 | 136.11 | 122.89 | 67.13 | 34 | 6 | 2/2 |
| nemo-high-2 | 10 | 6952 | 24.82 | 7292 | 156.23 | 46.68 | 39.81 | 183.16 | 34 | 6 | 2/2 |
| nemo-long-high-1 | 13 | 11239 | 32.41 | 12870 | 385.27 | 33.4 | 30.63 | 420.17 | 34 | 6 | 2/2 |
| cascade-1 | 22 | 18231 | 51.61 | 26674 | 317.89 | 83.91 | 71.66 | 372.22 | 34 | 6 | 1/2 |
| maya-stage65-r2 | 12 | 9090 | 10.95 | 5565 | 107.74 | 51.65 | 46.12 | 120.66 | 34 | 6 | 2/2 |
| nib-low-1 | 9 | 11866 | 3.2 | 3453 | 25.29 | 136.54 | 114.78 | 30.08 | 34 | 6 | 2/2 |
| nib-none-1 | 11 | 14367 | 3.85 | 4135 | 29.67 | 139.39 | 117.02 | 35.34 | 34 | 6 | 2/2 |
