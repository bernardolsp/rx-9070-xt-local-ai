# Two repository repairs

[Interpretation](SPEED.md) · [Notebook](../BENCHMARKS.md)

Each pair uses fresh copies of the same two repositories. Wall time includes the agent, prompts and tools. It excludes startup and grading. A repair needs a clean agent exit, scoped edits, a test invocation and all visible and hidden tests passing.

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

Cascade's shuttle edit passed all 16 hidden and three visible tests. The agent was still calling tools when the relay stopped it at 14 requests. Only the credit repair met the clean-exit rule. The [full comparison](../BENCHMARKS.md#oh-my-pi-repository-tasks) includes the lower-effort and direct-answer controls.
