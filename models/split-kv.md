# Split KV on a 16 GB Radeon RX 9070 XT

**Keep the existing defaults.** Both models fit a 307,200-token context. Neither found more labels on the first try or showed a consistent speedup over uniform Q4_0. Glimmer submitted a better Openbot patch in one trial, but still leaked alerts. Inkling never produced a patch.

## What changed

The [Reddit report](https://www.reddit.com/r/LocalLLaMA/comments/1ypfqdi/muse_glimmer_15_q4_kv_cache_is_basically_free/) and [llama.cpp PR 35154](https://github.com/ggml-org/llama.cpp/pull/35154) describe a way to choose two cache formats. Global attention keeps the whole prompt. Sliding-window attention keeps only recent tokens, so higher precision there costs less memory than raising precision everywhere.

We used the same patched llama.cpp b13521 Vulkan build and Unsloth UD-Q3_K_XL weights for each model's paired runs. We changed **both** global and sliding-window precision. This tests the recipe, not the effect of FP16 alone.

| Layout | Server arguments |
|---|---|
| Uniform control | `-ctk q4_0 -ctv q4_0` |
| Split | `-ctk iq4_nl -ctv iq4_nl --cache-type-k-swa f16 --cache-type-v-swa f16` |

One slot, Flash Attention on, batch 1,024, all layers assigned to Vulkan. Glimmer used microbatch 128 and adaptive DFlash-2 up to 15 tokens. Inkling used microbatch 256 without drafting. We disabled context shifting for retrieval.

## Did recall or speed improve?

We grew the same cached prefix through 8K, 32K, 64K, 120K, 250K and 300K tokens. Each tool call had to return three exact labels in order, near 6%, 51% and 94% of the input. We asked for a receipt and then queried the labels in reverse order. All four runs passed every receipt, even when a label was wrong.

| Model and layout | Exact first calls | Exact reversed calls | New prompt t/s | Decode t/s | First calls, total s | Decode at 300K t/s |
|---|---:|---:|---:|---:|---:|---:|
| Glimmer Q4_0 | 4/6 | 4/6 | 514.4 | 62.42 | 599.4 | 50.1 |
| Glimmer split | 4/6 | 5/6 | 493.9 | 62.95 | 623.4 | 45.4 |
| Inkling Q4_0 | 5/6 | 5/6 | 392.7 | 49.82 | 787.6 | 36.4 |
| Inkling split | 5/6 | 6/6 | 400.4 | 49.21 | 774.9 | 36.2 |

Rates use total tokens divided by total server time for each phase of the six first calls. The prompt rate excludes cached tokens. These are not cold loads. The [overview CSV](../results/overview.csv) includes all 18 requests per sweep, including receipts and reversed calls.

Glimmer missed the late label at 250K and 300K with both layouts. Split KV recovered the 300K answer in reverse order. Inkling missed the early label at 300K either way. The extra correct reverse query was at 32K. One sweep per layout cannot establish a reliable advantage. Use a lookup tool for exact IDs.

## Memory cost

| Model | Global KV MiB | Window KV MiB | Extra window MiB vs Q4_0 | Peak device MiB on split sweep |
|---|---:|---:|---:|---:|
| Glimmer | 1,096.88 | 87.75 | 63.07 | 16,291 |
| Inkling | 2,700 | 200 | 143.75 | 16,296 |

Glimmer has 13 global and 39 window layers, plus 45 MiB of draft KV. Inkling loops through 24 layers twice, so it needs 8 global and 40 window cache slots. Counting only the physical layers halves its estimated cost. Peak device usage left about 13 and 8 MiB free respectively. GPU-accessible system memory also peaked at 538 and 1,900 MiB. GPU layer placement does not imply everything stayed in VRAM.

## Coding results

Both passed arithmetic, Python, short retrieval and tool qualification. Without drafting, three repetitions of 512 prompt and 128 generated tokens averaged 39.25 decode t/s on Glimmer and 66.28 on Inkling. The benchmark build also carried the window settings into its separate argument parser.

| Split model | Python cases at 65,536 | Python decode t/s | Two repairs, low effort | Two repairs, high effort |
|---|---:|---:|---:|---:|
| Glimmer | 109/144 | 89.91 | 39.73 s | 72.95 s |
| Inkling | 73/144 | 65.98 | 60.41 s | 156.35 s |

Each Python task had a 1,792-token limit. Glimmer's scheduling answer raised a name error on 35 cases. Earlier uniform Q4_0 scored 144/144 at 88.72 t/s and Q8_0 scored 109/144 at 90.17 t/s. Inkling hit the limit twice. Both models passed all 34 hidden and 6 visible [repair checks](../BENCHMARKS.md#oh-my-pi-repository-tasks) at both efforts. Glimmer used 131,072 context for repairs and Inkling used 307,200.

For [Openbot](../openbot-eval/README.md), both used 307,200 tokens. Glimmer scored 70.5/100 instead of 64.5, but took 17m 47s instead of 16m 12s and used 76.21 instead of 67.36 GPU Wh. Six of seven project checks passed. The owner round trip passed on fresh reads with a matching signed-in account, not with a signed-out fallback identity. A single different submission does not establish a cache effect.

We stopped Inkling after 44m 39s with an empty patch. Its last 100 tool calls repeated two reads 67 and 33 times. It generated 95,347 tokens at 45.4 decode and 35.6 wall t/s, using 193.27 GPU Wh. This attempt is unscored. The completed Inkling result came from Nib with different weights, drafting and cache settings.
