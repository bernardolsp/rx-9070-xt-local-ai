# Qwen4-35B-A3B: Strata HIP

We tested Niko1221 Strata v0.2.35 (engine 0.1.85) on Linux HIP (`gfx1201`) with GSQ-RCO IQ3_XXS weights, INT8 KV cache, and two-token speculation.

## Long-context results

| Input tokens | Capacity | Prefill chunk | First token | Prompt t/s | Decode t/s | Exact labels |
|---:|---:|---:|---:|---:|---:|---:|
| 36,863 | 65,536 | 7,168 | 11.45 s | 3,325.27 | 105.18 | pass |
| 36,863 | 65,536 | 4,096 | — | 2,805.28 | 74.95 | fail |
| 36,863 (KV streamed) | 65,536 | 1,024 | — | 1,434.89 | 76.92 | fail |
| 300,078 | 307,200 | 7,168 | 105.53 s | — | — | 0/3 |
| 400,090 | 458,752 | 7,168 | 140.97 s | — | — | 0/3 |
| 500,080 | 524,288 | 7,168 | 180.52 s | 2,776.00 | 52.57 | 2/3 |

At 300K and 400K, [Radiance](radiance-iq4r-v4.md) was more than twice as fast to first token and returned real labels instead of empty arrays. At 36K, raising prefill chunk from 1,024 to 7,168 lifted prompt throughput from 1,683 to 3,325 t/s (TTFT `22.23 → 11.45 s`), whereas streaming KV beyond 32,768 tokens slowed decode from 81.51 to 76.92 t/s and raised TTFT to 26.03 s.
