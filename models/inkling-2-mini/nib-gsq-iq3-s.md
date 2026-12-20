# Inkling 2 Mini: Nib HIP + GSQ IQ3_S DFlash2

Nib runs `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` (IQ3_S) on Linux HIP with dense attention, FP8 prefill, Q4_0 KV cache, DFlash 2 (threshold 0.8), and a prefix snapshot.

## Full Openbot result (`inkling-2`)

- Score: 72.5/100 (tied #1 with Qwen4 on Radiance).
- Wall time: 62m 16s (3,735.6 s) across 1,273 requests and 3 summaries (13m 51s).
- Speed: 73.1 wall tokens/s, 91.6 decode tokens/s, 76.8% draft acceptance.
- Output: 273,009 tokens.
- Energy and memory: 296.34 Wh GPU energy, 14,860 MiB peak VRAM.
- Checks: 30/30 closed-phone tests and owner desktop round trip passed. Previews and client alerts failed.

## Short repo repairs and chat

| Run | Effort | Three text turns | Two repairs | Agent t/s | Output on repairs | GPU Wh |
|---|---|---:|---:|---:|---:|---:|
| `nib-low-1` | `low` | 30.10 s | 30.08 s | 114.8 | 3,453 | 2.35 |
| `nib-high-1` | `high` | 59.71 s | 67.13 s | 122.9 | 8,250 | 5.38 |
| `nib-none-1` | `none` (control) | 4.63 s | 35.34 s | 117.0 | 4,135 | 2.75 |

Compared to [Qwen4 on Radiance](../qwen4-35b-a3b/radiance-iq4r-v4.md), Inkling on Nib uses less VRAM (14,860 vs 15,967 MiB) and runs small tool fixes fast at `low` effort. On Openbot, Qwen4 on Radiance matched its score in 38% of the time and 30% of the energy.
