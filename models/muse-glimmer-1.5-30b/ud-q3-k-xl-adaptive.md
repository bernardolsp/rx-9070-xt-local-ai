# Muse Glimmer 1.5 30B: UD-Q3_K_XL + adaptive DFlash-2

- Full Openbot (`glimmer-long`, 307K, Q4_0 KV, high effort): 64.5/100 score, 16m 12s (972.1 s), 45.9 wall tokens/s, 76.9 decode tokens/s, 44,578 output tokens, 67.36 Wh GPU energy, 16,232 MiB peak VRAM. Passed 30/30 closed-phone tests, but owner desktop and server disagreed.
- Short repo repairs (65K, Q8_0 KV, low effort, T=0):
  - Adaptive DF2 (`code-long-r1`): 36.17 s, 84.8 decode tokens/s, 2.59 Wh.
  - Fixed 15 DF2 (`code-fixed-r1`): 43.35 s, 3.27 Wh.
  - No draft (`code-base-r1`): 69.69 s, 5.63 Wh.
  - High effort with adaptive DF2 (`glimmer-high-r1`): 98.94 s, 7.81 Wh.
- Matched 8K Python suite (4 functions, 1,792-token cap): adaptive 33.2 s and 33.4 s (4/4); fixed 15 took 40.6 s (3/4); no draft took 66.11 s (3/4).
- Three-turn chat (`DIALOGUE.md`): 13.72 s (`low`), 98.02 s (`high`), both passed all stages.
- `llama-bench` (FP16 KV): Vulkan (`g3-vk`) 1,093.46 PP / 39.51 TG, and ROCm (`g3-hip`) 1,328.82 PP / 34.65 TG.
