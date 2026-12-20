# Qwen4-35B-A3B: llama.cpp Vulkan + GSQ-RCO IQ3_XXS

This setup runs Qwen4 GSQ-RCO IQ3_XXS on llama.cpp Vulkan (`b13521`). It is our baseline for comparing [Radiance](radiance-iq4r-v4.md) and our tested Vulkan setup for short coding repairs with two-token MTP.

## Results

- Full Openbot (`qwen-long`, 307,200 tokens, Q4_0 KV, no MTP, high effort): 70/100 score, 46m 10s, 81.0 wall tokens/s, 100.8 decode tokens/s, 224,482 output tokens, 172.0 Wh GPU energy, 24/30 closed-phone tests (missed owner phone suppression). See [openbot-eval/README.md](../../openbot-eval/README.md).
- Short repo repairs (65,536 tokens, Q8_0 KV, two-token MTP):
  - High effort (`qwen-high-r1`, T=1): 58.38 s, 7,344 output tokens, 145.7 decode tokens/s, 3.46 Wh.
  - Low effort (`qwen-code-r1`, T=0): 72.44 s, 10,046 output tokens, 157.5 decode tokens/s, 4.42 Wh.
  - Low effort without MTP (`qwen-r1`, T=0): 89.55 s, 9,207 output tokens, 113.3 decode tokens/s, 5.69 Wh.
  - Earlier thinking-off control (`qwen-direct-r1`, T=0.7): 27.63 s, 2,598 output tokens, 1.02 Wh (excluded from coding recommendations; passed 4/8 on first chat turn).
- Three-turn chat (`DIALOGUE.md`): 22.57 s at high effort with MTP (8/8, 18/18, 30/30).
- Fixed `llama-bench` (512 PP / 128 TG, FP16 KV): 2,280.29 PP / 113.62 TG (13,802 MiB peak VRAM).
- Long-context tool session (`qw-300`, Q4_0 KV): passed at 250,272 input tokens, missed at 300,278 tokens.
- Short Python suite (1,792-token cap): 2/4 tasks in 44.53 s (`code-qw`) and 35.67 s (`code-qw-mtp2`).
