# Muse Glimmer 1.5 30B: Meta INT4 and KLDQ

## Meta INT4 Q4_K

- `llama-bench` (FP16 KV): Vulkan `ub=256` (`g4-vk`) 1,142.66 PP / 37.04 TG, `ub=512` (`g4-vk-b512`) 1,264.30 PP / 36.94 TG, ROCm (`g4-hip`) 1,344.48 PP / 34.23 TG, Inkweave (`g4-weave`) 1,103.64 PP / 36.31 TG.
- Short Python suite (`code-g4`, 1,792-token cap): 4/4 tasks in 73.55 s (6.12 Wh).
- Short repo repairs (`everyday-r1`, 65K, low effort): 64.75 s (5.12 Wh).
- Long-context tool session (`g4-320`, 327K): passed at 120,752 tokens, failed at 250,756 and 300,750 tokens.

## KLDQ v4 (Q3_K_M and IQ3_S)

- `llama-bench` (Vulkan, FP16 KV): `k3-vk` hit 1,136.13 PP / 40.09 TG (12,812 MiB), and `ki-vk` hit 1,164.53 PP / 43.24 TG (11,709 MiB).
- Short Python suite (`code-ki`): 3/4 tasks in 77.37 s.
- Long-context tool session (`ki-512`, IQ3_S, 524K): passed at 120,752 tokens, failed from 250K through 500,754 tokens (31.7 decode tokens/s).
- Read-only lookup control (`ki-lookup`, external dictionary): passed all five corpus sizes up to 499,996 tokens (1,013 max input tokens, 7.25 s).
