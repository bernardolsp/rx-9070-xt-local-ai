# Nemotron Cascade 3 30B: llama.cpp Vulkan and ROCm

- `llama-bench` (10 CPU expert layers, FP16 KV): Vulkan (`cas-vk`) 427.56 PP / 96.97 TG (15,481 MiB), and ROCm (`cas-hip`) 933.25 PP / 65.02 TG (15,828 MiB).
- Short Python suite (`code-cas`, 1,792-token cap): 0/4 tasks in 81.55 s (all capped).
- Extended Python suite (`code-cas-long`, 16,384-token cap, publisher sampling): 2/4 tasks in 339.21 s.
- Short repo repairs (`cascade-1`, 65K, Vulkan): 372.22 s, 26,674 output tokens, 83.9 decode tokens/s, 71.7 agent tokens/s, 9.32 Wh. Credit finished cleanly in 8 calls; shuttle passed tests but stopped at the 14-call cap.
