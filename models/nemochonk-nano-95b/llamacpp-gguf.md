# NemoChonk Nano 95B: llama.cpp GGUF

- `llama-bench` (UD-IQ2_XXS, FP16 KV):
  - Vulkan 20 CPU expert layers (`nemo-moe20`): 167.54 PP / 37.48 TG (14,580 MiB).
  - Kith Vulkan patch (`nemo-kith`): 161.15 PP / 36.93 TG vs local repeat (`nemo-local-repeat`) 166.37 PP / 36.59 TG.
  - ROCm + Zen 4, 21 CPU expert layers (`nemo-hip-ud-zen21-64`): 225.86 PP / 37.94 TG vs plain ROCm 194.79 PP / 14.44 TG.
- Short Python suite (`code-nemo`, 1,792-token cap): 2/4 tasks in 146.76 s.
- Native GGUF Q2_K (`openbot-eval/SPEED.md`): after fixing a missing GPU dequantizer, 6-thread AVX2 plain reached 46.69 decode tokens/s and 10 threads reached 50.25 decode tokens/s, but 3,703-token prefill took 34.77 s (vs 5.93 s on Compact).
