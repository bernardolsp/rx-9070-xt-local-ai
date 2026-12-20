# Inkling 2 Mini: llama.cpp, Inkweave, and tqllm

- `llama-bench` (UD-Q3_K_XL, 512 PP / 128 TG, FP16 KV):
  - Vulkan (`ink-vk`): 1,319.58 PP / 65.58 TG (13,281 MiB).
  - ROCm (`ink-hip`): 1,399.47 PP / 70.54 TG (13,720 MiB).
  - Inkweave legacy (`ink-weave`): 1,502.79 PP / 60.84 TG (13,275 MiB).
- Short repo repairs (ROCm, 65K): `inkling-r1` (`low`) took 45.58 s (2.98 Wh), and `inkling-high-r1` (`high`) took 141.12 s (9.33 Wh).
- Short Python suite (ROCm, 1,792-token cap): 2/4 tasks in 78.84 s.
- 307K sweep (`GSQ IQ3_S`, microbatch 512): Vulkan hit 1,506 PP / 69.70 TG (14,036 MiB), and ROCm hit 1,651 PP / 63.64 TG (15,597 MiB).
- RustingStrata (`ink-rust`): 1,111.3 PP / 70.3 TG mean.
- `tqllm` 3.5.0 Vulkan (UD-Q4_K_XL): 6.29 PP / 30.41 TG mean.
