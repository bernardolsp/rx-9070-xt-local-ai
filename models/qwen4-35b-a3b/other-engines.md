# Qwen4-35B-A3B: other engines and drafters

- llama.cpp ROCm (`qw-hip`, FP16 KV, `llama-bench`): 2,388.77 PP / 70.29 TG (14,336 MiB peak VRAM). Faster prefill than Vulkan (2,280.29), slower decode (70.29 vs 113.62).
- RustingStrata Vulkan (`qw-rust`, 512 PP / 128 TG): 1,968.1 PP / 118.7 TG mean across three paired runs.
- Server decode drafting (8K, greedy): built-in MTP2 (`qw-mtp2`) hit 135.8 code / 105.4 prose / 159.8 count tokens/s, while standalone DFlash2 (`qw-d7`) hit 33.6 code / 67.4 prose / 241.7 count tokens/s.
