# Inkling 2 Mini

Inkling 2 Mini tied [Qwen4 on Radiance](../qwen4-35b-a3b/radiance-iq4r-v4.md) on Openbot (72.5/100) and finished two small tool-using repairs fastest among thinking runs (30.08 s at low effort).

- [Nib HIP + GSQ IQ3_S DFlash2](nib-gsq-iq3-s.md)
- [llama.cpp, Inkweave, and tqllm](llamacpp-and-others.md)

| Quant / Engine | Best use | Openbot score | Wall t/s | Decode t/s | Repairs (pair) |
|---|---|---:|---:|---:|---:|
| [GSQ IQ3_S + DFlash2 / Nib HIP](nib-gsq-iq3-s.md) | Small tool fixes, Openbot runner-up | 72.5/100 | 73.1 | 91.6 | 30.08 s (`low`) / 67.13 s (`high`) |
| [UD-Q3_K_XL / llama.cpp ROCm](llamacpp-and-others.md) | 65K GGUF baseline | — | — | 70.54 (bench) | 45.58 s (`low`) / 141.12 s (`high`) |
| [UD-Q3_K_XL / llama.cpp Vulkan](llamacpp-and-others.md) | 307K GGUF baseline | — | — | 65.58 (bench) | — |
| [UD-Q3_K_XL / Vulkan split KV](../split-kv.md) | Experimental 307K profile | Stopped, no patch | 35.6 | 45.4 | 60.41 s (`low`) / 156.35 s (`high`) |
