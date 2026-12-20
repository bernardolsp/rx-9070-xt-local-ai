# Qwen4-35B-A3B

Qwen4-35B-A3B is our preferred model on this RX 9070 XT (16 GB VRAM, 32 GB RAM).

- Long autonomous coding and long prompts: [Radiance 2.11.0 with IQ4R-V4 and DFlash2](radiance-iq4r-v4.md).
- Short coding baseline: [llama.cpp Vulkan with GSQ-RCO IQ3_XXS](vulkan-gsq-iq3-xxs.md).
- Long-context baseline: [Strata HIP](strata-hip.md).
- Secondary runs: [other engines](other-engines.md) (ROCm, RustingStrata, standalone DFlash2).

## Summary across quantizations and engines

| Quant / Engine | Best use | Openbot score | Wall t/s | Decode t/s | Cold 400K TTFT |
|---|---|---:|---:|---:|---:|
| [IQ4R-V4 + DFlash2 / Radiance 2.11.0 HIP](radiance-iq4r-v4.md) | Long coding, long prompts | 72.5/100 | 103.0 | 157.8 | 67.24 s |
| [GSQ-RCO IQ3_XXS / llama.cpp Vulkan](vulkan-gsq-iq3-xxs.md) | Short coding with MTP2 | 70.0/100 | 81.0 | 100.8 | — |
| [GSQ-RCO IQ3_XXS / Strata HIP](strata-hip.md) | Long-context comparison | — | — | 105.18 (36K) | 140.97 s |
| [GSQ-RCO IQ3_XXS / llama.cpp ROCm](other-engines.md) | Prefill check | — | — | 70.29 (bench) | — |
