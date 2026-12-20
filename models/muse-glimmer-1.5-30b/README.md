# Muse Glimmer 1.5 30B

Glimmer 1.5 30B finished the Openbot run fastest (16m 12s) and solved all four standalone Python functions within 1,792 tokens each. On Openbot, it scored 8 points below [Qwen4 on Radiance](../qwen4-35b-a3b/radiance-iq4r-v4.md).

- [UD-Q3_K_XL with adaptive DFlash-2 (local llama.cpp Vulkan)](ud-q3-k-xl-adaptive.md)
- [Meta INT4 and KLDQ IQ3_S / Q3_K_M](meta-int4-and-kldq.md)
- [Hosted Glimmer via Stencil](stencil-hosted.md)

| Quant / Engine | Best use | Openbot score | Wall t/s | Decode t/s | Repairs (pair) |
|---|---|---:|---:|---:|---:|
| [UD-Q3_K_XL + adaptive DF2 / local Vulkan](ud-q3-k-xl-adaptive.md) | Fast first patch, tight output cap | 64.5/100 | 45.9 | 76.9 | 36.17 s (`low`) / 98.94 s (`high`) |
| [UD-Q4_K_XL + adaptive DF2 / local Vulkan](ud-q3-k-xl-adaptive.md) | Higher-quality 16 GB tier, tight fit | — | — | — | 54.3 s for the 8K suite (141/144) |
| [Meta INT4 Q4_K / llama.cpp Vulkan](meta-int4-and-kldq.md) | 65K baseline | — | — | 37.04 (bench) | 64.75 s |
| [KLDQ IQ3_S / llama.cpp Vulkan](meta-int4-and-kldq.md) | Lookup tool control | — | — | 43.24 (bench) | — |
| [Hosted (undisclosed) / Stencil](stencil-hosted.md) | Openbot comparison | 61.0/100 | 40.8 | — | — |
