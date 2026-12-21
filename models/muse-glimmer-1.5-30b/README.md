# Muse Glimmer 1.5 30B

Glimmer 1.5 30B with uniform Q4_0 finished Openbot fastest (16m 12s). The [split-cache run](../split-kv.md) scored 6 points higher but took 95 seconds longer. Both missed the full two-person scenario and the same two long-context lookups.

- [Dynamic EXL3 at 256K (`EXL3-KFC-3.35bpw`, `mrv777` Abliterated `3.50bpw-KV8`, `Honkware 3.0bpw`)](exl3-256k.md)
- [Radiance IQ4R Turbo, Packed Vulkan Q4, vision, and workday comparison](radiance-iq4r.md)
- [UD-Q3_K_XL with adaptive DFlash-2 (local llama.cpp Vulkan)](ud-q3-k-xl-adaptive.md)
- [Meta INT4 and KLDQ IQ3_S / Q3_K_M](meta-int4-and-kldq.md)
- [Hosted Glimmer via Stencil](stencil-hosted.md)

| Quant / Engine | Best use | Openbot score | Wall t/s | Decode t/s | Repairs (pair) |
|---|---|---:|---:|---:|---:|
| [Dynamic EXL3-KFC `3.35bpw` / ExLlamaV3 RDNA4](exl3-256k.md) | **256K coding (`100/100` `infra-code`, `4/4` exact 120K+245K)** | — | — | **126.8–154.4** (269 pk) | — |
| [Dynamic Abliterated `3.50bpw-KV8` / ExLlamaV3 RDNA4](exl3-256k.md) | **256K abliterated (`8/8` workday, `99/100`, `0/6` refusals)** | — | — | **134.5–152.8** (292 pk) | — |
| [IQ4R Turbo / Radiance HIP](radiance-iq4r.md) | **Fastest 65K interactive coding (8/8 workday in 83.8–85.2 s)** | — | — | **210.7–242.8** (435.5 @ 60K) | **23.05 s** (`low`, pre-Turbo) |
| [Packed Q4 + F16 KV / local Vulkan](radiance-iq4r.md) | 65K F16 KV, 131K wide, GTT vision | — | — | 123.8–188.4 | 24.83 s (`low`) / 20.43 s (`tree`) |
| [UD-Q3_K_XL + adaptive DF2 / local Vulkan](ud-q3-k-xl-adaptive.md) | Fast first patch, tight output cap | 64.5/100 | 45.9 | 76.9 | 36.17 s (`low`) / 98.94 s (`high`) |
| [UD-Q3_K_XL + adaptive DF2 / split KV](../split-kv.md) | Experimental 131K profile | 70.5/100 | 46.5 | 77.2 | 39.73 s (`low`) / 72.95 s (`high`) |
| [UD-Q4_K_XL + adaptive DF2 / local Vulkan](ud-q3-k-xl-adaptive.md) | Higher-quality 16 GB tier, tight fit | — | — | — | 54.3 s for the 8K suite (141/144) |
| [Meta INT4 Q4_K / llama.cpp Vulkan](meta-int4-and-kldq.md) | 65K baseline | — | — | 37.04 (bench) | 64.75 s |
| [KLDQ IQ3_S / llama.cpp Vulkan](meta-int4-and-kldq.md) | Lookup tool control | — | — | 43.24 (bench) | — |
| [Hosted (undisclosed) / Stencil](stencil-hosted.md) | Openbot comparison | 61.0/100 | 40.8 | — | — |
