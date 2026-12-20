# NemoChonk Nano 95B-A7B Preview

NemoChonk Nano 95B ran on 16 GB VRAM and 32 GB RAM with help from host RAM and NVMe storage, but it fell below our 30 tokens/s screening floor on Openbot.

- [Strata Compact HIP](strata-compact.md)
- [Maya-S IQ2_M (staged HIP)](maya-s-iq2-m.md)
- [llama.cpp GGUF](llamacpp-gguf.md)

| Quant / Engine | Best use | Openbot | Repairs (pair) | Decode t/s |
|---|---|---|---:|---:|
| [Maya-S IQ2_M / staged HIP](maya-s-iq2-m.md) | Short 65K repairs | — | 120.66 s (`high`) | 51.7 |
| [Compact pack / Strata HIP](strata-compact.md) | Short 65K / 307K | stopped (13.6 t/s) | 134.28 s (`low`) / 183.16 s (`high`) | 45.0 / 46.7 |
| [UD-IQ2_XXS / llama.cpp](llamacpp-gguf.md) | Small GGUF split | — | — | 36.6 to 37.9 |
