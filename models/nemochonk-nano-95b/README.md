# NemoChonk Nano 95B-A7B Preview

With **[ExLlamaV3 RDNA4 (`SC2.60bpw`)](exllamav3-rdna4.md)**, NemoChonk Nano 95B now runs fast on 16 GB VRAM + 32 GB RAM — hitting **93.7–139.6 tok/s solo decode (106.7–127.9 tok/s sustained)** and **2,321 tok/s 39K prefill** with zero swap growth, passing **144/144** Python coding cases in `61.7 s` and scoring **`100/100`** on our [Coding + Infra/SRE benchmark](../infra-code-bench.md). Earlier Strata and Maya runs fell below our 30 t/s floor on long Openbot tasks.

- **[ExLlamaV3 RDNA4 (`SC2.60bpw`, recommended)](exllamav3-rdna4.md)**
- [Strata Compact HIP](strata-compact.md)
- [Maya-S IQ2_M (staged HIP)](maya-s-iq2-m.md)
- [llama.cpp GGUF](llamacpp-gguf.md)

| Quant / Engine | Best use | Context | Prefill t/s | Decode t/s | Notes |
|---|---|---:|---:|---:|---|
| **[EXL3 `SC2.60bpw` / ExLlamaV3 RDNA4](exllamav3-rdna4.md)** | **128K–256K coding & infra** | **128K / 256K** | **2,321 / 1,872** | **106.7–127.9 (`139.6` peak)** | **`144/144` coding, `100/100` infra-code, 0 swap** |
| [Maya-S IQ2_M / staged HIP](maya-s-iq2-m.md) | Short 65K repairs | 65K | staged | 51.7 | 120.66 s repairs (`high`) |
| [Compact pack / Strata HIP](strata-compact.md) | 307K fallback | 65K / 307K | 513 | 45.0 / 46.7 | Openbot stopped (13.6 t/s) |
| [UD-IQ2_XXS / llama.cpp](llamacpp-gguf.md) | Small GGUF split | 65K | 168–226 | 36.6 to 37.9 | 20–21 CPU expert layers |
