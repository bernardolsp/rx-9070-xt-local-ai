# Models tested on the RX 9070 XT

This folder groups results by model first, then by quantization and inference engine. For a quick summary aimed at agents, read [TLDR.md](../TLDR.md). For full raw tables, read [BENCHMARKS.md](../BENCHMARKS.md).

## Global ranking

We prefer **[Muse Glimmer 1.5 30B IQ4R Turbo on Radiance](muse-glimmer-1.5-30b/radiance-iq4r.md)** for focused coding within 65,536 tokens (8/8 interactive workday requests in 85.17 s at 210.65 decode t/s, 435.5 t/s at 60K) and **[Qwen4-35B-A3B on Radiance](qwen4-35b-a3b/radiance-iq4r-v4.md)** for long autonomous coding (up to 307K) and long prompts. On the full Openbot task, Qwen4 on Radiance tied Inkling 2 Mini on Nib for the highest score (72.5/100) while finishing in 23m 42s instead of 62m 16s and using 87.55 Wh instead of 296.34 Wh.

| Model | Best engine + quant | Openbot score | Wall t/s | Best thinking repair pair | Long-context note |
|---|---|---:|---:|---:|---|
| [Qwen4-35B-A3B](qwen4-35b-a3b/README.md) | Radiance 2.11.0 + IQ4R-V4 DFlash2 | 72.5/100 | 103.0 | 58.38 s (`qwen-high-r1`, Vulkan) | 3/3 at 300K, 2/3 at 400K (67.24 s wait) |
| [Inkling 2 Mini](inkling-2-mini/README.md) | Nib HIP + GSQ IQ3_S DFlash2 | 72.5/100 | 73.1 | 30.08 s (`nib-low-1`) | 307K allocated; no cold 300K lookup test |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b/README.md) | [Radiance IQ4R Turbo](muse-glimmer-1.5-30b/radiance-iq4r.md) (65K) / Vulkan (131K) | [70.5/100 split](split-kv.md), 64.5 uniform | 46.5 / 45.9 | **23.05 s** (`iq4r`) / **85.2 s** 8-req workday | 435.5 t/s @ 60K; missed labels at 250K–300K |
| [NemoChonk Nano 95B](nemochonk-nano-95b/README.md) | [ExLlamaV3 RDNA4 `SC2.60bpw`](nemochonk-nano-95b/exllamav3-rdna4.md) (128K–256K) | **76.5 / 100 (#1)** | 110.9 (64.4 wall) | **144/144 coding (61.7 s)** · **100/100 infra-code** | **27m 53s Openbot, 2,321 t/s prefill, 30/30 push** |
| [Nemotron Cascade 3 30B](nemotron-cascade-3-30b/README.md) | llama.cpp Vulkan + Q4_0 experts / Q8_0 | not run on Openbot | — | 372.22 s (1/2 clean) | Hit 14-call cap on shuttle |

## Folder map

- [qwen4-35b-a3b/](qwen4-35b-a3b/README.md): [Radiance IQ4R-V4](qwen4-35b-a3b/radiance-iq4r-v4.md), [llama.cpp Vulkan GSQ IQ3_XXS](qwen4-35b-a3b/vulkan-gsq-iq3-xxs.md), [Strata HIP](qwen4-35b-a3b/strata-hip.md), and [other engines](qwen4-35b-a3b/other-engines.md).
- [inkling-2-mini/](inkling-2-mini/README.md): [Nib HIP GSQ IQ3_S](inkling-2-mini/nib-gsq-iq3-s.md) and [llama.cpp, Inkweave, and tqllm](inkling-2-mini/llamacpp-and-others.md).
- [muse-glimmer-1.5-30b/](muse-glimmer-1.5-30b/README.md): [Radiance IQ4R Turbo and Packed Q4](muse-glimmer-1.5-30b/radiance-iq4r.md), [UD-Q3_K_XL adaptive DFlash-2](muse-glimmer-1.5-30b/ud-q3-k-xl-adaptive.md), [Meta INT4 and KLDQ](muse-glimmer-1.5-30b/meta-int4-and-kldq.md), and [Stencil hosted](muse-glimmer-1.5-30b/stencil-hosted.md).
- [nemochonk-nano-95b/](nemochonk-nano-95b/README.md): [ExLlamaV3 RDNA4 (`SC2.60bpw`)](nemochonk-nano-95b/exllamav3-rdna4.md), [Strata Compact HIP](nemochonk-nano-95b/strata-compact.md), [Maya-S IQ2_M](nemochonk-nano-95b/maya-s-iq2-m.md), and [llama.cpp GGUF](nemochonk-nano-95b/llamacpp-gguf.md).
- [nemotron-cascade-3-30b/](nemotron-cascade-3-30b/README.md): [llama.cpp Vulkan and ROCm](nemotron-cascade-3-30b/llamacpp.md).
- [Cross-model Coding + Infra/SRE benchmark (`infra-code-v1`)](infra-code-bench.md): 9-arm head-to-head across Glimmer Turbo, Qwen4 Radiance, and NemoChonk EXL3 (`low` vs `high` effort and `4K` vs `16K` caps).
