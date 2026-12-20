# Inkling and Mistral on the RX 9070 XT

[Openbot trial](README.md) · [Benchmark tables](../BENCHMARKS.md)

## Full Openbot run

The Inkling retry finished at **73.1 agent t/s**, between Glimmer at 45.9 and Qwen4 at 81.0. The independent review gave it 72.5/100. It passed all 30 server delivery checks and the owner desktop round trip. Client alerts and preview visibility still failed the full scenario.

Inkling generated 273,009 tokens over 62m 16s. The first edit came after 322 s. Across 1,273 requests Nib spent 531 s on 1,303,324 uncached inputs and 2,982 s on generation. Draft acceptance was 76.8%. Peak VRAM reached 14,860 MiB. The board used 296 Wh. Neither the score nor elapsed time includes the earlier interrupted run.

The gateway fix let OMP complete all three handoffs. They consumed 39,746 tokens and 13m 51s, 22% of the run. An experimental gateway reused a 224,125-token synthetic prefix on a text-only follow-up. The complete answer took 0.737 s. Real handoffs also need thousands of generated tokens and can change the history. The experiment remains off in the launcher.

## Interactive turns

The [three-round comparison](DIALOGUE.md) gives each model its prior visible answer and changes a requirement on every turn. The same page reports autonomous request medians. Inkling's median Openbot request was the shortest at 1.27 s but it made 1,270 calls outside handoffs. A fast tool request does not establish a short wait for a complete user-facing response.

Inkling with effort set to none took **4.63 s** across all three turns. Glimmer low took 13.72 s and Qwen4 direct 14.86 s. Qwen4 direct missed four initial hide cases and recovered after the rules message. Every other tested profile passed each stage. Among high-effort profiles Qwen4 with MTP led at 22.57 s, followed by Inkling at 59.71 s and Glimmer at 98.02 s. These are changing requirements on one small function. No hosted model participated.

## Two timed repairs

The [recomputed comparison](REPAIRS.md) includes calls, new input, prompt and generation time, visible tests and hidden tests for each pair, including Nemotron.

The agent fixed the invoice and shuttle repositories in clean sandboxes. Every credited pair passed 34 hidden tests and six visible tests, stayed within the requested files and ran its own tests. These tasks are much smaller than the [Openbot feature](README.md).

| High effort | Capacity | Output | Decode t/s | Agent t/s | Elapsed s | Repairs |
|---|---:|---:|---:|---:|---:|---:|
| Inkling ROCm | 65,536 | 7,987 | 62.0 | 56.6 | 141.12 | 2/2 |
| Inkling Nib | 307,200 | 8,250 | 136.1 | 122.9 | 67.13 | 2/2 |
| Mistral Compact | 65,536 | 7,292 | 46.7 | 39.8 | 183.16 | 2/2 |
| Mistral Maya-S | 65,536 | 5,565 | 51.7 | 46.1 | 120.66 | 2/2 |
| Mistral Compact long | 307,200 | 12,870 | 33.4 | 30.6 | 420.17 | 2/2 |

At high effort Inkling took 52% less time with Nib. Every one of the eleven follow-up prompts reused context. A different quantization, execution engine and context allocation contribute to the result. The earlier Openbot pilot's 16.4 agent t/s belongs to a different workload and should not be used as the denominator here.

At low effort the same Nib deployment finished both in **30.08 s**, another 55% less time. Zero effort took 35.34 s with tools. The fastest local Qwen direct pair took 27.63 s. See [the repair table](REPAIRS.md).

Mistral just cleared the floor on these small repairs. The larger allocation leaves fewer slots for experts, and the agent generated more text, including 10,131 reasoning tokens. Generation took 385.27 s versus 32.41 s for prompt processing. The 65K profile is faster on short jobs. Both new agent pairs and the second 307,200-token Compact replay pair ran during a rate-limited direct download of the Maya-S weights. All GPU workloads were serialized. Disk counters reflect the whole machine.

## How to read the numbers

- **Decode** counts generated tokens per second of generation. **Prefill** is the speed of processing new prompt tokens. A fast decoder can still spend most of its time reading a repository.
- **Request** divides generated tokens by elapsed request time, including prefill. **Agent** divides all generated tokens by the full run time, including tools and compaction. Both include model reasoning tokens. Model loading is excluded. The 30 t/s screening floor and 50 t/s target apply to the agent.
- Unless otherwise indicated, sampled runs use [the model presets](../SAMPLING.md), seed 42 and high effort. Inkling uses temperature 1, top P 1, top K 0, min P 0. [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) uses the same settings with min P 0.005. The separate fixed-length Inkling test is greedy. Output lengths, prompts and tokenizers vary between models. Compare matched rows within a test. Three short correct replies establish basic compatibility only.

## Inkling 2 Mini

The pilot achieved 16.4 agent t/s. Four expert layers ran on the CPU. The bundled CPU library left much of the Ryzen's vector hardware unused. A Zen 4 library doubled short decode with the original split. The strongest change was to fit the experts on the GPU using a different weight mix and a specialized engine. [Nib](https://github.com/Chromadera/nib/tree/55a8e29df50a8f65369b21e26e225f9126ada45b) needs a compatible GGUF. We verified GSQ IQ3_S and the DFlash 2 drafter.

| Fixed short prompts, 307,200 capacity | Weights | Input t/s | Decode t/s | Peak MiB |
|---|---|---:|---:|---:|
| ROCm, 4 CPU expert layers, microbatch 128 | UD | 621 | 26.79 | 16,087 |
| Same, Zen 4 CPU library | UD | 628 | 54.28 | 16,087 |
| Vulkan, all GPU experts, microbatch 256 | UD | 1,102 | 65.11 | 16,138 |
| ROCm, all GPU experts, microbatch 512 | GSQ | 1,651 | 63.64 | 15,597 |
| Vulkan, all GPU experts, microbatch 512 | GSQ | 1,506 | 69.70 | 14,036 |

The full sweep uses three identical input byte strings per workload and 384 total generated tokens. The Vulkan UD setup fell to 199 input t/s at microbatch 512. The 256 setting passed the streaming check at 47.0 request t/s but left only about 166 MiB of VRAM headroom. The alternate engine review explains the format and tool requirements.

### Nib with dense attention

The measurements use GSQ, dense attention, FP8 prefill and one text slot. The long profile uses CPU-mapped embeddings, Q4_0 KV and a 1,024-token microbatch. The telemetry patch exposes actual draft counts. The short sampled inputs total 10,991 tokens and test arithmetic, a typed tool request and Python slicing.

| Sampled screen | Output | Decode t/s | Request t/s | Accepted / offered | Checks |
|---|---:|---:|---:|---:|---:|
| Q8, 131K | 1,291 | 98.13 | 84.29 | — | 3/3 |
| Q4, 307K | 1,739 | 98.56 | 87.69 | — | 3/3 |
| Q4, 307K, DFlash 2 at 0.8 | 848 | 142.68 | 101.54 | 594/751 | 3/3 |

On the separate fixed-length 41K inputs, DFlash 2 lifted decode from 92.03 to 107.26 t/s. Prompt processing fell from 4,498 to 4,122 t/s. Changing the final question caused Nib to reread all 122,602 tokens across those three requests. That cut request speed from 12.20 to 11.51 t/s despite faster generation. Each long prompt repeated a source file five times. The three responses had identical hashes, including in llama.cpp. This workload measures throughput only. A 307,200-token allocation gives no guarantee of reliable recall.

The same streaming screen passed all three cases with 848 tokens in 8.41 seconds. [PR 30](https://github.com/Chromadera/nib/pull/30) reduced the kernel's shared memory allocation from 36,928 to 64 bytes per block and passed 14 GPU kernel suites. Without drafting, the modified engine reached 94.49 fixed and 100.23 sampled decode t/s. With drafting, it reached 107.53 and 142.93 respectively. That fraction of a percent with DFlash 2 is too small to justify a new default.

### Reusing a changed prefix

The local snapshot patch keeps the original live-history and prompt-end cache checks. If both miss, it can restore a matching target and drafter snapshot at the last suitable microbatch boundary. The extra snapshot is limited to a long cold prompt in the dense single-slot text configuration. It costs about 134 MiB of host memory at the tested settings. Normal short requests do not need it.

The controlled run saved 39,936 tokens in 54 ms. The next two questions each restored that prefix in about 8 ms. Across the three requests, uncached input fell from 122,602 to 42,730 tokens. Request speed rose from 11.51 to **27.18 t/s**. The follow-up pair took **3.01 s warm versus 22.24 s cold**, a 7.4× speedup. Cold and warm output hashes matched and the deliberately changed first token got zero reuse. DFlash 2 stayed active. All three high-effort checks passed at 143.0 decode and 101.74 request t/s. Full-history reuse still depends on how a client replays its chat.

Changing the question on a 12,541-token prompt reused 12,288 tokens. The second reply took **0.594 s** versus **3.194 s** cold. Both returned the right value in 77 generated tokens. The updated gateway also passed the explicit text-only JSON and streamed requests. It reproduced the same warm and cold answers in 0.596 s and 3.290 s.

We kept the draft threshold at 0.8. On the sampled checks, 0.6 and 0.75 passed all three, at 124.6 and 132.1 decode t/s. The 0.75 run reached 106.2 request t/s but needed 1,309 output tokens and 12.3 s for the same questions. The 0.8 setup finished in 8.3 s. 0.9 missed the Python question.

## Mistral NemoChonk Nano 95B-A7B Preview

These tests used 32 GB of dual-channel DDR5-6000 and 16 GB of VRAM.

### Native GGUF on HIP

Both pinned files passed disk checks. Both vocabularies matched 262,144 token IDs. Q2_K is 36.53 GB and the Q8 MTP head adds 3.53 GB. Both fit with a static expert split in the 8K tests.

**Discard the uncorrected measurements.** All four original paths failed all three checks, even the one reporting 39.38 decode t/s. A six-row chunk workaround raised an illegal memory access. A missing Q2_K GPU dequantizer affected prompt batches above six rows. The upstream unit code skipped the relevant shape. The fix passed a CPU reference check over 2,340,864 values and an explicit 16-row GPU test. The GPU suite notes identify the peer test excluded on this one-card machine. There is no full multi-GPU verdict.

| Corrected build, 8K capacity, six CPU threads | Decode t/s | Request t/s | Accepted / offered | Checks |
|---|---:|---:|---:|---:|
| Original sampler, plain | 18.12 | 11.69 | — | 3/3 |
| Original sampler, MTP | 13.48 | 9.00 | 152/243 | 3/3 |
| PR 10363, MTP | 12.91 | 9.38 | 169/276 | 3/3 |
| PR 10363 and AVX2, MTP | 35.26 | 27.72 | 198/301 | 3/3 |
| PR 10363 and AVX2, plain | 46.69 | 33.56 | — | 3/3 |

The AVX2 expert routine amortizes unpacking across up to eight tokens and matched the scalar result in 147,456 comparisons. Paired MTP rows isolate that change. The two plain rows also differ in sampler. The raw GGUF results include failures, prompt time, memory and load time. These are direct engine tests. We kept the working Compact service for everyday use.

**The longer tool request changed the ranking.** At 65,536 capacity with the exact same 3,703 input tokens, AVX2 GGUF took 34.77 seconds on prefill and Compact took 5.93. Compact was 5.9× faster at reading this input. Both requested the right row with the wrong color, green instead of red. Both scored 0/1. Verify tool arguments independently.

### CPU threads and the smaller IQ2_XXS

With the corrected Q2_K engine, we compared five thread counts using a 256-token cap on each of three questions. Five, six, eight and ten threads all passed. Eight reached 49.35 decode and 35.84 request t/s. Ten reached **50.25 decode and 36.02 request t/s**. At twelve threads, the Python answer hit the 256-token cap. The run passed two of three at 38.35 decode t/s. Outputs and lengths varied. Selection among eight and ten needs more repetitions. There were 181 MiB of system-wide swap writes in the ten-thread sample.

The separate 24.92 GiB Unsloth UD-IQ2_XXS file runs on llama.cpp. Using microbatch 64, 21 CPU expert layers and ROCm, the bundled CPU library reached 194.79 prompt and 14.44 decode t/s. The same split with Zen 4 reached **225.86 and 37.94**. Twenty CPU layers reached 226.83 and 36.00. These three-repeat synthetic benchmarks ran during parts of the CPU-side archive work. The earlier Vulkan result was 167.54 and 37.48 with microbatch 128. No answer score applies to llama-bench. The smaller file saves space but does not decisively beat Vulkan on decode.

### Maya-S on HIP

The native build passed 57 sampler checks and the CPU and GPU IQ tests. The 35.98 GiB IQ2_M includes an MTP head. Two attempts to run it without drafting failed to reach readiness within the startup budget. At 23 GiB of expert RAM we stopped at 152 s after 86.4 GiB of disk reads. With 18 GiB and a slightly larger VRAM reserve, we stopped at 160 s after 65.0 GiB. Those are whole-drive totals. The first and second attempts accumulated over 700,000 major page faults each. No question reached the model. See the upload experiment and timing records.

Our HIP upload patch copies weights through an 8 MiB pinned buffer. It changes startup transfers, leaves inference kernels alone and keeps the original build available. The rebuilt engine passed the sampler and IQ parity checks. The original 23 GiB setup reached readiness in **20.95 seconds** with staged copies. We measured 13,097 MiB of uploads, 7.12 s of CPU copies and 1.23 s in HIP transfers. There was no complete unpatched load to use for a speedup ratio.

| Maya-S screen | Ready s | 4K input t/s | Decode t/s | Request t/s | Correct |
|---|---:|---:|---:|---:|---:|
| 8K plain | 20.95 | 2,430 | 57.49 | 27.01 | 5/5 |
| 8K MTP | 22.53 | 2,208 | 54.65 | 24.27 | 5/5 |
| 65K plain | 21.43 | 1,747 | 51.93 | 22.44 | 5/5 |

The long rows are catalog lookups with short answers. All three runs passed both lookups. MTP accepted 114 of 168 proposals but took longer. At 65K, the runtime estimated that all 14,336 expert slots fit in VRAM and host RAM. The minimum available system RAM was 4,966 MiB. The 8K plain run saw 158 MiB of system-wide swap writes. The model unit itself allows no swap. Avoid extrapolating from raw decode or these short answers to the agent's speed.

The [real repository pair](REPAIRS.md) loaded in 20.845 s, then took 51.949 s on credit and 68.715 s on shuttle. Both passed every visible and hidden case, called tests and exited cleanly. Maya processed 9,090 new tokens in 10.95 s versus 6,952 in 24.82 s for Compact at the same capacity. The first shuttle call reused 4,528 tokens. No swap writes were observed during either agent interval. Time to both fixes fell 34% and effective throughput rose 16%. Fewer output tokens, different weights and template handling all contribute. This does not establish sustained performance on Openbot.

### Compact on Strata HIP

A separate sampled DMTP-5 implementation draws from the target sampler at every committed position and rolls back unaccepted drafts. The stock temperature guard remains in place. The three short screens produced identical token digests for all 126 output tokens. Plain decoding reached 42.31 decode and 23.45 request t/s. One draft step accepted 46/58 but fell to 41.11 and 19.53. The longer chain accepted 49/69 and fell to 31.36 and 17.82. The extra verification and memory traffic cost more than the saved steps.

The earlier Openbot run used 247.6 seconds of prefill for 115,248 new tokens, plus 167.7 seconds of decoding for 5,828 output tokens. At the same prompt cost, even instantaneous decoding and zero tool latency would cap this workload at **23.5 agent t/s**. A 30 t/s run allows only 194.3 seconds total. Speed work must address prompt processing or the amount of new context per action.

The resumed replay at 131,072 capacity with a 65% host-cache skip took 32.55 seconds plain and 35.90 with two draft passes. The latter accepted 139/264 drafts. Setting `NCX_POOL_HEAT=1` instead of speculating reduced the plain time to 30.12 seconds. The flag admits a new expert to GPU memory when it has been more active than the eviction candidate. All three variants reproduced the original three streams of 128 token IDs.

With the main 307,200 capacity and 50% host skip, the corresponding pair took 30.45 s with frequency-based admission and 31.18 s without it, again with identical outputs. This modest gain is close to the earlier 30.54 s plain result. The new `nemo-long` preset enables it only in its own service. The original Openbot profile remains a control.

A separate resumed prompt experiment reduced the number of prefill batches across five appends from 13 to 10. Wall time moved from 41.22 s to 40.94 s. An independent branch from the earlier history changed the output digest. Leave this patch off.
