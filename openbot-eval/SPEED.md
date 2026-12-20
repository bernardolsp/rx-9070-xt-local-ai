# What sped up Inkling and Mistral on the RX 9070 XT?

[Openbot results](README.md) · [Benchmark tables](../BENCHMARKS.md) · [What the units mean](#how-to-read-the-numbers)

On a card with 16 GB of video memory, the two models ran into different problems. Inkling kept reading the same text. Mistral spent so long moving weights into memory that two attempts never reached the first question.

| What we tried | What changed |
|---|---|
| [Run Inkling on Nib](#two-timed-repairs) | Two high-effort repairs took 67.13 s, down from 141.12 s on the original ROCm setup. |
| [Reuse the start of a long prompt](#reusing-a-changed-prefix) | Two Inkling follow-ups took 3.01 s with the saved prompt and 22.24 s without it. |
| [Load Mistral Maya-S in smaller pieces](#maya-s-on-hip) | The model was ready in 20.95 s. We had stopped both earlier attempts after more than 150 s. |
| [Give Mistral Compact a smaller window](#two-timed-repairs) | The two repairs took 183.16 s at 65K and 420.17 s at 307K. The longer run also generated more text. |

## Full Openbot run

[Openbot](README.md#about-openbot) lets several people work with AI agents on a shared server. We asked each coding model to add a way for one person to hide an agent across all their devices.

Inkling on Nib tied Qwen4 on Radiance at **72.5/100**. It passed all 30 server delivery checks and kept the owner’s settings in sync with desktop. Previews and client alerts still gave the hidden chat away.

Why did it take **62m 16s**? Inkling generated 273,009 tokens in 1,273 requests. It averaged 73.1 tokens/s across the job, ahead of local Glimmer at 45.9 and behind Qwen4 on Vulkan at 81.0 and Radiance at 103.0.

<details>
<summary>Where Inkling spent the time</summary>

The first edit came after 322 s. Nib spent 531 s reading 1,303,324 new tokens and 2,982 s generating replies. It accepted 76.8% of proposed draft tokens. Peak video memory reached 14,860 MiB and the board used 296 Wh. We excluded the earlier interrupted attempt.

After the gateway fix, oh-my-pi finished all three automatic summaries. They account for 39,746 output tokens and 13m 51s, or 22% of the total time. That time is already in the session total.

An experimental gateway reused 224,125 tokens on a synthetic follow-up and returned a short text answer in 0.737 s. A real summary can change the history and require thousands of new tokens. We left that experiment off by default.

</details>

## Interactive turns

On [three revisions to one function](DIALOGUE.md), Inkling with effort set to `none` finished in **4.63 s**. Glimmer at low effort took 13.72 s and Qwen4 direct took 14.86 s. Qwen4 direct missed four initial cases, then recovered on the second turn. Every other setup passed each stage.

At high effort, Qwen4 with multi-token prediction (MTP) finished first at 22.57 s, followed by Inkling at 59.71 s and Glimmer at 98.02 s. Only local models took part.

A single tool call tells a different story. Inkling’s [median Openbot request](DIALOGUE.md#independent-openbot-sessions) took just 1.27 s, the shortest of the group. It made 1,270 of them outside the summaries.

## Two timed repairs

The [two smaller tasks](REPAIRS.md) cover invoice credits and shuttle boarding. Each successful pair passed 34 hidden and six visible tests. The agent also had to stay within the requested files, run tests and exit cleanly. **Elapsed s** covers both jobs and excludes startup.

| High effort | Capacity | Output | Decode t/s | Agent t/s | Elapsed s | Repairs |
|---|---:|---:|---:|---:|---:|---:|
| Inkling ROCm | 65,536 | 7,987 | 62.0 | 56.6 | 141.12 | 2/2 |
| Inkling Nib | 307,200 | 8,250 | 136.1 | 122.9 | 67.13 | 2/2 |
| Mistral Compact | 65,536 | 7,292 | 46.7 | 39.8 | 183.16 | 2/2 |
| Mistral Maya-S | 65,536 | 5,565 | 51.7 | 46.1 | 120.66 | 2/2 |
| Mistral Compact long | 307,200 | 12,870 | 33.4 | 30.6 | 420.17 | 2/2 |

At high effort Inkling took 52% less time with Nib. Every one of the eleven follow-up prompts reused context. A different quantization, execution engine and context allocation contribute to the result. The earlier Openbot pilot's 16.4 agent t/s belongs to a different workload and should not be used as the denominator here.

At low effort the same Nib deployment finished both in **30.08 s**, another 55% less time. Zero effort took 35.34 s with tools. The fastest local Qwen direct pair took 27.63 s. See [the repair table](REPAIRS.md).

Mistral Compact at 307K averaged 30.6 tokens/s over the job, just above our 30 tokens/s target for screening. The larger allocation leaves fewer slots for experts, and the agent generated more text, including 10,131 reasoning tokens. Generation took 385.27 s versus 32.41 s for prompt processing. The 65K profile is faster on short jobs.

Some repair runs and the second 307,200-token Compact replay pair overlapped a rate-limited download of the Maya-S weights. We ran one GPU workload at a time. Disk counters reflect the whole machine.

## How to read the numbers

- **Decode** counts generated tokens per second of generation. **Prefill** is the speed of processing new prompt tokens. A fast decoder can still spend most of its time reading a repository.
- **Request** divides generated tokens by elapsed request time, including prefill. **Agent** divides all generated tokens by the full run time, including tools and compaction. Both include model reasoning tokens. Model loading is excluded. The 30 t/s screening floor and 50 t/s target apply to the agent.
- Unless otherwise indicated, sampled runs use [the model presets](../SAMPLING.md), seed 42 and high effort. Inkling uses temperature 1, top P 1, top K 0, min P 0. [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) uses the same settings with min P 0.005. The separate fixed-length Inkling test is greedy. Output lengths, prompts and tokenizers vary between models. Compare matched rows within a test. Three short correct replies establish basic compatibility only.

## Inkling 2 Mini

Our first Openbot attempt managed 16.4 tokens/s across the job. Four expert layers ran on the CPU. The bundled CPU library left much of the Ryzen's vector hardware unused. A Zen 4 library doubled short decode with the original split. The strongest change was to fit the experts on the GPU using a different weight mix and a specialized engine. [Nib](https://github.com/Chromadera/nib/tree/55a8e29df50a8f65369b21e26e225f9126ada45b) needs a compatible GGUF. We verified GSQ IQ3_S and the DFlash 2 drafter.

| Fixed short prompts, 307,200 capacity | Weights | Input t/s | Decode t/s | Peak MiB |
|---|---|---:|---:|---:|
| ROCm, 4 CPU expert layers, microbatch 128 | UD | 621 | 26.79 | 16,087 |
| Same, Zen 4 CPU library | UD | 628 | 54.28 | 16,087 |
| Vulkan, all GPU experts, microbatch 256 | UD | 1,102 | 65.11 | 16,138 |
| ROCm, all GPU experts, microbatch 512 | GSQ | 1,651 | 63.64 | 15,597 |
| Vulkan, all GPU experts, microbatch 512 | GSQ | 1,506 | 69.70 | 14,036 |

The full sweep uses three identical input byte strings per workload and 384 total generated tokens. The Vulkan UD setup fell to 199 input t/s at microbatch 512. The 256 setting passed the streaming check at 47.0 request t/s but left only about 166 MiB of VRAM headroom.

### Nib with dense attention

The measurements use GSQ, dense attention, FP8 prefill and one text slot. The long profile uses CPU-mapped embeddings, Q4_0 KV and a 1,024-token microbatch. The telemetry patch exposes actual draft counts. The short sampled inputs total 10,991 tokens and test arithmetic, a typed tool request and Python slicing.

| Sampled screen | Output | Decode t/s | Request t/s | Accepted / offered | Checks |
|---|---:|---:|---:|---:|---:|
| Q8, 131K | 1,291 | 98.13 | 84.29 | — | 3/3 |
| Q4, 307K | 1,739 | 98.56 | 87.69 | — | 3/3 |
| Q4, 307K, DFlash 2 at 0.8 | 848 | 142.68 | 101.54 | 594/751 | 3/3 |

**Faster generation could still mean a longer wait.** On the separate fixed-length 41K inputs, DFlash 2 lifted decode from 92.03 to 107.26 t/s. Prompt processing fell from 4,498 to 4,122 t/s. Changing the final question caused Nib to reread all 122,602 tokens across those three requests. That cut request speed from 12.20 to 11.51 t/s despite faster generation.

Each long prompt repeated a source file five times. The three responses had identical hashes, including in llama.cpp. This workload measures throughput only. A 307,200-token allocation gives no guarantee of reliable recall.

The same streaming screen passed all three cases with 848 tokens in 8.41 seconds. [PR 30](https://github.com/Chromadera/nib/pull/30) reduced the kernel's shared memory allocation from 36,928 to 64 bytes per block and passed 14 GPU kernel suites. Without drafting, the modified engine reached 94.49 fixed and 100.23 sampled decode t/s. With drafting, it reached 107.53 and 142.93 respectively. That fraction of a percent with DFlash 2 is too small to justify a new default.

### Reusing a changed prefix

Suppose you paste a long file into a chat and ask a second question about it. We wanted Nib to reuse the work it did reading the file the first time. Saving a copy of that work cut the wait for two follow-ups from **22.24 s to 3.01 s**.

The local snapshot patch keeps the original live-history and prompt-end cache checks. If both miss, it can restore a matching target and drafter snapshot at the last suitable microbatch boundary. The extra snapshot is limited to a long cold prompt in the dense single-slot text configuration. It costs about 134 MiB of host memory at the tested settings. Normal short requests do not need it.

The controlled run saved 39,936 tokens in 54 ms. The next two questions each restored that prefix in about 8 ms. Across the three requests, uncached input fell from 122,602 to 42,730 tokens. Request speed rose from 11.51 to **27.18 t/s**.

Cold and warm output hashes matched and the deliberately changed first token got zero reuse. DFlash 2 stayed active. All three high-effort checks passed at 143.0 decode and 101.74 request t/s. Full-history reuse still depends on how a client replays its chat.

Changing the question on a 12,541-token prompt reused 12,288 tokens. The second reply took **0.594 s** versus **3.194 s** cold. Both returned the right value in 77 generated tokens. The updated gateway also passed the explicit text-only JSON and streamed requests. It reproduced the same warm and cold answers in 0.596 s and 3.290 s.

We kept the draft threshold at 0.8. On the sampled checks, 0.6 and 0.75 passed all three, at 124.6 and 132.1 decode t/s. The 0.75 run reached 106.2 request t/s but needed 1,309 output tokens and 12.3 s for the same questions. The 0.8 setup finished in 8.3 s. 0.9 missed the Python question.

## Mistral NemoChonk Nano 95B-A7B Preview

[Maya-S](#maya-s-on-hip) finished the high-effort repair pair fastest among the Mistral setups. [Compact](#compact-on-strata-hip) worked with a smaller expert memory budget. Both used 32 GB of dual-channel DDR5-6000 and 16 GB of video memory.

The [memory tests](../STRATA-NEMO.md#how-it-fits) explain how a model this large can run on this PC.

### Native GGUF on HIP

Both pinned files passed disk checks. Both vocabularies matched 262,144 token IDs. Q2_K is 36.53 GB and the Q8 MTP head adds 3.53 GB. Both fit with a static expert split in the 8K tests.

**Discard the uncorrected measurements.** All four original paths failed all three checks, even the one reporting 39.38 decode t/s. A six-row chunk workaround raised an illegal memory access.

A missing Q2_K GPU dequantizer affected prompt batches above six rows. The upstream unit code skipped the relevant shape. The fix passed a CPU reference check over 2,340,864 values and an explicit 16-row GPU test. The GPU suite notes identify the peer test excluded on this one-card machine. There is no full multi-GPU verdict.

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

With the corrected Q2_K engine, we compared five thread counts using a 256-token cap on each of three questions. Five, six, eight and ten threads all passed. Eight reached 49.35 decode and 35.84 request t/s. Ten reached **50.25 decode and 36.02 request t/s**.

At twelve threads, the Python answer hit the 256-token cap. The run passed two of three at 38.35 decode t/s. Outputs and lengths varied. Selection among eight and ten needs more repetitions. There were 181 MiB of system-wide swap writes in the ten-thread sample.

The separate 24.92 GiB Unsloth UD-IQ2_XXS file runs on llama.cpp. Using microbatch 64, 21 CPU expert layers and ROCm, the bundled CPU library reached 194.79 prompt and 14.44 decode t/s. The same split with Zen 4 reached **225.86 and 37.94**.

Twenty CPU layers reached 226.83 and 36.00. These three-repeat synthetic benchmarks ran during parts of the CPU-side archive work. The earlier Vulkan result was 167.54 and 37.48 with microbatch 128. No answer score applies to llama-bench. The smaller file saves space but does not decisively beat Vulkan on decode.

### Maya-S on HIP

**The change that got Maya-S to load was an 8 MiB transfer buffer.** We copied the weights through that buffer in stages. The 23 GiB setup was ready in **20.95 seconds**. We left the inference code alone.

<details>
<summary>Two startup failures and the successful transfer</summary>

The native build passed 57 sampler checks and the CPU and GPU IQ tests. The 35.98 GiB IQ2_M includes an MTP head. Two attempts to run it without drafting failed to reach readiness within the startup budget.

At 23 GiB of expert RAM we stopped at 152 s after 86.4 GiB of disk reads. With 18 GiB and a slightly larger VRAM reserve, we stopped at 160 s after 65.0 GiB. Those are whole-drive totals. The first and second attempts accumulated over 700,000 major page faults each. No question reached the model.

The patch used pinned host memory for HIP transfers. We kept the original build available. The rebuilt engine passed the sampler and IQ parity checks. We measured 13,097 MiB of uploads, 7.12 s of CPU copies and 1.23 s in HIP transfers. There was no complete unpatched load to use for a speedup ratio.

</details>

| Maya-S screen | Ready s | 4K input t/s | Decode t/s | Request t/s | Correct |
|---|---:|---:|---:|---:|---:|
| 8K plain | 20.95 | 2,430 | 57.49 | 27.01 | 5/5 |
| 8K MTP | 22.53 | 2,208 | 54.65 | 24.27 | 5/5 |
| 65K plain | 21.43 | 1,747 | 51.93 | 22.44 | 5/5 |

The long rows are catalog lookups with short answers. All three runs passed both lookups. MTP accepted 114 of 168 proposals but took longer. At 65K, the runtime estimated that all 14,336 expert slots fit in VRAM and host RAM. The minimum available system RAM was 4,966 MiB. The 8K plain run saw 158 MiB of system-wide swap writes. The model unit itself allows no swap. Avoid extrapolating from raw decode or these short answers to the agent's speed.

The [real repository pair](REPAIRS.md) loaded in 20.845 s, then took 51.949 s on credit and 68.715 s on shuttle. Both passed every visible and hidden case, called tests and exited cleanly.

Maya processed 9,090 new tokens in 10.95 s versus 6,952 in 24.82 s for Compact at the same capacity. The first shuttle call reused 4,528 tokens. No swap writes were observed during either agent interval. Time to both fixes fell 34% and effective throughput rose 16%. Fewer output tokens, different weights and template handling all contribute. This does not establish sustained performance on Openbot.

### Compact on Strata HIP

**Reading the prompt alone pushed the Openbot trial over our time budget for 30 tokens/s.** Compact spent 247.6 seconds reading 115,248 new tokens, then 167.7 seconds generating 5,828 tokens. At 30 tokens/s the whole job would have to fit into 194.3 seconds. Even instant generation and free tool calls would only get it to 23.5 tokens/s.

### Did drafting help Compact?

In this sampled test, checking the draft cost more time than it saved. All three settings produced the same 126 tokens across three short requests.

| Mode | Draft tokens accepted | Decode t/s | Request t/s |
|---|---:|---:|---:|
| Plain | — | 42.31 | 23.45 |
| One draft step | 46/58 | 41.11 | 19.53 |
| Longer chain | 49/69 | 31.36 | 17.82 |

This separate DMTP-5 implementation draws from the target sampler for each committed position and rolls back rejected drafts. The stock temperature guard stays in place.

### Keeping frequently used experts on the GPU

The resumed replay at 131,072 capacity with a 65% host-cache skip took 32.55 seconds plain and 35.90 with two draft passes. The latter accepted 139/264 drafts.

Setting `NCX_POOL_HEAT=1` instead of speculating reduced the plain time to 30.12 seconds. The flag admits a new expert to GPU memory when it has been more active than the eviction candidate. All three variants reproduced the original three streams of 128 token IDs.

With the main 307,200 capacity and 50% host skip, the corresponding pair took 30.45 s with frequency-based admission and 31.18 s without it, again with identical outputs. This modest gain is close to the earlier 30.54 s plain result. The new `nemo-long` preset enables it only in its own service. The original Openbot profile remains a control.

A separate resumed prompt experiment reduced the number of prefill batches across five appends from 13 to 10. Wall time moved from 41.22 s to 40.94 s. An independent branch from the earlier history changed the output digest. Leave this patch off.
