# How to set the model’s reasoning and output limits

[Choosing a model](GUIDE.md) · [Sampling settings](#sampling-settings) · [Glimmer example](#glimmer-request-example) · [Strata example](#nemochonk-through-strata)

Keep thinking enabled for coding. Start Qwen4-35B-A3B on Radiance (or Vulkan) at high effort. Radiance (v2.11.0, on [Codeberg](https://codeberg.org/StillDeadcode/radiance)) is a standalone Linux HIP engine for AMD RDNA4 (`gfx1201`) GPUs that runs `.rad` containers with bundled DFlash2 drafting and INT8 KV cache. For short tasks, [compare low and high effort](GUIDE.md#choosing-a-reasoning-level) using elapsed time and test results. Low effort finished sooner on Inkling, while high effort finished sooner on Qwen4 on Vulkan.

**For Glimmer with a tight output budget, start at low effort.** In our [Python tests](BENCHMARKS.md#python-coding-checks), Glimmer solved both harder problems within 1,792 tokens each. At high effort with [4,096 tokens](BENCHMARKS.md#coding-with-a-larger-output-budget), the Meta version ran out of room on one problem and Unsloth ran out on both.

We changed how the model chose its next token as well as how much it could reason. The comparison tells us which combination worked for these tasks. On the larger [Openbot feature](openbot-eval/README.md#how-the-evaluation-works), we gave each model much more room.

## Agent budget on this PC

Imagine a single conversation with room for **65,536 tokens**. Here’s how we’d divide it for short repairs.

| Space | What goes in it |
|---|---|
| Up to 49,152 tokens of input | Instructions, tool descriptions, conversation history, code and test output |
| Up to 16,384 tokens of output per request | Reasoning, code, tool arguments and the final reply |

Summarize the conversation before it fills up. Leave room for the next test result. The output limit is a ceiling, so a model can still answer in a few words. Our matched oh-my-pi runs let the model split that allowance between thinking and answering. The first [Strata run](STRATA-NEMO.md#oh-my-pi-on-strata) reserved some space for the answer.

<details>
<summary>How the publishers budget larger runs</summary>

[Qwen4's best practices](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) discuss a million-token deployment with independently controlled budgets as large as 262,144 reasoning and 131,072 final tokens. The model defaults to high effort and preserving reasoning. [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md#recommended-sampling-settings) suggests high or xhigh for agents. The local tool trials compare low-effort greedy decoding to sampled high effort. Changing both together measures each recipe as a whole.

</details>

## Sampling settings

For llama.cpp chat requests, the chat template tells the model how to interpret messages, tools and reasoning settings. Sampling controls which token the engine picks next. Temperature zero chooses the most likely token in our greedy tests. For the sampled runs, we sent the values below explicitly.

- **Top K** keeps a fixed number of likely choices.
- **Top P** keeps the most likely choices until they reach a combined probability.
- **Min P** drops choices below a fraction of the leading token’s probability.

Use the template that came with the model file. The [Glimmer request](#glimmer-request-example) shows where the controls go.

| Model and mode | Temperature | Top P | Top K | Min P | Suggested template controls |
|---|---:|---:|---:|---:|---|
| [Meta Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md#recommended-sampling-settings) | 1 | 0.95 | 64 | 0* | `reasoning_effort: high` |
| [Qwen4 35B A3B, thinking](https://huggingface.co/Qwen/Qwen4-35B-A3B#thinking-control) | 1 | 0.95 | 20 | 0 | `reasoning_effort: high`, `preserve_thinking: true` |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/generation_config.json) | 1 | 1† | 0† | 0† | `reasoning_effort: high` |
| [Mistral NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 1 | 1 | 0* | 0.005 | `reasoning_effort: high` |
| [NVIDIA Nemotron Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#vllm-setup) | 1 | 0.95 | 0 | 0* | `enable_thinking: true`, `truncate_history_thinking: false` |

\* Neutral local settings for filters the publisher leaves unspecified. † [Unsloth’s GGUF settings](https://unsloth.ai/docs/models/inkling-2-mini#recommended-settings) supplement Thinking Machines’ temperature.

In llama.cpp, top K 0 disables the cutoff, equivalent to NVIDIA’s vLLM value of −1. Use `repeat_penalty: 1.0`, `frequency_penalty: 0` and `presence_penalty: 0` unless indicated. These are neutral local choices where the card gives no guidance.

## NemoChonk through Strata

Put `reasoning_effort` at the top level. Leave out repetition, presence and frequency penalties. Replace `local-nemo` with the model name on your Strata server.

```json
{
  "model": "local-nemo",
  "reasoning_effort": "high",
  "temperature": 1.0,
  "top_p": 1.0,
  "min_p": 0.005,
  "top_k": 0,
  "max_tokens": 16384,
  "seed": 42,
  "stream": true,
  "messages": [{"role": "user", "content": "Explain how to test a rounding rule."}]
}
```

Strata’s native server supplies the tokenizer, reasoning and tool parser.

The [NCX sampler](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_serve.inc#L79) starts from at most 512 candidates internally even with top K set to 0. DMTP-5 is greedy-only in this build, so these sampled runs leave it off.

The first high-effort control used Strata’s automatic answer reserve. The matched configuration disables that reserve to share the whole output budget across reasoning, tool calls and answers.

## Glimmer request example

For Glimmer on llama.cpp, put `reasoning_effort` inside `chat_template_kwargs`. Replace `local-everyday` with the name on your server. This example asks for a small fix and two tests.

```json
{
  "model": "local-everyday",
  "messages": [{"role": "user", "content": "Review the following function for boundary errors. Give the smallest correction and two tests.\n\ndef first(items): return items[1]"}],
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 64,
  "min_p": 0.0,
  "repeat_penalty": 1.0,
  "frequency_penalty": 0,
  "presence_penalty": 0,
  "chat_template_kwargs": {"reasoning_effort": "high"},
  "max_tokens": 16384
}
```

## Template checks before handing over tools

1. Send structured messages and tool schemas. Let the model’s embedded Jinja template insert the role markers.
2. Put the llama.cpp controls in `chat_template_kwargs` as JSON booleans or strings. In [llama.cpp b13521](https://github.com/ggml-org/llama.cpp/blob/b13521/tools/server/server-common.cpp#L1690-L1728), top-level `reasoning_effort` can override that dictionary.
3. Test a harmless request with [`/apply-template`](https://github.com/ggml-org/llama.cpp/blob/b13521/tools/server/README.md#post-apply-template-apply-chat-template-to-a-conversation) before measuring a new configuration.
4. Ask for a mock tool call. Check its name and arguments, then supply a fake result and check the reply.

### Differences between templates

- **Glimmer.** [Meta’s template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja) supports low, medium, high and xhigh, defaulting to xhigh. It renders strengths 8, 32, 256 and 512 respectively. Set the output limit separately. Avoid hardcoding effort in the system message. There is no dedicated off mode.
- **Qwen4.** We used high effort on Openbot. The [compatibility template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja) supports low and high effort. [Qwen cautions](https://huggingface.co/Qwen/Qwen4-35B-A3B#qwen4-tokenizer) that its reference tokenizer can assign different IDs to the same rendered text.
- **Inkling.** Its [template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/chat_template.jinja) maps low to 0.2, medium to 0.7 and high to 0.9 by default. Numeric values span 0 to 0.99. [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) warns that minimum effort can still produce reasoning.
- **NemoChonk.** Use low for simple work, high by default and max for difficult multi-step tasks. The [llama.cpp reference](https://github.com/ggml-org/llama.cpp/blob/b13521/models/templates/mistralai-NemoChonk.jinja) and the tested Unsloth GGUF have different template hashes. Both put `reasoning_effort` in `[MODEL_SETTINGS]` and accept the same three levels.
- **Cascade 3.** The [ChatML template](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#chat-template) uses a boolean switch. Leave thinking enabled for agents. The [GGUF author](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) observed a missed automatic tool call in instruct mode.

The GGUF fingerprints match the publisher templates for all five Glimmer targets and the three Inkling targets. Qwen4 matches the compatibility template after normalizing line endings. A matching template can still produce a tool call the client can’t parse. See [GUIDE.md](GUIDE.md#recommended-production-recipes-and-fixes) for our verified per-model production recipes, thinking-budget guidance, and single-GPU hotswitching notes.
