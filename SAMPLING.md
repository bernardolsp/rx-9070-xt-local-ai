# Sampling and chat templates for local agents

**Start at low effort for a small local coding budget.** In the [local function tests](BENCHMARKS.md#python-coding-checks), low-effort greedy Glimmer solved both harder tasks inside 1,792 tokens per function. The [4,096-token high-effort trials](BENCHMARKS.md#coding-with-a-larger-output-budget) ran out of space on one of the same two tasks with Meta and on both with Unsloth. Sampling also changed. Reserve a larger output allowance when trying the publisher’s high-effort recipe. Keep the matched GGUF template and set sampling explicitly in the client. Earlier temperature-zero tests in the [notebook](BENCHMARKS.md) measure greedy performance. A sampled agent can take a different number of turns and accept a different fraction of draft tokens.

## Agent budget on this PC

Use a single 65,536-token slot with **16,384 total output tokens per request** to start. This leaves at most 49,152 for instructions, tools, user input and accumulated history. Compact before that boundary, allowing space for the next tool result. This is a practical local budget. The output includes reasoning, generated code and tool arguments. The matched oh-my-pi runs have no separate thinking limit. The initial Strata control kept its automatic answer reserve. Increasing the ceiling lets the model finish when needed without forcing it to use all those tokens.

[Qwen4's best practices](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) discuss a million-token deployment with independently controlled budgets as large as 262,144 reasoning and 131,072 final tokens. The model defaults to high effort and preserving reasoning. [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md#recommended-sampling-settings) suggests high or xhigh for agents. The local tool trials compare low-effort greedy decoding to sampled high effort. Changing both together measures each recipe as a whole.

## Settings for llama.cpp chat requests

| Model and mode | Temperature | Top P | Top K | Min P | Suggested template controls |
|---|---:|---:|---:|---:|---|
| [Meta Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md#recommended-sampling-settings) | 1 | 0.95 | 64 | 0* | `reasoning_effort: high` |
| [Qwen4 35B A3B, thinking](https://huggingface.co/Qwen/Qwen4-35B-A3B#thinking-control) | 1 | 0.95 | 20 | 0 | `reasoning_effort: high`, `preserve_thinking: true` |
| [Qwen4, direct answers](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) | 0.7 | 0.80 | 20 | 0 | `enable_thinking: false`, **presence penalty 1.5** |
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/generation_config.json) | 1 | 1† | 0† | 0† | `reasoning_effort: high` |
| [Mistral NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 1 | 1 | 0* | 0.005 | `reasoning_effort: high` |
| [NVIDIA Nemotron Labs Cascade 3 30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#vllm-setup) | 1 | 0.95 | 0 | 0* | `enable_thinking: true`, `truncate_history_thinking: false` |

\* Neutral local settings for filters the publisher leaves unspecified. † [Unsloth’s GGUF settings](https://unsloth.ai/docs/models/inkling-2-mini#recommended-settings) supplement Thinking Machines’ temperature. In llama.cpp, top K 0 disables the cutoff, equivalent to NVIDIA’s vLLM value of −1. Use `repeat_penalty: 1.0`, `frequency_penalty: 0` and `presence_penalty: 0` unless indicated. These are neutral local choices where the card gives no guidance.

## NemoChonk through Strata

Example request for the tested Strata server. Replace the model alias with the one configured on your server.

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

Send effort as a top-level field. Omit repetition, presence and frequency penalties. Strata’s native server supplies the tokenizer, reasoning and tool parser. The [NCX sampler](https://github.com/Niko1221/Strata/blob/v0.2.35/engine/src/nemochonk/ncx/ncx_serve.inc#L79) starts from at most 512 candidates internally even with top K set to 0. DMTP-5 is greedy-only in this build, so these sampled runs leave it off. The first high-effort control used Strata’s automatic answer reserve. The matched configuration disables that reserve to share the whole output budget across reasoning, tool calls and answers.

## Glimmer request example

Example chat request for the tested Glimmer server. Replace the model alias as needed.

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

Use the target model’s embedded Jinja template. Send structured messages and tool schemas. Avoid inserting role markers manually. Pass the table’s template controls in `chat_template_kwargs` as JSON booleans or strings. In [llama.cpp b13521](https://github.com/ggml-org/llama.cpp/blob/b13521/tools/server/server-common.cpp#L1690-L1728), top-level `reasoning_effort` can override that dictionary. Test a harmless request with [`/apply-template`](https://github.com/ggml-org/llama.cpp/blob/b13521/tools/server/README.md#post-apply-template-apply-chat-template-to-a-conversation) before measuring a new configuration.

- **Glimmer.** [Meta’s template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja) supports low, medium, high and xhigh, defaulting to xhigh. It renders strengths 8, 32, 256 and 512 respectively. Set the output limit separately. Avoid hardcoding effort in the system message. There is no dedicated off mode.
- **Qwen4.** Use low for speed, high by default, xhigh for demanding tasks or off for direct instruction following. The [compatibility template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja) rejected low together with disabled thinking in the lab. Keep one consistent control. [Qwen cautions](https://huggingface.co/Qwen/Qwen4-35B-A3B#qwen4-tokenizer) that its reference tokenizer can assign different IDs to the same rendered text.
- **Inkling.** Its [template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/chat_template.jinja) maps low to 0.2, medium to 0.7 and high to 0.9 by default. Numeric values span 0 to 0.99. [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini) warns that minimum effort can still produce reasoning.
- **NemoChonk.** Use low for simple work, high by default and max for difficult multi-step tasks. The [llama.cpp reference](https://github.com/ggml-org/llama.cpp/blob/b13521/models/templates/mistralai-NemoChonk.jinja) and the tested Unsloth GGUF have different template hashes. Both put `reasoning_effort` in `[MODEL_SETTINGS]` and accept the same three levels.
- **Cascade 3.** The [ChatML template](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B#chat-template) uses a boolean switch. Set it to false for instruct mode. Leave thinking enabled for agents. The [GGUF author](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) observed a missed automatic tool call in instruct mode.

The GGUF fingerprints match the publisher templates for all five Glimmer targets and the three Inkling targets. Qwen4 matches the compatibility template after normalizing line endings. Matching text alone cannot guarantee correct tool parsing. Test tool name, argument values and the response after a mock result before enabling actions.
