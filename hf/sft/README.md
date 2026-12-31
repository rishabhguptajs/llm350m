---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: text-generation
base_model: rishabhguptajs/llm350m-base
base_model_relation: finetune
tags:
  - llama
  - from-scratch
  - small-language-model
  - chat
datasets:
  - HuggingFaceTB/smoltalk
  - bigcode/self-oss-instruct-sc2-exec-filter-50k
  - OpenCoder-LLM/opc-sft-stage2
  - AI-MO/NuminaMath-TIR
  - allenai/tulu-3-sft-personas-instruction-following
  - HuggingFaceFW/fineweb-edu
---

# llm350m-sft

The chat version of [llm350m-base](https://huggingface.co/rishabhguptajs/llm350m-base), a 349M-parameter model trained from random initialization on 2.3B tokens for about $21. This model adds 10 minutes of supervised fine-tuning on 24,400 conversations.

Code and training logs: [github.com/rishabhguptajs/llm350m](https://github.com/rishabhguptajs/llm350m). Try it: [llm350m chat Space](https://huggingface.co/spaces/rishabhguptajs/llm350m-chat). GGUF for llama.cpp and Ollama: [llm350m-sft-GGUF](https://huggingface.co/rishabhguptajs/llm350m-sft-GGUF).

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("rishabhguptajs/llm350m-sft")
model = AutoModelForCausalLM.from_pretrained("rishabhguptajs/llm350m-sft")

messages = [{"role": "user", "content": "Explain photosynthesis in two sentences."}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
out = model.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7, top_k=50)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

The chat format is plain text role headers, each turn ending with `<|endoftext|>`:

```
<|system|>
optional system prompt<|endoftext|><|user|>
question<|endoftext|><|assistant|>
answer<|endoftext|>
```

The tokenizer's chat template produces exactly this. Generation stops at `<|endoftext|>` (id 32767). The context window is 1,024 tokens.

## Files

| File | What |
|---|---|
| `model.safetensors`, `config.json`, `tokenizer.json` | Transformers format (fp32) |
| `llm350m-sft.pt` | The original checkpoint for the repo's own code (`python chat.py --ckpt llm350m-sft.pt`) |

## Fine-tuning

1,525 steps of 32 sequences (2 passes over 24,400 packed conversations, 50M tokens), loss on assistant tokens only, LR 3e-5 with 30 warmup steps and decay over the last 90%. Mix: general chat 45% (SmolTalk), code instructions 20%, math with code 15%, instruction following 8%, tool calls 7%, plain-text replay 5%. Final validation loss 1.355.

## Benchmarks

EleutherAI lm-evaluation-harness 0.4.13. Multiple-choice tasks are scored by log-likelihood. GSM8K and MATH-500 prompts were wrapped in the chat format. HumanEval and MBPP were run as plain code completions, which is what those prompts are.

| Task | Shots | Score | Random |
|---|---|---|---|
| MMLU | 5 | 25.6 | 25 |
| ARC-Easy (acc_norm) | 0 | 44.7 | 25 |
| ARC-Challenge (acc_norm) | 0 | 25.3 | 25 |
| HellaSwag (acc_norm) | 0 | 31.5 | 25 |
| PIQA (acc_norm) | 0 | 62.4 | 50 |
| WinoGrande | 0 | 50.9 | 50 |
| BoolQ | 0 | 62.0 | 62.2 (majority) |
| OpenBookQA (acc_norm) | 0 | 29.0 | 25 |
| GSM8K (flexible, chat) | 5 | 2.0 | 0 |
| MATH-500 (chat) | 4 | 3.6 | 0 |
| HumanEval pass@1 | 0 | 6.7 | 0 |
| MBPP pass@1 | 3 | 1.6 | 0 |

Training data was filtered for 13-word overlaps with the GSM8K, MATH, MATH-500, HumanEval, MBPP and HellaSwag evaluation sets. MMLU, ARC, PIQA, WinoGrande, BoolQ and OpenBookQA were not filtered.

## Limitations

It answers simple questions and follows the chat format, but it is a 349M model that saw 2.3B tokens. It gets facts and arithmetic wrong often (asked "What is 2 + 2?", it once reasoned its way to 6), loses track in long conversations, and had no safety tuning beyond what is in the public SFT data. Use it to learn and experiment, not for anything that matters.

## License

Apache 2.0. The tokenizer ranks come from tiktoken (MIT, see `TIKTOKEN-LICENSE.txt`). Training data is credited in `DATA_CREDITS.md`.
