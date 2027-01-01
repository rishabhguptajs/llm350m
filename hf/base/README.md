---
license: apache-2.0
language:
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - llama
  - from-scratch
  - small-language-model
datasets:
  - HuggingFaceFW/fineweb-edu
  - HuggingFaceTB/smollm-corpus
  - HuggingFaceTB/cosmopedia
  - common-pile/stackv2_edu_filtered
  - OpenCoder-LLM/opc-annealing-corpus
  - HuggingFaceTB/finemath
  - nvidia/OpenMathReasoning
  - AI-MO/NuminaMath-TIR
  - nvidia/OpenMathInstruct-1
  - HuggingFaceTB/smoltalk
---

# llm350m-base

A 349M-parameter language model trained from random initialization on 2.3B tokens of web text, textbooks, code and math. One H100 on Modal, 3.96 hours, about $21 for the whole project. No pretrained weights were used.

This is the base model: give it text and it continues the text. The chat version is [llm350m-sft](https://huggingface.co/rishabhguptajs/llm350m-sft). Code, data pipeline and training logs: [github.com/rishabhguptajs/llm350m](https://github.com/rishabhguptajs/llm350m).

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("rishabhguptajs/llm350m-base")
model = AutoModelForCausalLM.from_pretrained("rishabhguptajs/llm350m-base")

ids = tok("The water cycle begins when", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=100, do_sample=True, temperature=0.8, top_k=50)
print(tok.decode(out[0]))
```

It is a standard `LlamaForCausalLM`, so vLLM and TGI work too. For GGUF, use `scripts/export_gguf.py` from the GitHub repo. The context window is 1,024 tokens.

## Files

| File | What |
|---|---|
| `model.safetensors`, `config.json`, `tokenizer.json` | Transformers format (fp32) |
| `llm350m-base.pt` | The original checkpoint for the repo's own code (`python src/sample.py --ckpt llm350m-base.pt`) |
| `pre_decay.pt` | Step 3,507, saved just before the learning rate decay. Holds `model` and `optimizer` (AdamW state), so you can keep pretraining on new data without re-warming |

## Model

29 layers, width 1,024, 16 query heads sharing 4 key/value heads (GQA), SwiGLU feed-forward with hidden size 2,688, RoPE (theta 10,000), RMSNorm, no biases, embeddings tied with the output layer. The tokenizer is cl32k-v1: the first 32,767 merges of tiktoken's cl100k_base plus `<|endoftext|>` (id 32767).

## Training

- 4,381 steps of 524,288 tokens (2.30B tokens), sequence length 1,024
- AdamW (0.9, 0.95), peak LR 6e-4, weight decay 0.1, 250 warmup steps, constant, then linear decay over the last 20%
- bf16 autocast, `torch.compile`, about 166k tokens/s (41% MFU)
- First 80%: web 46%, code 18%, synthetic textbooks 12%, math 8%, textbooks 7%, math with code 5%, chat 2%, code exercises 2%
- Last 20%: more code exercises, math and chat (the "annealing" mix)
- Final validation loss 2.143

Full dataset list, revisions and licenses: [DATA_CREDITS.md](https://github.com/rishabhguptajs/llm350m/blob/main/DATA_CREDITS.md).

## Benchmarks

EleutherAI lm-evaluation-harness 0.4.13.

| Task | Shots | Score | Random |
|---|---|---|---|
| MMLU | 5 | 25.2 | 25 |
| ARC-Easy (acc_norm) | 0 | 44.9 | 25 |
| ARC-Challenge (acc_norm) | 0 | 25.1 | 25 |
| HellaSwag (acc_norm) | 0 | 31.2 | 25 |
| PIQA (acc_norm) | 0 | 62.2 | 50 |
| WinoGrande | 0 | 49.6 | 50 |
| BoolQ | 0 | 62.2 | 62.2 (majority) |
| OpenBookQA (acc_norm) | 0 | 29.0 | 25 |
| GSM8K (flexible) | 5 | 1.7 | 0 |
| MATH-500 | 4 | 1.8 | 0 |
| HumanEval pass@1 | 0 | 6.1 | 0 |
| MBPP pass@1 | 3 | 1.4 | 0 |

Training data was filtered for 13-word overlaps with the GSM8K, MATH, MATH-500, HumanEval, MBPP and HellaSwag evaluation sets. MMLU, ARC, PIQA, WinoGrande, BoolQ and OpenBookQA were not filtered. MMLU, ARC-Challenge, WinoGrande and BoolQ are at chance level.

## Limitations

This model saw very little data for its size. It writes fluent English but gets facts, arithmetic and code wrong often, and it has no safety tuning. It is a research and learning artifact, not something to rely on.

## License

Apache 2.0. The tokenizer ranks come from tiktoken (MIT, see `TIKTOKEN-LICENSE.txt`). Training data is credited in `DATA_CREDITS.md` in the GitHub repo.
