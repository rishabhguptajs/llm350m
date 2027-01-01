---
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
base_model: rishabhguptajs/llm350m-sft
base_model_relation: quantized
tags:
  - gguf
  - llama.cpp
  - ollama
  - from-scratch
---

# llm350m-sft-GGUF

GGUF files of [llm350m-sft](https://huggingface.co/rishabhguptajs/llm350m-sft), a 349M-parameter chat model trained from scratch on 2.3B tokens for about $21. Code: [github.com/rishabhguptajs/llm350m](https://github.com/rishabhguptajs/llm350m).

| File | Size | Notes |
|---|---|---|
| `llm350m-sft-Q8_0.gguf` | 373 MB | Recommended. Half the size of F16 with very little quality loss |
| `llm350m-sft-F16.gguf` | 700 MB | Full 16-bit weights |

There are no 4-bit files. Small models tend to lose more quality at 4 bits, and the Q8_0 file is already small.

## Ollama

```bash
ollama run hf.co/rishabhguptajs/llm350m-sft-GGUF:Q8_0
```

The repo includes a `template` and `params` file, so the chat format and the `<|endoftext|>` stop token are set up automatically.

## llama.cpp

```bash
llama-cli -hf rishabhguptajs/llm350m-sft-GGUF:Q8_0 --jinja
```

The chat template is stored in the GGUF metadata. Raw prompt format, if you build prompts yourself:

```
<|user|>
What is the capital of France?<|endoftext|><|assistant|>
```

## How these were made

Converted from the transformers checkpoint with llama.cpp's `convert_hf_to_gguf.py` through [export_gguf.py](https://github.com/rishabhguptajs/llm350m/blob/main/scripts/export_gguf.py), using the llama3 pre-tokenizer (the model's tokenizer is a 32K prefix of cl100k_base). Token ids from llama.cpp were compared against the original tiktoken tokenizer on 3,038 test strings (source code, Unicode, whitespace runs, digit strings, random mixes) and matched on all of them.

The context window is 1,024 tokens. See the [main model card](https://huggingface.co/rishabhguptajs/llm350m-sft) for training details, benchmarks and limitations.

## License

Apache 2.0. Tokenizer ranks from tiktoken (MIT, see `TIKTOKEN-LICENSE.txt`). Training data credits in `DATA_CREDITS.md`.
