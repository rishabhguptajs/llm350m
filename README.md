# llm350m

A 349M-parameter language model trained from random initialization for about $21: one H100 on Modal for 4 hours, 2.3 billion tokens of web text, textbooks, code and math. No pretrained weights were used anywhere. This repo has all the code for the run, from data collection to the model files.

| | |
|---|---|
| Base model | [rishabhguptajs/llm350m-base](https://huggingface.co/rishabhguptajs/llm350m-base) |
| Chat model (SFT) | [rishabhguptajs/llm350m-sft](https://huggingface.co/rishabhguptajs/llm350m-sft) |
| GGUF for llama.cpp and Ollama | [rishabhguptajs/llm350m-sft-GGUF](https://huggingface.co/rishabhguptajs/llm350m-sft-GGUF) |
| Try it in the browser | [rishabhguptajs/llm350m-chat](https://huggingface.co/spaces/rishabhguptajs/llm350m-chat) |

![llm350m vs. published models of similar size](benchmarks.png)

The other models in the table saw 270 to 16,000 times more data, so llm350m loses most rows. The gap is much smaller than the data gap.

## Use it

With transformers (no custom code, it is a standard Llama architecture):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "rishabhguptajs/llm350m-sft"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

messages = [{"role": "user", "content": "Explain photosynthesis in two sentences."}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
out = model.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7, top_k=50)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

For the base model use `rishabhguptajs/llm350m-base` and plain text prompts (`tok("The history of Rome", return_tensors="pt")`).

With Ollama:

```bash
ollama run hf.co/rishabhguptajs/llm350m-sft-GGUF:Q8_0
```

With this repo's own code (the original `.pt` checkpoints are in the Hugging Face repos too):

```bash
pip install torch tiktoken
python chat.py --ckpt llm350m-sft.pt
python sample.py --ckpt llm350m-base.pt --prompt "The history of the Roman Empire"
```

## Model

| | |
|---|---|
| Parameters | 349,105,152 (embeddings tied with the output layer) |
| Layers | 29, width 1,024 |
| Attention | 16 query heads sharing 4 key/value heads (GQA), head size 64 |
| Feed-forward | SwiGLU, hidden size 2,688 |
| Positions | RoPE, theta 10,000, 1,024-token context |
| Norm | RMSNorm before each block, no biases |
| Tokenizer | cl32k-v1: the first 32,767 merges of tiktoken's cl100k_base plus `<|endoftext|>` |

The architecture choice (deeper and narrower, GQA, a smaller vocabulary) came from local experiments in [research/FINDINGS.md](research/FINDINGS.md).

## Training

| Stage | Data | Steps | Time | Cost |
|---|---|---|---|---|
| Pretraining | 2.30B tokens | 4,381 steps of 524,288 tokens | 3.96 h on 1 H100 | ~$18.45 |
| SFT | 50M tokens (24,400 chats, 2 passes) | 1,525 | 10 min | ~$0.80 |
| Data prep, pilot run, benchmarks | | | | ~$2 |

Everything ran on Modal. Costs are estimates from Modal list prices.

- **Schedule:** warmup, constant, then linear decay over the last 20% (WSD). Peak LR 6e-4, AdamW (0.9, 0.95), weight decay 0.1, gradient clip 1.0, bf16 autocast, `torch.compile`. About 166k tokens/s, 41% MFU.
- **Data mix:** the first 80% of training used a "foundation" mix: web 46%, code 18%, synthetic textbooks 12%, math 8%, textbooks 7%, math with code 5%, chat 2%, code exercises 2%. The last 20% switched to an "annealing" mix with more code exercises, math and chat. Sources and licenses are in [DATA_CREDITS.md](DATA_CREDITS.md).
- **SFT:** assistant tokens only, LR 3e-5, chat 45%, code instructions 20%, math with code 15%, instruction following 8%, tool calls 7%, plain-text replay 5%.
- **Loss:** final pretraining validation loss 2.143, final SFT validation loss 1.355. Full curves are in [logs/](logs/).
- The checkpoint from just before the decay phase (`pre_decay.pt`, step 3,507) is on the base model repo. It holds the weights and the AdamW state, so you can load both into your own training loop and keep pretraining on new data without re-warming. (The repo's `--resume_from` only accepts the original packed data, which is not published.)

## Benchmarks

EleutherAI lm-evaluation-harness 0.4.13, run through [eval_suite.py](eval_suite.py). Raw results are in [evals/](evals/). For the SFT model, GSM8K and MATH-500 prompts were wrapped in the chat format. HumanEval and MBPP ran as plain code completions for both models, since that is what those prompts are.

| Task | Shots | Base | SFT | Random |
|---|---|---|---|---|
| MMLU | 5 | 25.2 | 25.6 | 25 |
| ARC-Easy (acc_norm) | 0 | 44.9 | 44.7 | 25 |
| ARC-Challenge (acc_norm) | 0 | 25.1 | 25.3 | 25 |
| HellaSwag (acc_norm) | 0 | 31.2 | 31.5 | 25 |
| PIQA (acc_norm) | 0 | 62.2 | 62.4 | 50 |
| WinoGrande | 0 | 49.6 | 50.9 | 50 |
| BoolQ | 0 | 62.2 | 62.0 | 62.2 (majority) |
| OpenBookQA (acc_norm) | 0 | 29.0 | 29.0 | 25 |
| GSM8K (flexible) | 5 | 1.7 | 2.0 | 0 |
| MATH-500 | 4 | 1.8 | 3.6 | 0 |
| HumanEval pass@1 | 0 | 6.1 | 6.7 | 0 |
| MBPP pass@1 | 3 | 1.4 | 1.6 | 0 |

Read these with care:

- **Contamination filter:** training data was filtered for 13-word overlaps with the GSM8K, MATH, MATH-500, HumanEval, MBPP and HellaSwag evaluation sets. MMLU, ARC, PIQA, WinoGrande, BoolQ and OpenBookQA were **not** filtered.
- **Where it beats random:** clearly on ARC-Easy, HellaSwag, PIQA and OpenBookQA. MMLU, ARC-Challenge, WinoGrande and BoolQ are at chance level.
- **Published rows in the image** come from each model's card or paper, often with different harnesses and shot counts. Treat them as context, not an exact ranking.

## Limitations

This is a small model trained on very little data. It writes fluent text but gets facts and arithmetic wrong often. Asked "What is 2 + 2?", the SFT model reasoned its way to 6. Its context window is 1,024 tokens. It had no safety tuning beyond what is in the public SFT data, so do not use it for anything that matters. It is a research and learning artifact.

## Repo layout

| Path | What |
|---|---|
| `model.py` | The transformer |
| `tokenizer.py`, `cl32k.tiktoken` | Tokenizer and chat format |
| `collect.py`, `mixture.py`, `data.py` | Streams the Hub datasets, filters, packs and loads token shards |
| `train.py` | Pretraining and SFT trainer (WSD schedule, resumable) |
| `modal_app.py`, `budget.py` | Modal jobs with a hard per-stage budget |
| `eval_suite.py`, `evaluate.py`, `hellaswag.py` | Benchmarks |
| `sample.py`, `chat.py` | Generation and a terminal chat |
| `export_hf.py`, `verify_hf.py`, `export_gguf.py` | Converts checkpoints to Hugging Face Llama format and checks the result matches the original |
| `release.py`, `upload_hf.py` | Modal jobs that filled the missing benchmarks, exported both models and push them to the Hub |
| `hf/`, `space/` | Model cards for the Hub repos and the Gradio demo |
| `bench_card.py`, `report.py` | Benchmark image and HTML report |
| `research/` | Architecture, tokenizer and data experiments run before training |
| `docs/pipeline.md` | Detailed reference for the data pipeline and Modal stages |
| `logs/` | Training curves and the data manifest |
| `evals/` | Raw benchmark results |
| `test_*.py` | Offline tests with generated data, no downloads needed |

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python -B -m unittest test_budget test_pipeline test_collect test_eval
```

The full run needs a Modal account and a Hugging Face token stored as a Modal secret named `huggingface-secret`. Stage by stage: `prepare_data_retry2` (collects and packs the data on Modal, nothing is downloaded locally), `smoke_test`, `train`, `sft`, `eval_base`, `eval_sft`. See [docs/pipeline.md](docs/pipeline.md). The budget guard in `budget.py` refuses to start a stage that has already run, so set your own stage names and amounts first.

## License

Code and weights are released under [Apache 2.0](LICENSE). The tokenizer ranks come from tiktoken ([MIT](TIKTOKEN-LICENSE.txt)). The training data comes from openly licensed datasets listed in [DATA_CREDITS.md](DATA_CREDITS.md), which also covers their attribution terms.
