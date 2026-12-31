# Pipeline reference

How the data was collected and packed, and how training, fine-tuning and evaluation ran on Modal. This was the project README during the run. The training path uses full-precision parameters and bf16 autocast on CUDA.

| Preset | Architecture | Tokenizer |
|---|---|---|
| `349m` (default) | 349,105,152 parameters, 29 layers, width 1,024, 16 query heads sharing 4 key/value heads, SwiGLU width 2,688 | cl32k-v1 |
| `tiny-gqa` | Two layers for local tests, same data format | cl32k-v1 |
| `350m`, `125m`, `tiny` | Original comparison models | GPT-2 |

The new presets share input and output embeddings, use RoPE and RMSNorm, and support 1,024 tokens. Generation caches keys and values until the context fills. The original experiments are in [research](research/FINDINGS.md). The experimental spelling cache stays separate from the trainer.

## Budget safeguards

Run `python3 budget.py` locally to inspect the allocation, timeouts and cost calculations from [Modal pricing](https://modal.com/pricing). These are configured ceilings and estimates. GPU throughput remains unmeasured.

The plan allocates $24.70, including $1.42 for SFT. The $3.32 interruption reserve and $1.98 buffer are unavailable to jobs. Base training has a four-hour window and SFT has a 17-minute window, each including a three-minute allowance for saving. No stage can request extra hours or draw from another stage.

Before each paid command, check the remaining credits, accumulated usage, and [Modal billing limits](https://modal.com/docs/guide/budgets). Confirm the expected cost and obtain approval separately. For a dedicated unused workspace with the full credits, use a workspace usage limit no higher than the planned allocation and a zero out-of-pocket spend limit. Existing usage and other jobs count too. Startup, image building, storage, extra containers and timeout overrun can incur costs outside the Python timer.

Each stage is reserved once in this Modal environment. A failed invocation retains its reservation. The guard runs inside the worker, so even a rejected invocation can incur startup costs. Review usage before authorizing any replacement. Keep the budget records in the Dict and Volume intact.

## Offline check

Use Python 3.12 with PyTorch, NumPy and tiktoken. The full dependency list also supports Modal and the legacy downloader. The test suite uses generated text and small CPU models. It writes new artifacts under `.bench-local/` and prints the fixture directory. No account or downloads are needed for the tests once dependencies are available.

```bash
python -B budget.py
python -B -m unittest -v test_budget test_pipeline test_collect
```

The pipeline test forces an interruption and compares every final weight with an uninterrupted control. It checks role masks, both training phases, fine-tuning, generation, grouped attention, shard hashes and scoring. Modal state is simulated. Local smoke checkpoints prove the mechanics only.

## Data collection

`collect.py` streams the selected Hugging Face datasets inside the Modal `prepare_data` job. Nothing is downloaded on the laptop. Every source is pinned to a revision. Each row feeds at most one output, in the order validation, SFT, annealing, foundation, so the phases are disjoint by construction. Rows are dropped and counted when they fail the packer's validators, exceed the line limit, or share a 13-word span with GSM8K, MATH, MATH-500, HumanEval, MBPP or HellaSwag. Long chats are cut at the last assistant turn that fits one SFT row. Sources within a slot are interleaved by their planned shares. The job packs and verifies on container disk, then copies the shards, `provenance.json` and finally `meta.json` to the Volume. No near-duplicate filtering is performed.

| Slot | Sources (share within slot) | License |
|---|---|---|
| web, SFT replay | FineWeb-Edu sample-10BT | ODC-By |
| synth | Cosmopedia v2 (SmolLM corpus) | ODC-By |
| textbooks | Cosmopedia openstax 30, stanford 64, khanacademy 6 | Apache 2.0 |
| code | Common Pile Stack v2 Edu, edu score 3+: Python 50, C/C++ 12, JS/TS 12, Java 8, Markdown 6, Go/Rust 6, Shell 3, C#/PHP/Ruby/Swift 3 | per file, permissive |
| exercises | OpenCoder annealing algorithmic 35, synthetic QA 35, snippets 30. SFT: self-oss-instruct 50, OpenCoder educational instruct 50 | ODC-By, MIT |
| math | FineMath 4+ | ODC-By |
| program_math | OpenMathReasoning TIR 80, NuminaMath-TIR 12, OpenMathInstruct-1 code solutions (8 per problem) 8. SFT: NuminaMath-TIR | CC-BY-4.0, Apache 2.0, NVIDIA |
| chat | SmolTalk Magpie-Ultra 80, rewrite 10, summarize 10. SFT adds everyday conversations | Apache 2.0 |
| constraints | smol-constraints 60, Tulu 3 persona instruction following 40 | Apache 2.0, ODC-By |
| tools | SmolTalk APIGen 80K | CC-BY-4.0 |

Free local checks read only Hub metadata, parquet footers and first lines. `research/sources/` holds the tokenizer and preview-row measurements.

```bash
python collect.py --plan --tokens 3000000000
python collect.py --check
python -B -m unittest -v test_collect
```

## Data inputs

The packer below can also consume your own curated UTF-8 JSONL files in `sources/`. Mix percentages refer to packed sequence slots. SFT includes prompt and padding positions in the slot counts. The manifest reports actual supervised targets.

| File under each directory | foundation/ | anneal/ | sft/ |
|---|---:|---:|---:|
| web.jsonl | 46% | 22% | |
| synth.jsonl | 12% | 8% | |
| textbooks.jsonl | 7% | 5% | |
| code.jsonl | 18% | 18% | |
| exercises.jsonl | 2% | 15% | 20% |
| math.jsonl | 8% | 10% | |
| program_math.jsonl | 5% | 12% | 15% |
| chat.jsonl | 2% | 10% | 45% |
| constraints.jsonl | | | 8% |
| tools.jsonl | | | 7% |
| replay.jsonl | | | 5% |

Use disjoint selections per phase. Supply `sources/validation.jsonl` for pretraining and `sources/sft/validation.jsonl` for SFT. Pretraining accepts text or messages. SFT requires messages except for replay, which should contain plain text. Examples of the two row formats follow.

```jsonl
{"text":"A short educational passage."}
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
```

A conversation may start with a system message. Alternate user and assistant messages and end with the assistant. Split long conversations upstream. Each must fit one input window plus the shifted label. Assistant text and its end marker contribute to the SFT loss. Replay uses ordinary next-token loss. The packer filters exact normalized duplicates with a disk-backed SQLite index. Validation claims examples first. Only annealing exercises can repeat during packing, up to three passes.

```bash
python mixture.py --source sources --out data/mixed-v1 --tokens 2500000000 --sft-unique 25000000
python mixture.py --verify --out data/mixed-v1
```

The token counts are capacity settings. The packer rounds down to complete groups of 100 rows. It writes separate foundation, annealing and SFT shards, then publishes `meta.json` last. Use an unused output directory for every build. The SQLite index is local bookkeeping. Stage only the manifest and the binary shard directories on the Volume. The loader requires the same tokenizer, rank digest and sequence length. Use `--sft-unique 0` to prepare pretraining alone.

The rank file contains entries 0 through 32,766 from [cl100k_base](https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken). The custom encoding uses 32,767 as the end marker. See [tiktoken](https://github.com/openai/tiktoken) and [license](TIKTOKEN-LICENSE.txt). Existing GPT-2 shards require the original presets and `prepare_data.py`.

## Training and evaluation

For a small local check against packed data, use these commands with the matching sequence length. Keep full training off a memory-constrained laptop.

```bash
python train.py --preset tiny-gqa --data_dir data/mixed-v1 --out_dir runs/check --device cpu --micro_batch 1 --grad_accum 1 --max_steps 10 --warmup_steps 1 --eval_batches 1 --sample_every 0
python train.py --preset tiny-gqa --data_dir data/mixed-v1 --out_dir runs/check-sft --sft_from runs/check/final_model.pt --device cpu --micro_batch 1 --grad_accum 1 --max_steps 4 --warmup_steps 1 --lr 0.00003 --eval_batches 1 --sample_every 0
python sample.py --ckpt runs/check-sft/final_model.pt --chat --prompt "What is 2 + 2?" --temperature 0 --max_new_tokens 16
```

Pretraining switches from the foundation mix to annealing at 80% progress. The earlier of data capacity and wall time limits training. The trainer saves the phase offset, clock, optimizer and data manifest fingerprint in `latest.pt`. SFT starts in a separate run directory with a new optimizer and a maximum of two passes by default. Use the same settings and output directory to resume a local run.

For offline evaluation, supply JSONL rows such as `{"group":"math","prompt":"2+2?","answer":"4","chat":true}` or `{"group":"prose","text":"Held-out text."}`. Greedy exact match compares the entire answer. No generated code is executed. The separate HellaSwag evaluator expects the standard four-ending JSONL schema. A missing HellaSwag file triggers its downloader.

```bash
python evaluate.py --ckpt runs/check-sft/final_model.pt --input heldout.jsonl
python hellaswag.py --ckpt runs/check/final_model.pt --data hellaswag_val.jsonl
```

## Modal launch order

Each invocation needs its own cost review and approval. These are separate steps. Never launch them as a batch.

| Stage | Input and result |
|---|---|
| `prepare_data_retry2` | Two earlier prep attempts failed and keep their records. CPU only, 8 cores for up to 98 minutes. Collection stops at half time and keeps what it has. Collects 3.0B pretraining and 25M SFT slot tokens into `/vol/data/mixed-v1`. Needs a Modal secret named `huggingface-secret` with key `HF_TOKEN`. Refuses to start if the folder exists. |
| `smoke_test` | Pilot on the mixed shards. Inspect loss, memory, throughput and actual charges before training. |
| `train` | Use detached mode after approval. Requires a matching pilot microbatch and manifest. Writes `/vol/runs/349m`. |
| `sft` | Requires completed base weights and the SFT split. Writes `/vol/runs/349m-sft`. |
| `eval_hellaswag`, `generate` | Default to the base checkpoint. Use run name `349m-sft` for the instruction model. |

The CLI target format is `modal run modal_app.py::stage_name`. A preemption restart of the same training or SFT call reuses the original deadline. Other stages stop after an interruption. Review billing before replacing a failed job.
