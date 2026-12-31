# Local architecture and tokenizer experiments

**Keep the 24-layer baseline as a control. Compare it with a 29-layer, 349.1M candidate.** The candidate uses width 1,024, 16 query heads, 4 key/value heads, head width 64, SwiGLU width 2,688, RoPE, RMSNorm, tied embeddings and a 32,768-entry vocabulary. Shrinking the vocabulary frees 17,956,864 parameters. Sharing keys and values across groups of heads frees another 37,748,736 across the original 24 blocks. Five extra blocks use 54,405,120.

These experiments test cost and correctness. No model learned real code or language here. There is no evidence yet of better coding accuracy. The original seven Python files and data pipeline are unchanged.

## Which tokenizer is worth testing?

| Encoding | Tokens in seven Python files | README tokens | Change on Python vs GPT-2 |
|---|---:|---:|---:|
| GPT-2 equivalent, r50k | 19,047 | 2,338 | reference |
| p50k_base | 15,006 | 2,331 | −21.2% |
| GPT-style 32K with space runs | 15,563 | 2,410 | −18.3% |
| Custom cl prefix 16K | 13,236 | 2,374 | −30.5% |
| **Custom cl prefix 32K** | **12,220** | **2,221** | **−35.8%** |
| Custom cl prefix 48K | 11,827 | 2,141 | −37.9% |

All files round-tripped byte for byte as UTF-8 text with the tested encodings. The 32K candidate takes the first 32,767 merge ranks of cl100k_base, uses its text splitting pattern, and assigns 32,767 to end-of-text. It is a custom encoding. The standard cl100k_base has a different vocabulary and cannot be stored directly as uint16. The 48K variant saved just 393 more Python tokens than 32K, at the cost of 16.8M extra tied weights at width 1,024. The stock p50k_base is a simpler fallback that fits the current padded vocabulary.

The comparison covers one coding style and one technical README. It cannot estimate general prose compression. Before tokenizing the corpus, compare the finalists on held-out code, prose and math with identical source bytes. Measure bytes per token, exact round trips, truncation and encoding speed. For trained models compare **validation bits per byte** and held-out coding results at equal compute. Per-token losses across different tokenizers are misleading. [Tokenizer ablations for code](https://arxiv.org/abs/2402.01035) motivate checking both compression and accuracy.

**Compatibility issues.** Tokenizer choice must be recorded with shards and checkpoints and shared by training, generation and evaluation. The current preparation skip check only considers token count. Even p50k needs fresh tokenization to save space. Reserve any required special tokens before finalizing the vocabulary. Mask padded IDs before selecting tokens. The current model can sample 47 IDs outside GPT-2. I reproduced a tiktoken KeyError at 50,257 and 50,303, without observing an actual failed training run.

## Architecture and memory

| Configuration | Parameters | One block at 128 tokens | One block at 1,024 tokens | Calculated bf16 KV cache |
|---|---:|---:|---:|---:|
| Current, 24 layers, 16/16 heads | 350.41M | 13.48 ms | 93.52 ms | 96 MiB |
| 28 layers, 16/4 heads, FFN 2,624 | 350.68M | 11.38 ms | 71.52 ms | 28 MiB |
| 32 layers, width 960, 15/5 heads, FFN 2,432 | 351.13M | 8.87 ms | 67.04 ms | 40 MiB |
| 29 layers, 16/4 heads, FFN 2,688, 32K | 349.11M | 11.66 ms | 76.12 ms | 29 MiB |

Block timings cover forward and backward for a single sequence. The 29-layer row uses the identical block from the GQA_only test. There are more serial blocks in a deeper model. **No full-model speedup was established.** Timing varied between processes. For example, the current long block took 78 to 94 ms. KV figures are storage arithmetic for one 1,024-token sequence with two bytes per element, excluding other allocations. The project currently has no KV cache.

All four configurations passed a forward and backward check with random initialization and 32 synthetic tokens. To keep memory low, replay.py recreates each layer from its seed in reverse order for backpropagation, verifies its activations, and combines the two tied-weight gradients. The method matched the ordinary tiny model's loss and every parameter gradient. The largest full-size replay peaked at 776 MiB. This does not test a full resident model, optimizer update, MPS, bf16, compilation, or a real GPU.

[MobileLLM](https://proceedings.mlr.press/v235/liu24ce.html) motivates deeper networks and grouped-query attention at small sizes. [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/main/config.json) uses 32 layers, width 960 and 15/5 heads. Its training scale differs substantially from this project. Neither source establishes that a deeper network wins within this budget.

## Training and inference timings

| Tiny model, 512 tokens per update | CPU tokens/s | Peak process memory |
|---|---:|---:|
| Current | 5,234 | 1,091 MiB |
| Combined SwiGLU gate and up projection | 5,708 | 1,090 MiB |
| Two half-sized microbatches | 5,049 | 729 MiB |
| Chunked linear cross-entropy | 5,014 | 721 MiB |
| Smaller vocabulary, same tiny body | 7,513 | 851 MiB |

Each training test used AdamW, clipping, synthetic inputs and a repeated batch to check learning. The smaller vocabulary also makes the tiny model smaller. It changes the prediction task. Its speedup will not transfer directly to a 350M model. In isolation at width 1,024 and 256 positions, output projection, loss and backward took 65.75 ms for 50,304 entries and 43.26 ms for 32,768.

**First memory experiment.** At microbatch 32 and length 1,024, one full logits tensor is 3.07 GiB in bf16 and 6.14 GiB in fp32. These are tensor sizes, not a prediction of peak VRAM. The training loop binds logits to the variable _ until the next assignment. A loss-only path could avoid holding that output. Start with a smaller microbatch at the same effective batch before adding complexity. The half-batch and chunked approaches had similar CPU memory and speed. [PyTorch chunked cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.linear_cross_entropy.html) has compilation caveats. Check the actual CUDA path before adopting it. Consider a separate [effective batch study](https://arxiv.org/abs/2507.07101) with retuned learning rate and warmup, since changing accumulation also changes updates per token.

**Generation.** On the tiny model, caching keys and values reduced median time for a 128-token prompt plus 64 greedy predictions from 233.88 to 94.67 ms (2.47x). Both paths masked invalid IDs and generated identical token IDs. Maximum absolute difference in valid logits was 0.00000084. This test uses one sequence within the context limit. It does not test rolling windows or stochastic sampling.

## What would decide the final choice?

1. Select a tokenizer on a representative held-out sample before writing shards. Keep the raw comparison text separate from training.
2. Isolate the effect of depth by comparing the 24-layer and 29-layer bodies at the same tokenizer and equal compute. Record parameter counts, since shrinking the baseline vocabulary reduces its size. Use both validation bits per byte and unseen executable tasks. Keep the current model as a separate reference.
3. For any later authorized GPU test, compare synchronized steady-state tokens/s, peak allocated and reserved VRAM, time spent compiling, end-to-end bytes/s, and cost including evaluation and saving. The current smoke test uses the last logging interval and a fixed overhead assumption. The training timer excludes final evaluation, sampling and checkpoint work after the loop. It cannot enforce a dollar ceiling. [PyPI lists the Python 3.12 Linux wheel](https://pypi.org/project/torch/2.16.0/#files) for the pinned version. Installation on Modal remains untested.

## Reproduction notes

Local macOS arm64, Python 3.12.11, PyTorch 2.15.0, tiktoken 0.14.0, CPU fp32, two compute threads. The sandbox blocked installing packages, so the probes imported already installed libraries read-only. No downloaded datasets, pretrained weights or Modal calls. A watchdog sampled process peak RSS, free plus file-backed and speculative pages, and elapsed time. Its stop thresholds were 1,200 MiB RSS, 3 GiB of that system memory proxy and 120 seconds. This is a precaution, not a hard memory limit.

From the project root with those packages available, run each probe separately. The guard expects macOS. For the extended tokenizer comparison supply the two local rank files in the order shown. Both are checked against hashes from [tiktoken](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py). The r50k table extracted from p50k matched the official hash.

```sh
python -B research/token_probe.py /path/to/p50k_base.tiktoken /path/to/cl100k_base.tiktoken
python -B research/probe.py check
python -B research/probe.py blocks
python -B research/probe.py long
python -B research/probe.py baseline
python -B research/probe.py packed
python -B research/probe.py chunk
python -B research/probe.py accum
python -B research/probe.py v32
python -B research/replay.py tiny
python -B research/replay.py current
python -B research/replay.py GQA_28
python -B research/replay.py GQA_32
python -B research/replay.py GQA_29_32k
python -B research/head.py 50304
python -B research/head.py 32768
python -B research/decode.py
```

Raw JSON files sit beside the scripts. Training and block tables use the median of three process medians. Each process had two timed-loop warmup calls followed by seven measured iterations for training, nine for short blocks and five for long blocks. Training also records initial and final steps outside that loop. Head and decoding results use a single process each, with seven and five measured iterations respectively. The runs were sequential on a shared laptop, so small differences may be noise.
