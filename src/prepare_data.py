"""
Download FineWeb-Edu (sample-10BT), tokenize with the GPT-2 BPE, write uint16 shards.
This is the data path for the original GPT-2-vocab "350m" preset. The released 32K
model is trained on shards from collect.py and mixture.py instead.

Output (in --out_dir):
  val_000000.bin            first --val_tokens tokens (held out)
  train_000000.bin, ...     --shard_tokens tokens each, until --max_tokens
  meta.json                 counts, tokenizer, source

Every document is prefixed with <|endoftext|> (id 50256) so the model learns document boundaries.

Locally (tiny sample for a smoke test, needs `pip install datasets`):
  python src/prepare_data.py --out_dir data/local --max_tokens 20000000 --val_tokens 1000000 --stream
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

REPO = "HuggingFaceFW/fineweb-edu"
SUBSET_PREFIX = "sample/10BT/"
STREAM_CONFIG = "sample-10BT"

_enc = None


def _init_worker():
    global _enc
    import tiktoken
    _enc = tiktoken.get_encoding("gpt2")


def tokenize_chunk(texts) -> np.ndarray:
    """Tokenize a list of documents into one flat uint16 array, each doc prefixed with EOT."""
    out = []
    for t in texts:
        out.append(_enc.eot_token)
        out.extend(_enc.encode_ordinary(t))
    arr = np.asarray(out, dtype=np.uint32)
    assert arr.max() < 2**16
    return arr.astype(np.uint16)


def batched(it, docs_per_chunk, chunks_per_batch):
    """Group the document stream into bounded batches so memory stays flat
    (Pool.imap would read the whole dataset ahead into RAM)."""
    batch, chunk = [], []
    for t in it:
        chunk.append(t)
        if len(chunk) == docs_per_chunk:
            batch.append(chunk)
            chunk = []
            if len(batch) == chunks_per_batch:
                yield batch
                batch = []
    if chunk:
        batch.append(chunk)
    if batch:
        yield batch


class ShardWriter:
    def __init__(self, out_dir, val_tokens, shard_tokens, max_tokens):
        self.out_dir = out_dir
        self.val_tokens = int(val_tokens)
        self.shard_tokens = int(shard_tokens)
        self.max_tokens = int(max_tokens)  # train tokens target (val excluded)
        self.split = "val"
        self.shard_idx = 0
        self.buf = np.empty(self.val_tokens, dtype=np.uint16)
        self.fill = 0
        self.train_written = 0
        self.val_written = 0
        self.done = False

    def _flush(self):
        name = f"{self.split}_{self.shard_idx:06d}.bin"
        path = os.path.join(self.out_dir, name)
        self.buf[: self.fill].tofile(path)
        if self.split == "val":
            self.val_written += self.fill
            print(f"  wrote {name} ({self.fill/1e6:.1f}M tokens)", flush=True)
            self.split, self.shard_idx = "train", 0
        else:
            self.train_written += self.fill
            self.shard_idx += 1
            print(f"  wrote {name} ({self.fill/1e6:.1f}M tokens, train total {self.train_written/1e9:.3f}B)", flush=True)
        if self.train_written >= self.max_tokens:
            self.done = True
            return
        remaining = self.max_tokens - self.train_written
        self.buf = np.empty(min(self.shard_tokens, remaining), dtype=np.uint16)
        self.fill = 0

    def add(self, toks: np.ndarray):
        while len(toks) and not self.done:
            space = len(self.buf) - self.fill
            take = min(space, len(toks))
            self.buf[self.fill: self.fill + take] = toks[:take]
            self.fill += take
            toks = toks[take:]
            if self.fill == len(self.buf):
                self._flush()

    def close(self):
        if not self.done and self.fill > 0:
            self._flush()


def iter_parquet_texts(cache_dir):
    """Yield documents file by file. Files are fetched lazily, so we only download what we need."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(SUBSET_PREFIX) and f.endswith(".parquet"))
    print(f"found {len(files)} parquet files in {REPO}/{SUBSET_PREFIX}", flush=True)
    for fname in files:
        t = time.time()
        local = hf_hub_download(REPO, fname, repo_type="dataset", cache_dir=cache_dir)
        print(f"downloaded {fname} in {time.time()-t:.0f}s", flush=True)
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(columns=["text"], batch_size=4096):
            yield from batch.column(0).to_pylist()


def iter_stream_texts():
    from datasets import load_dataset
    ds = load_dataset(REPO, name=STREAM_CONFIG, split="train", streaming=True)
    for row in ds:
        yield row["text"]


def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data")
    p.add_argument("--max_tokens", type=float, default=7.5e9, help="train tokens to write")
    p.add_argument("--val_tokens", type=float, default=10e6)
    p.add_argument("--shard_tokens", type=float, default=100e6)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--cache_dir", default=None, help="where raw parquet files are downloaded")
    p.add_argument("--stream", action="store_true", help="stream via `datasets` (good for small local samples)")
    a = p.parse_args(args)

    os.makedirs(a.out_dir, exist_ok=True)
    meta_path = os.path.join(a.out_dir, "meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if meta.get("train_tokens", 0) >= a.max_tokens:
            print(f"Data already prepared in {a.out_dir}: {meta}")
            return meta

    texts = iter_stream_texts() if a.stream else iter_parquet_texts(a.cache_dir)
    writer = ShardWriter(a.out_dir, a.val_tokens, a.shard_tokens, a.max_tokens)
    t0 = time.time()
    n_docs = 0
    last_report = 0
    with Pool(a.workers, initializer=_init_worker) as pool:
        for batch in batched(texts, docs_per_chunk=256, chunks_per_batch=a.workers * 4):
            for toks in pool.map(tokenize_chunk, batch):
                writer.add(toks)
                if writer.done:
                    break
            n_docs += sum(len(c) for c in batch)
            if writer.done:
                break
            if n_docs - last_report >= 200_000:
                last_report = n_docs
                done = writer.train_written + writer.fill
                rate = done / max(time.time() - t0, 1)
                print(f"  {n_docs:,} docs | {done/1e9:.2f}B train tokens | {rate/1e6:.1f}M tok/s", flush=True)
    writer.close()

    meta = {
        "source": f"{REPO}/{SUBSET_PREFIX}",
        "tokenizer": "gpt2 (tiktoken)",
        "eot_token": 50256,
        "dtype": "uint16",
        "train_tokens": writer.train_written,
        "val_tokens": writer.val_written,
        "docs": n_docs,
        "seconds": round(time.time() - t0),
    }
    json.dump(meta, open(meta_path, "w"), indent=2)
    print("done:", meta)
    return meta


if __name__ == "__main__":
    main()
