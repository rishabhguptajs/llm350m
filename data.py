"""
Token shard loader.

Shards are flat uint16 files of GPT-2 token ids written by prepare_data.py:
  <data_dir>/train_000000.bin, train_000001.bin, ...
  <data_dir>/val_000000.bin

Training sampling: the whole train set is cut into fixed windows of (seq_len + 1)
tokens, the window ids are shuffled once with a fixed seed, and step i always
reads the same windows. That gives:
  - no repeated data until the set is exhausted (then a new permutation = epoch 2)
  - exact resume after preemption: only the step counter is needed
"""

import glob
import os

import numpy as np
import torch


class ShardedDataset:
    def __init__(self, data_dir: str, split: str, seq_len: int, seed: int = 1337):
        self.paths = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin")))
        if not self.paths:
            raise FileNotFoundError(f"No {split}_*.bin shards in {data_dir}. Run prepare_data first.")
        self.seq_len = seq_len
        self.window = seq_len + 1
        self.shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.paths]
        counts = np.array([len(s) // self.window for s in self.shards], dtype=np.int64)
        self.cum = np.concatenate([[0], np.cumsum(counts)])
        self.n_windows = int(self.cum[-1])
        self.n_tokens = int(sum(len(s) for s in self.shards))
        self.seed = seed
        self._perm_epoch = -1
        self._perm = None
        if self.n_windows == 0:
            raise ValueError(f"{split} shards are smaller than one window of {self.window} tokens")

    def _window(self, wid: int) -> np.ndarray:
        shard = int(np.searchsorted(self.cum, wid, side="right") - 1)
        off = (wid - self.cum[shard]) * self.window
        return self.shards[shard][off: off + self.window]

    def _perm_for_epoch(self, epoch: int):
        if epoch != self._perm_epoch:
            rng = np.random.default_rng(self.seed + epoch)
            self._perm = rng.permutation(self.n_windows)
            self._perm_epoch = epoch
        return self._perm

    def get_batch(self, global_index: int, batch_size: int):
        """Batch number `global_index` (counted in micro-batches since step 0)."""
        start = global_index * batch_size
        rows = []
        for j in range(batch_size):
            k = start + j
            epoch, pos = divmod(k, self.n_windows)
            wid = int(self._perm_for_epoch(epoch)[pos])
            rows.append(self._window(wid))
        arr = torch.from_numpy(np.stack(rows).astype(np.int64))
        return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()

    def get_eval_batch(self, i: int, batch_size: int):
        """Deterministic, unshuffled windows for validation (same every eval)."""
        rows = [self._window((i * batch_size + j) % self.n_windows) for j in range(batch_size)]
        arr = torch.from_numpy(np.stack(rows).astype(np.int64))
        return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()


class PackedDataset(ShardedDataset):
    """Each physical row has a shifted target and optionally masked labels."""
    def _batch(self, rows):
        a = torch.from_numpy(np.stack(rows).astype(np.int64))
        x = (a[:, :-1] & 32767).contiguous()
        y = a[:, 1:].contiguous()
        y.masked_fill_(y >= 32768, -100)
        return x, y

    def get_batch(self, global_index, batch_size):
        start = global_index * batch_size
        # Shuffle whole groups so each complete 100-row group retains its mix.
        rows = []
        for i in range(start, start + batch_size):
            epoch, pos = divmod(i, self.n_windows)
            if self._perm_epoch != epoch:
                self._perm = np.random.default_rng(self.seed + epoch).permutation(self.n_windows // 100)
                self._perm_epoch = epoch
            block, within = divmod(pos, 100)
            rows.append(self._window(int(self._perm[block])*100 + within))
        return self._batch(rows)

    def get_eval_batch(self, i, batch_size):
        return self._batch([self._window((i*batch_size+j) % self.n_windows) for j in range(batch_size)])


def packed_data(cfg, sft):
    from pathlib import Path
    import json
    import hashlib
    from tokenizer import NAME, DIGEST

    root = Path(cfg.data_dir)
    raw = (root / "meta.json").read_bytes()
    meta = json.loads(raw)
    if (meta.get("format"), meta.get("tokenizer"), meta.get("ranks"), meta.get("seq_len")) != (
            1, NAME, DIGEST, cfg.seq_len):
        raise ValueError("Packed data format, tokenizer or context mismatch")

    def read(part, split, info):
        ds = PackedDataset(root / part, split, cfg.seq_len, cfg.seed)
        if ds.n_windows != info["rows"] or ds.n_tokens != ds.window * ds.n_windows:
            raise ValueError(f"Incomplete shards in {part}/{split}")
        if split == "train" and ds.n_windows % 100:
            raise ValueError("Incomplete source group")
        return ds

    parts = ["sft"] if sft else ["foundation", "anneal"]
    train = {k: read(k, "train", meta["phases"][k]) for k in parts}
    key = "sft" if sft else "pretrain"
    val = read(key, "val", meta["validation"][key])
    return train, val, hashlib.sha256(raw).hexdigest()
