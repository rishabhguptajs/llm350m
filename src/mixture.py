"""Pack local JSONL into bounded, reproducible training shards for the 32K model."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import unicodedata

import numpy as np

from tokenizer import NAME, DIGEST, chat_tokens, encoding

MIX = {
    "foundation": dict(web=46, synth=12, textbooks=7, code=18, exercises=2,
                       math=8, program_math=5, chat=2),
    "anneal": dict(web=22, synth=8, textbooks=5, code=18, exercises=15,
                   math=10, program_math=12, chat=10),
    "sft": dict(chat=45, exercises=20, program_math=15, constraints=8, tools=7, replay=5),
}
IGNORE = 1 << 15
ROW_GROUP = 100
MAX_LINE = 4 * 1024 * 1024


def examples(path):
    with path.open("rb") as f:
        line_no = 0
        while line := f.readline(MAX_LINE + 1):
            line_no += 1
            if len(line) > MAX_LINE:
                raise ValueError(f"Line too large at {path}:{line_no}")
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or ("messages" in row) == ("text" in row):
                    raise ValueError(f"Expected text or messages at {path}:{line_no}")
                yield row


def batches(path, size):
    batch = []
    for item in enumerate(examples(path)):
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


BATCH = 256
THREADS = min(8, os.cpu_count() or 1)


def pack(path, width, enc, db, stats, *, assistant_only=False, passes=1):
    """One extra input token per row. High bit marks ignored targets on disk.
    Text rows are tokenized in threaded batches; rows are still claimed and emitted one at a time, in order."""
    pending = []
    for epoch in range(passes):
        for batch in batches(path, BATCH):
            texts = [row["text"] for _, row in batch if "messages" not in row and isinstance(row.get("text"), str)]
            encoded = iter(enc.encode_ordinary_batch(texts, num_threads=THREADS) if texts else ())
            for pos, row in batch:
                is_chat = "messages" in row
                if is_chat:
                    tokens, mask = chat_tokens(enc, row["messages"])
                    content = json.dumps([(m["role"], m["content"]) for m in row["messages"]],
                                         ensure_ascii=False)
                else:
                    content = row["text"]
                    if assistant_only or not isinstance(content, str) or not content.strip():
                        raise ValueError(f"{path} needs nonempty {'messages' if assistant_only else 'text'}")
                    tokens = next(encoded) + [enc.eot_token]
                key = hashlib.sha256(unicodedata.normalize("NFC", content.strip()).encode()).digest()
                owner = (str(path), pos)
                if epoch == 0:
                    if not db.execute("INSERT OR IGNORE INTO seen VALUES (?,?,?)", (key, *owner)).rowcount:
                        stats["duplicates"] += 1
                        continue
                elif db.execute("SELECT file, pos FROM seen WHERE hash=?", (key,)).fetchone() != owner:
                    continue
                if assistant_only:
                    tokens = [v if keep else v | IGNORE for v, keep in zip(tokens, mask)]
                stats["records"] += 1
                if assistant_only:
                    if len(tokens) > width:
                        raise ValueError(f"Chat exceeds {width} tokens at {path}, record {pos+1}")
                    if len(pending) + len(tokens) > width:
                        yield pending + [enc.eot_token | IGNORE] * (width - len(pending))
                        pending = []
                    pending.extend(tokens)
                else:
                    pending.extend(tokens)
                    end = len(pending) // width * width
                    for i in range(0, end, width):
                        yield pending[i:i+width]
                    pending = pending[end:]
    if assistant_only and pending:
        yield pending + [enc.eot_token | IGNORE] * (width - len(pending))


def write_rows(folder, split, rows, width, max_rows=50_000):
    folder.mkdir(exist_ok=True)
    count = targets = 0
    digest = hashlib.sha256()
    stream = None
    try:
        for values in rows:
            if count % max_rows == 0:
                if stream:
                    stream.close()
                stream = (folder / f"{split}_{count//max_rows:06d}.bin").open("xb")
            a = np.asarray(values, dtype="<u2")
            if a.shape != (width,):
                raise ValueError("Incomplete training window")
            targets += int((a[1:] < IGNORE).sum())
            stream.write(a)
            digest.update(a)
            count += 1
            if count % 100_000 == 0:
                print(f"  packed {folder.name}/{split}: {count:,} rows", flush=True)
    finally:
        if stream:
            stream.close()
    if count == 0:
        raise ValueError(f"No complete rows in {folder}/{split}")
    return dict(rows=count, targets=targets, sha256=digest.hexdigest())


def build(source, out, tokens=2_500_000_000, sft_unique=25_000_000, seq_len=1024, seed=1234):
    """Pack the foundation, annealing and SFT splits. Never reuse a partial build."""
    source, out = Path(source), Path(out)
    if not 8 <= seq_len <= 1024 or tokens <= 0 or sft_unique < 0:
        raise ValueError("Invalid sequence length or token allocation")
    groups = {"foundation": tokens * 4 / 5, "anneal": tokens / 5}
    if sft_unique:
        groups["sft"] = sft_unique
    required = [source / "validation.jsonl"]
    if sft_unique:
        required.append(source / "sft" / "validation.jsonl")
    required += [source / phase / f"{key}.jsonl" for phase in groups for key in MIX[phase]]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))
    sizes = {k: int(t // (seq_len * ROW_GROUP)) for k,t in groups.items()}
    if min(sizes.values()) < 1:
        raise ValueError("Need at least 100 rows per phase")
    out.mkdir(parents=True, exist_ok=False)
    width = seq_len + 1
    if shutil.disk_usage(out).free < sum(sizes.values()) * ROW_GROUP * width * 2 + 2**30:
        raise OSError("Insufficient space for shards and working files")
    enc = encoding()
    rng = random.Random(seed)
    meta = dict(format=1, tokenizer=NAME, ranks=DIGEST, seq_len=seq_len, seed=seed,
                phases={}, validation={})
    db = sqlite3.connect(out / "dedup.sqlite")
    try:
        db.execute("CREATE TABLE seen(hash BLOB PRIMARY KEY,file TEXT,pos INTEGER) WITHOUT ROWID")
        # Validation always claims its records before training.
        for folder in ["pretrain"] + (["sft"] if sft_unique else []):
            path = source / ("sft" if folder == "sft" else "") / "validation.jsonl"
            rows = pack(path, width, enc, db, Counter(), assistant_only=folder=="sft")
            meta["validation"][folder] = write_rows(out / folder, "val", rows, width)
        for phase, cycles in sizes.items():
            weights = MIX[phase]
            if sum(weights.values()) != ROW_GROUP:
                raise ValueError("Weights must add to 100")
            stats = {k: Counter() for k in weights}
            streams = {k: pack(source / phase / f"{k}.jsonl", width, enc, db, stats[k],
                               assistant_only=phase=="sft" and k!="replay",
                               passes=3 if (phase,k)==("anneal","exercises") else 1)
                       for k in weights}

            def interleave():
                keys = [k for k,n in weights.items() for _ in range(n)]
                for cycle in range(cycles):
                    rng.shuffle(keys)
                    for key in keys:
                        row = next(streams[key], None)
                        if row is None:
                            raise ValueError(f"Insufficient unique records for {phase}/{key} at group {cycle+1}")
                        stats[key]["rows"] += 1
                        yield row

            part = write_rows(out / phase, "train", interleave(), width)
            for stream in streams.values():
                stream.close()
            db.commit()
            meta["phases"][phase] = dict(**part, weights=weights, sources=stats)
    finally:
        db.close()
    # Publish completion only after all inputs have been consumed successfully.
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def verify(out):
    """Check all packed bytes locally before staging a build for a paid job."""
    root = Path(out)
    meta = json.loads((root / "meta.json").read_text())
    if (meta["format"], meta["tokenizer"], meta["ranks"]) != (1, NAME, DIGEST):
        raise ValueError("Unsupported data or encoding")
    for split, parts in (("val", meta["validation"]), ("train", meta["phases"])):
        for phase, info in parts.items():
            digest = hashlib.sha256()
            size = 0
            for path in sorted((root / phase).glob(f"{split}_*.bin")):
                with path.open("rb") as f:
                    while block := f.read(1024 * 1024):
                        digest.update(block)
                        size += len(block)
            if size != info["rows"] * (meta["seq_len"]+1) * 2 or digest.hexdigest() != info["sha256"]:
                raise ValueError(f"Corrupt or incomplete shards for {phase}/{split}")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--tokens", type=int, default=2_500_000_000)
    p.add_argument("--sft-unique", type=int, default=25_000_000)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1234)
    args = vars(p.parse_args())
    result = verify(args["out"]) if args.pop("verify") else build(**args)
    print(json.dumps(result, indent=2))
