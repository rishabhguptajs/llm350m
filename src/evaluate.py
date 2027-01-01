"""Offline held-out text scoring and greedy exact match. Never executes model output."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch

from sample import load_model, pick_device
from tokenizer import encoding, chat_tokens


@torch.no_grad()
def evaluate(model, path, limit=0, max_new=64):
    enc = encoding(model.cfg.tokenizer)
    device = next(model.parameters()).device
    scores = {}
    model.eval()
    with Path(path).open() as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            row = json.loads(line)
            group = scores.setdefault(row.get("group", "all"), Counter())
            if "text" in row:
                seq = [enc.eot_token] + enc.encode_ordinary(row["text"])
                width = model.cfg.max_seq_len
                for j in range(0, len(seq)-1, width):
                    x = torch.tensor([seq[j:j+width+1]], device=device)
                    loss = model(x[:, :-1], x[:, 1:])[1].item()
                    group["nll"] += loss * (x.size(1)-1)
                    group["tokens"] += x.size(1)-1
                group["bytes"] += len(row["text"].encode())
            else:
                prompt = row["prompt"]
                ids = (chat_tokens(enc, [{"role": "user", "content": prompt}], prompt=True)[0]
                       if row.get("chat") else enc.encode_ordinary(prompt))
                ids = ids or [enc.eot_token]
                if len(ids) > model.cfg.max_seq_len:
                    raise ValueError("Evaluation prompt too long")
                predicted = model.generate(torch.tensor([ids], device=device), max_new,
                                           temperature=0, eos_id=enc.eot_token)[0, len(ids):].tolist()
                if predicted and predicted[-1] == enc.eot_token:
                    predicted.pop()
                answer = enc.decode(predicted)
                group["exact"] += int(answer == row["answer"])
                group["questions"] += 1
    if not scores:
        raise ValueError("Empty evaluation file")
    for r in scores.values():
        if r["bytes"]:
            r["bits_per_byte"] = r["nll"] / math.log(2) / r["bytes"]
            r["loss"] = r["nll"] / r["tokens"]
        if r["questions"]:
            r["accuracy"] = r["exact"] / r["questions"]
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-new", type=int, default=64)
    a = p.parse_args()
    print(json.dumps(evaluate(load_model(a.ckpt, pick_device(a.device)), a.input, a.limit, a.max_new), indent=2))
