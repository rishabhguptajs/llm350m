"""
HellaSwag zero-shot eval (10,042 validation examples, 4 endings each, random = 25%).

Scoring: for each ending, average per-token loss over the ending tokens only;
the ending with the lowest loss is the model's pick (often reported as acc_norm).

  python src/hellaswag.py --ckpt runs/350m/final_model.pt            # local (MPS/CPU, slow)
  modal run src/modal_app.py::eval_base   (full model-card suite, see eval_suite.py)
"""

import argparse
import json
import os
import urllib.request

import torch
import torch.nn.functional as F

# The original GitHub raw file now returns 404. Use the pinned Hub copy of the validation split.
URL = ("https://huggingface.co/datasets/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/"
       "data/validation-00000-of-00001.parquet")


def parquet_to_jsonl(raw, path):
    """Write the four-ending JSONL schema this evaluator reads, with integer labels."""
    import io
    import pyarrow.parquet as pq
    rows = pq.read_table(io.BytesIO(raw), columns=["ctx", "endings", "label"]).to_pylist()
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps({"ctx": r["ctx"], "endings": list(r["endings"]), "label": int(r["label"])}) + "\n")
    os.replace(tmp, path)
    return len(rows)


def download(path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"downloading HellaSwag val to {path}")
        n = parquet_to_jsonl(urllib.request.urlopen(URL, timeout=120).read(), path)
        if n != 10042:
            raise ValueError(f"Expected 10,042 HellaSwag validation rows, got {n}")
    return path


def iter_examples(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def render(example, enc, context=None):
    ctx = enc.encode_ordinary(example["ctx"])
    if len(example["endings"]) != 4 or not ctx:
        raise ValueError("Expected a context and four choices")
    endings = [enc.encode_ordinary(" " + end) for end in example["endings"]]
    if context is not None:
        keep = context - max(map(len, endings))
        if keep <= 0:
            raise ValueError("An ending exceeds the model context")
        ctx = ctx[-keep:]
    rows, masks = [], []
    for end_toks in endings:
        rows.append(ctx + end_toks)
        masks.append([0] * len(ctx) + [1] * len(end_toks))
    T = max(len(r) for r in rows)
    tokens = torch.zeros((4, T), dtype=torch.long)
    mask = torch.zeros((4, T), dtype=torch.long)
    for i, (r, m) in enumerate(zip(rows, masks)):
        tokens[i, : len(r)] = torch.tensor(r)
        mask[i, : len(m)] = torch.tensor(m)
    return tokens, mask, int(example["label"])


@torch.no_grad()
def pick_ending(model, tokens, mask, device):
    tokens, mask = tokens.to(device), mask.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        logits, _ = model(tokens, all_logits=True)
    logits = logits[:, :-1, :].float()
    targets = tokens[:, 1:]
    m = mask[:, 1:].float()
    losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
    losses = losses.view(tokens.size(0), -1)
    avg = (losses * m).sum(1) / m.sum(1)
    return int(avg.argmin().item())


def evaluate(model, device, data_path, limit=0, enc=None):
    if enc is None:
        from tokenizer import encoding
        enc = encoding(model.cfg.tokenizer)
    model.eval()
    correct = total = 0
    for ex in iter_examples(data_path):
        tokens, mask, label = render(ex, enc, model.cfg.max_seq_len)
        correct += int(pick_ending(model, tokens, mask, device) == label)
        total += 1
        if total % 1000 == 0:
            print(f"  {total} | acc {correct/total:.4f}", flush=True)
        if limit and total >= limit:
            break
    if not total:
        raise ValueError("Empty evaluation input")
    acc = correct / total
    print(f"HellaSwag: {correct}/{total} = {acc:.4f}")
    return {"hellaswag_acc": acc, "n": total}


if __name__ == "__main__":
    from sample import load_model, pick_device

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default="data/hellaswag_val.jsonl")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    dev = pick_device(a.device)
    evaluate(load_model(a.ckpt, dev), dev, download(a.data), a.limit)
