"""Time mixture.build on generated, unique JSONL rows (no downloads).
  python -I research/sources/pack_speed.py 30000000
Writes inputs and shards under .bench-local/packspeed-*/ and prints tokens/second.
"""
import json
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mixture import MIX, build  # noqa: E402

CORPUS = "\n".join(p.read_text() for p in sorted((ROOT / "src").glob("*.py")) + [ROOT / "README.md", ROOT / "research/FINDINGS.md"])


def rows(rng, n_bytes, chat):
    made = 0
    i = 0
    while made < n_bytes:
        a = rng.randrange(len(CORPUS) - 4000)
        body = f"{i} {rng.random():.6f}\n" + CORPUS[a:a + rng.randrange(300, 3500)]
        i += 1
        made += len(body)
        if chat:
            yield {"messages": [{"role": "user", "content": body[:120]}, {"role": "assistant", "content": body[120:900]}]}
        else:
            yield {"text": body}


def main(tokens):
    rng = random.Random(7)
    work = ROOT / ".bench-local"
    root = Path(tempfile.mkdtemp(prefix="packspeed-", dir=work))
    src = root / "sources"
    per_token = 3.9 * 1.3  # bytes per token with headroom so no stream runs dry
    for stage, weights in MIX.items():
        budget = tokens * (0.8 if stage == "foundation" else 0.2) if stage != "sft" else tokens * 0.01
        for key, pct in weights.items():
            path = src / stage / f"{key}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            chat = stage == "sft" and key != "replay"
            with path.open("x") as f:
                for r in rows(rng, budget * pct / 100 * per_token, chat):
                    f.write(json.dumps(r) + "\n")
    for p, chat in ((src / "validation.jsonl", False), (src / "sft/validation.jsonl", True)):
        with p.open("x") as f:
            for r in rows(rng, 400_000, chat):
                f.write(json.dumps(r) + "\n")
    t = time.perf_counter()
    meta = build(src, root / "data", tokens=tokens, sft_unique=int(tokens * 0.01))
    dt = time.perf_counter() - t
    packed = sum(p["rows"] for p in meta["phases"].values()) * 1025
    print(json.dumps(dict(dir=str(root), seconds=round(dt, 1), packed_tokens=packed, tokens_per_s=round(packed / dt))))


if __name__ == "__main__":
    main(int(sys.argv[1]))
