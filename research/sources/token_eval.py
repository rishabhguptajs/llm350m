"""Tokenizer efficiency and per-row size on real rows, read into memory only.

Rows come from the Hub viewer API (/rows) or a bounded HTTP range read of a
gzip/JSONL head. Nothing from the corpora is written to disk. Writes a small
summary JSON next to this file.
  python -I research/sources/token_eval.py
"""
import json
import statistics
import sys
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tokenizer import chat_tokens, encoding  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"
HUB = "https://huggingface.co/datasets/{}/resolve/main/{}"


def fetch_json(url, tries=6):
    import time
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(url, timeout=90))
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(15 * (i + 1))


def viewer(dataset, config, offsets, split="train"):
    rows = []
    for off in offsets:
        q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=off, length=100))
        r = fetch_json(f"{API}?{q}")
        rows += [x["row"] for x in r["rows"] if not x.get("truncated_cells")]
    return rows


def head(dataset, path, nbytes, gz):
    req = urllib.request.Request(HUB.format(dataset, path), headers={"Range": f"bytes=0-{nbytes-1}"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    if gz:
        raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    lines = raw.decode(errors="ignore").splitlines()[:-1]  # last line may be cut
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def norm_messages(msgs):
    role = {"human": "user", "gpt": "assistant", "user": "user", "assistant": "assistant", "system": "system"}
    out = []
    for m in msgs:
        r = role.get(m.get("role") or m.get("from"))
        c = m.get("content", m.get("value"))
        if r is None or not isinstance(c, str):
            return None
        out.append({"role": r, "content": c})
    return out


SPREAD = [0, 40_000, 400_000]
SOURCES = {
    # slot, loader
    "web/fineweb-edu": lambda: [r["text"] for r in viewer("HuggingFaceFW/fineweb-edu", "sample-10BT", SPREAD)],
    "web/dclm-baseline": lambda: [r["text"] for r in viewer("mlfoundations/dclm-baseline-1.0-parquet", "default", SPREAD)],
    "synth/cosmopedia-v2": lambda: [r["text"] for r in viewer("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", SPREAD)],
    "textbooks/cosmopedia-openstax": lambda: [r["text"] for r in viewer("HuggingFaceTB/cosmopedia", "openstax", [0, 50_000])],
    "textbooks/cosmopedia-stanford": lambda: [r["text"] for r in viewer("HuggingFaceTB/cosmopedia", "stanford", [0, 300_000])],
    "math/finemath-4plus": lambda: [r["text"] for r in viewer("HuggingFaceTB/finemath", "finemath-4plus", SPREAD)],
    "math/open-web-math": lambda: [r["text"] for r in viewer("open-web-math/open-web-math", "default", SPREAD)],
    "code/stack-edu-python": lambda: [r["text"] for f in ("0073", "0080") for r in head(
        "common-pile/stackv2_edu_filtered", f"stack-edu-{f}.json.gz", 1_500_000, True) if r.get("int_score", 0) >= 3],
    "code/stack-edu-other": lambda: [r["text"] for f in ("0020", "0040", "0055", "0091", "0034", "0086") for r in head(
        "common-pile/stackv2_edu_filtered", f"stack-edu-{f}.json.gz", 600_000, True) if r.get("int_score", 0) >= 3],
    "exercises/opc-synthetic-qa": lambda: [r["text"] for r in viewer("OpenCoder-LLM/opc-annealing-corpus", "synthetic_qa", SPREAD)],
    "exercises/opc-algorithmic": lambda: [r["text"] for r in viewer("OpenCoder-LLM/opc-annealing-corpus", "algorithmic_corpus", SPREAD)],
    "program_math/openmathinstruct-1": lambda: [r["question"] + "\n\n" + r["generated_solution"] for r in head(
        "nvidia/OpenMathInstruct-1", "correct_solutions/train.jsonl", 1_500_000, False)],
    "chat/smoltalk-magpie-ultra": lambda: ("chat", [r["messages"] for r in viewer("HuggingFaceTB/smoltalk", "smol-magpie-ultra", [0, 100_000])]),
    "chat/smoltalk-everyday": lambda: ("chat", [r["messages"] for r in viewer("HuggingFaceTB/smoltalk", "everyday-conversations", [0])]),
    "constraints/smol-constraints": lambda: ("chat", [r["messages"] for r in viewer("HuggingFaceTB/smoltalk", "smol-constraints", [0, 20_000])]),
    "constraints/tulu3-personas-if": lambda: ("chat", [r["messages"] for r in viewer("allenai/tulu-3-sft-personas-instruction-following", "default", [0, 15_000])]),
    "tools/smoltalk-apigen": lambda: ("chat", [r["messages"] for r in viewer("HuggingFaceTB/smoltalk", "apigen-80k", [0, 50_000])]),
    "exercises/self-oss-instruct": lambda: ("chat", [[{"role": "user", "content": r["instruction"]}, {"role": "assistant", "content": r["response"]}]
                                                     for r in viewer("bigcode/self-oss-instruct-sc2-exec-filter-50k", "default", [0, 30_000])]),
}


def main():
    import tiktoken
    encs = {"cl32k": encoding(), "gpt2": tiktoken.get_encoding("gpt2"), "cl100k": tiktoken.get_encoding("cl100k_base")}
    out = Path(__file__).with_name("token_eval.json")
    report = json.loads(out.read_text()) if out.exists() else {}
    only = set(sys.argv[1:])
    for name, load in SOURCES.items():
        if only and name not in only:
            continue
        try:
            data = load()
        except Exception as e:  # report and continue
            report[name] = {"error": str(e)[:200]}
            print(name, "ERROR", e, flush=True)
            continue
        if isinstance(data, tuple):
            _, convs = data
            convs = [c for c in (norm_messages(m) for m in convs) if c]
            texts = ["\n".join(m["content"] for m in c) for c in convs]
            fit = 0
            lengths = []
            for c in convs:
                try:
                    ids, _ = chat_tokens(encs["cl32k"], c)
                except ValueError:
                    lengths.append(None)
                    continue
                lengths.append(len(ids))
                fit += len(ids) <= 1025
            valid = [x for x in lengths if x is not None]
            extra = dict(convs=len(convs), valid_roles=len(valid), fit_1025=fit,
                         median_chat_tokens=statistics.median(valid) if valid else None)
        else:
            texts = [t for t in data if isinstance(t, str) and t.strip()]
            extra = {}
        nbytes = sum(len(t.encode()) for t in texts)
        row = dict(rows=len(texts), bytes=nbytes, **extra)
        for k, e in encs.items():
            n = sum(len(e.encode_ordinary(t)) for t in texts)
            row[f"{k}_bytes_per_token"] = round(nbytes / max(n, 1), 3)
            if k == "cl32k":
                row["cl32k_tokens_per_row"] = round(n / max(len(texts), 1), 1)
        row["cl32k_vs_gpt2_pct"] = round(100 * (row["gpt2_bytes_per_token"] / row["cl32k_bytes_per_token"] - 1), 1)
        report[name] = row
        print(name, json.dumps(row), flush=True)
        out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
