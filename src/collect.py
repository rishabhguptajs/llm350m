"""Stream the selected Hub datasets into the JSONL layout that mixture.py packs.

Runs inside the Modal prep job: nothing is downloaded on the laptop.
Every source row goes to at most one output (validation, SFT, anneal or
foundation), so phases are disjoint by construction. Rows that fail the
packer's own validators, overlap a benchmark by a 13-word span, or exceed the
line limit are dropped and counted in the provenance manifest.

Free local checks (Hub metadata only):
  python src/collect.py --plan  --tokens 3000000000
  python src/collect.py --check
"""
import argparse
import fnmatch
import functools
import gzip
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from mixture import MAX_LINE, MIX, ROW_GROUP, build, verify
from tokenizer import chat_tokens, encoding

VERSION = 1
WIDTH = 1025                    # seq_len + shifted label
HEADROOM = {"text": 1.3, "chat": 1.3, "sft": 1.2}
NGRAM = 13


# Module-level functions so tasks pickle under any multiprocessing start method.

def plain_text(row, key="text"):
    value = row.get(key)
    return value if isinstance(value, str) and value.strip() else None


def stack_text(row, langs):
    meta = row.get("metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            return None
    meta = meta or {}
    if (row.get("int_score") or 0) < 3 or meta.get("language") not in langs:
        return None
    if meta.get("is_generated") or meta.get("is_vendor"):
        return None
    return plain_text(row)


_OMI_TAGS = [("<llm-code>", "```python\n"), ("</llm-code>", "```"),
             ("<llm-code-output>", "```output\n"), ("</llm-code-output>", "```")]


def omi_solution(text):
    for a, b in _OMI_TAGS:
        text = text.replace(a, b)
    return text


def pair_text(row, q, a, fix=None):
    question, answer = row.get(q), row.get(a)
    if not (isinstance(question, str) and isinstance(answer, str) and question.strip() and answer.strip()):
        return None
    if fix == "omi":
        answer = omi_solution(answer)
    return f"{question.strip()}\n\n{answer.strip()}"


def pair_chat(row, q, a, fix=None):
    text = pair_text(row, q, a, fix)
    if text is None:
        return None
    question, answer = text.split("\n\n", 1)
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


_ROLES = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant", "system": "system"}


def message_chat(row, key="messages"):
    """Normalize roles and keep only conversations the packer accepts."""
    raw = row.get(key)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, (list, tuple)):
        return None
    out = []
    for m in raw:
        if not isinstance(m, dict):
            return None
        role = _ROLES.get(m.get("role") or m.get("from"))
        content = m.get("content", m.get("value"))
        if role is None or not isinstance(content, str) or not content.strip():
            return None
        out.append({"role": role, "content": content})
    return out


def chat_ok(enc, messages):
    try:
        chat_tokens(enc, messages)
        return True
    except (ValueError, KeyError, TypeError):
        return False


def fit_chat(enc, messages, width=WIDTH):
    """Longest prefix that ends on an assistant turn and fits one SFT row."""
    if not messages or not chat_ok(enc, messages):
        return None, 0
    total, best = 0, None
    for i, m in enumerate(messages):
        total += len(enc.encode_ordinary(f"<|{m['role']}|>\n")) + len(enc.encode_ordinary(m["content"])) + 1
        if total > width:
            break
        if m["role"] == "assistant":
            best = i + 1
    if best is None:
        return None, 0
    cut = messages[:best]
    ids, _ = chat_tokens(enc, cut)
    if len(ids) > width:
        return None, 0
    return cut, len(ids)


@dataclass(frozen=True)
class Source:
    repo: str
    rev: str
    files: tuple
    fmt: str                     # parquet | jsonl | jsonl.gz
    license: str
    bpt: float                   # measured cl32k UTF-8 bytes per token (research/sources/token_eval.json)
    text: object = None          # row -> str | None
    chat: object = None          # row -> messages | None
    columns: tuple = None
    shards: int = 1
    interleave: bool = False     # rotate across files instead of reading them in order
    cap: tuple = None            # (column, max rows per distinct value)


def _stack(files, langs, shards=1):
    return Source("common-pile/stackv2_edu_filtered", "c354dbe88469a1153e97c6a63ac50591849654de",
                  tuple(f"stack-edu-{i:04d}.json.gz" for i in files), "jsonl.gz",
                  "per-file permissive (metadata.license), Blue Oak certified", 3.76,
                  text=functools.partial(stack_text, langs=frozenset(langs)), shards=shards, interleave=True)


SMOLTALK = ("HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa")
COSMO = ("HuggingFaceTB/cosmopedia", "0ae6ec63f91742bd2d1eaef4f02232c55d719385")
OPC = ("OpenCoder-LLM/opc-annealing-corpus", "078e4bc1d39725cccc18514d2e3278a3fe191110")
CHAT = functools.partial(message_chat)

SOURCES = {
    "fineweb-edu": Source("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
                          ("sample/10BT/*.parquet",), "parquet", "ODC-By 1.0", 4.35,
                          text=plain_text, columns=("text",), shards=4),
    "cosmopedia-v2": Source("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f",
                            ("cosmopedia-v2/*.parquet",), "parquet", "ODC-By 1.0", 4.82,
                            text=plain_text, columns=("text",), shards=2),
    "cosmo-openstax": Source(*COSMO, ("data/openstax/*.parquet",), "parquet", "Apache-2.0", 4.63,
                             text=plain_text, columns=("text",)),
    "cosmo-khanacademy": Source(*COSMO, ("data/khanacademy/*.parquet",), "parquet", "Apache-2.0", 4.6,
                                text=plain_text, columns=("text",)),
    "cosmo-stanford": Source(*COSMO, ("data/stanford/*.parquet",), "parquet", "Apache-2.0", 4.89,
                             text=plain_text, columns=("text",)),
    "stack-python": _stack(range(73, 85), {"Python"}, shards=3),
    "stack-c-cpp": _stack(range(18, 28), {"C", "C++"}),
    "stack-js-ts": _stack([*range(50, 65), *range(91, 95)], {"JavaScript", "TypeScript"}),
    "stack-java": _stack(range(38, 50), {"Java"}),
    "stack-markdown": _stack(range(0, 18), {"Markdown"}),
    "stack-go-rust": _stack([*range(34, 38), 86], {"Go", "Rust"}),
    "stack-shell": _stack([87, 88], {"Shell"}),
    "stack-other": _stack([*range(28, 34), *range(65, 73), 85, 89, 90], {"C#", "PHP", "Ruby", "Swift"}),
    "opc-algorithmic": Source(*OPC, ("algorithmic_corpus/*.jsonl",), "jsonl", "ODC-By 1.0", 3.22, text=plain_text,
                              interleave=True),
    "opc-synthetic-qa": Source(*OPC, ("synthetic_qa/*.jsonl",), "jsonl", "ODC-By 1.0", 3.31, text=plain_text,
                               interleave=True),
    "opc-snippets": Source(*OPC, ("synthetic_code_snippet/*.jsonl",), "jsonl", "ODC-By 1.0", 3.3, text=plain_text,
                           interleave=True),
    "self-oss-instruct": Source("bigcode/self-oss-instruct-sc2-exec-filter-50k", "356bb069eee815daa6e23e9a282eeefe1490ad44",
                                ("data/*.parquet",), "parquet", "ODC-By 1.0", 4.03,
                                chat=functools.partial(pair_chat, q="instruction", a="response"),
                                columns=("instruction", "response")),
    "opc-edu-instruct": Source("OpenCoder-LLM/opc-sft-stage2", "7d28f40d579edd7c24402d17d0c7639f991e6f8d",
                               ("educational_instruct/*.parquet",), "parquet", "MIT", 3.8,
                               chat=functools.partial(pair_chat, q="instruction", a="output"),
                               columns=("instruction", "output")),
    "finemath-4plus": Source("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594",
                             ("finemath-4plus/*.parquet",), "parquet", "ODC-By 1.0", 3.35,
                             text=plain_text, columns=("text",), shards=2),
    "numina-tir": Source("AI-MO/NuminaMath-TIR", "77a91d7b7a1a98ac4b1beb7d86c09d156b935dcd",
                         ("data/train-*.parquet",), "parquet", "Apache-2.0", 3.1,
                         text=functools.partial(pair_text, q="problem", a="solution"),
                         chat=functools.partial(pair_chat, q="problem", a="solution"),
                         columns=("problem", "solution")),
    "omi1": Source("nvidia/OpenMathInstruct-1", "4627efae6bd2ddcebb8acac00d513ffd8e00775c",
                   ("correct_solutions/train.jsonl",), "jsonl", "NVIDIA license (see card)", 3.09,
                   text=functools.partial(pair_text, q="question", a="generated_solution", fix="omi"),
                   cap=("question", 8)),
    "omr-tir": Source("nvidia/OpenMathReasoning", "d3d08664755704f422af97d43a7ff0ded4bd95df",
                      ("data/tir-*.parquet",), "parquet", "CC-BY-4.0", 3.2,
                      text=functools.partial(pair_text, q="problem", a="generated_solution"),
                      columns=("problem", "generated_solution")),   # sequential: 72 open parquet streams would not fit in memory
    "smol-magpie-ultra": Source(*SMOLTALK, ("data/smol-magpie-ultra/train-*.parquet",), "parquet",
                                "Apache-2.0", 4.45, chat=CHAT, columns=("messages",)),
    "smol-rewrite": Source(*SMOLTALK, ("data/smol-rewrite/train-*.parquet",), "parquet", "Apache-2.0", 4.4,
                           chat=CHAT, columns=("messages",)),
    "smol-summarize": Source(*SMOLTALK, ("data/smol-summarize/train-*.parquet",), "parquet", "Apache-2.0", 4.4,
                             chat=CHAT, columns=("messages",)),
    "everyday-conversations": Source(*SMOLTALK, ("data/everyday-conversations/train-*.parquet",), "parquet",
                                     "Apache-2.0", 4.38, chat=CHAT, columns=("messages",)),
    "smol-constraints": Source(*SMOLTALK, ("data/smol-constraints/train-*.parquet",), "parquet", "Apache-2.0", 4.73,
                               chat=CHAT, columns=("messages",)),
    "tulu3-if": Source("allenai/tulu-3-sft-personas-instruction-following", "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e",
                       ("data/*.parquet",), "parquet", "ODC-By 1.0", 4.38, chat=CHAT, columns=("messages",)),
    "apigen": Source(*SMOLTALK, ("data/apigen-80k/train-*.parquet",), "parquet",
                     "CC-BY-4.0 (xLAM origin, see SmolTalk card)", 3.96, chat=CHAT, columns=("messages",)),
}

_PRETRAIN = {
    "web": {"fineweb-edu": 1},
    "synth": {"cosmopedia-v2": 1},
    "textbooks": {"cosmo-openstax": 30, "cosmo-khanacademy": 6, "cosmo-stanford": 64},
    "code": {"stack-python": 50, "stack-c-cpp": 12, "stack-js-ts": 12, "stack-java": 8, "stack-markdown": 6,
             "stack-go-rust": 6, "stack-shell": 3, "stack-other": 3},
    "exercises": {"opc-algorithmic": 35, "opc-synthetic-qa": 35, "opc-snippets": 30},
    "math": {"finemath-4plus": 1},
    "program_math": {"numina-tir": 12, "omi1": 8, "omr-tir": 80},
    "chat": {"smol-magpie-ultra": 80, "smol-rewrite": 10, "smol-summarize": 10},
}
PLAN = {
    "foundation": _PRETRAIN,
    "anneal": _PRETRAIN,
    "sft": {
        "chat": {"smol-magpie-ultra": 75, "smol-rewrite": 10, "smol-summarize": 13, "everyday-conversations": 2},
        "exercises": {"self-oss-instruct": 50, "opc-edu-instruct": 50},
        "program_math": {"numina-tir": 1},
        "constraints": {"smol-constraints": 60, "tulu3-if": 40},
        "tools": {"apigen": 1},
        "replay": {"fineweb-edu": 1},
    },
}
BENCHMARKS = [
    # repo, revision, file glob, text columns
    ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-*.parquet", ("question", "answer")),
    ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3", "*/test-*.parquet", ("problem", "solution")),
    ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl", ("problem", "solution")),
    ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544", "openai_humaneval/test-*.parquet",
     ("prompt", "canonical_solution")),
    ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "*/test-*.parquet",
     ("text", "prompt", "code")),
    ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76", "data/validation-*.parquet", ("ctx", "endings")),
]


def mode(phase, slot):
    """How rows are emitted for an output: plain text, chat messages, or SFT-sized chat."""
    if phase == "sft":
        return "text" if slot == "replay" else "sft"
    return "chat" if slot == "chat" else "text"


def quotas(tokens, sft_unique):
    """Token targets per (output, source). Pretraining slots are estimated from bytes later."""
    groups = {"foundation": int(tokens * 4 / 5 // (1024 * ROW_GROUP)), "anneal": int(tokens / 5 // (1024 * ROW_GROUP))}
    if sft_unique:
        groups["sft"] = int(sft_unique // (1024 * ROW_GROUP))
    table = {}

    def add(output, phase, slot, need):
        m = mode(phase, slot)
        weights = PLAN[phase][slot]
        total = sum(weights.values())
        for name, w in weights.items():
            table.setdefault(name, {})[output] = dict(mode=m, tokens=need * w / total * HEADROOM[m])

    for phase, n in groups.items():
        for slot, pct in MIX[phase].items():
            rows = n * pct
            if (phase, slot) == ("anneal", "exercises"):
                rows = -(-rows // 3)     # the packer may repeat this slot three times
            add(f"{phase}/{slot}", phase, slot, rows * WIDTH)
    # 1.5M pretraining and 0.3M SFT validation tokens at full scale, enough for a few rows in tests.
    val = {"pretrain": max(tokens / 2000, 20 * WIDTH), "sft": max(sft_unique * 0.012, 5 * WIDTH)}
    for slot, pct in MIX["foundation"].items():
        add("val/pretrain", "foundation", slot, val["pretrain"] * pct / 100)
    if sft_unique:
        # The packer reads SFT validation with assistant masks, so it takes chats only (no replay text).
        chats = {k: v for k, v in MIX["sft"].items() if k != "replay"}
        for slot, pct in chats.items():
            add("val/sft", "sft", slot, val["sft"] * pct / sum(chats.values()))
    return groups, table


# Validation first, then SFT, annealing and foundation. A row is used once.
ORDER = ("val/pretrain", "val/sft", "sft/", "anneal/", "foundation/")


def ordered(outputs):
    return sorted(outputs, key=lambda o: next(i for i, p in enumerate(ORDER) if o.startswith(p)))


class Hub:
    """Streaming reads over HTTP range requests. Nothing is cached on disk."""

    def __init__(self, token=None, block=8 * 2**20):
        from huggingface_hub import HfApi, HfFileSystem
        self.api = HfApi(token=token)
        self.fs = HfFileSystem(token=token)
        self.block = block

    def list(self, repo, rev):
        return self.api.list_repo_files(repo, repo_type="dataset", revision=rev)

    def open(self, repo, rev, path):
        block = max(self.block, 32 * 2**20) if path.endswith(".gz") else self.block
        return self.fs.open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=block)


class FakeTimeout(Exception):
    """Like the Hub client's httpx2 errors: not an OSError."""


class _Flaky:
    """File wrapper that raises FakeTimeout once per path, partway through reading."""
    tripped = set()

    def __init__(self, f, key, always=False):
        self.f, self.key, self.always, self.read_bytes = f, key, always, 0

    def _check(self, n):
        self.read_bytes += n
        if self.read_bytes > 1500 and (self.always or self.key not in _Flaky.tripped):
            _Flaky.tripped.add(self.key)
            raise FakeTimeout(f"read timed out on {self.key}")

    def read(self, n=-1):
        data = self.f.read(n)
        self._check(len(data))
        return data

    def readline(self, n=-1):
        data = self.f.readline(n)
        self._check(len(data))
        return data

    def __iter__(self):
        return iter(self.readline, b"")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()

    def __getattr__(self, name):
        return getattr(self.f, name)


class LocalHub:
    """Test double: <root>/<repo>/<path> stands in for <repo>@<rev>/<path>.
    flaky: every file times out once partway through. broken: paths containing it always fail."""

    def __init__(self, root, flaky=False, broken=None):
        self.root, self.flaky, self.broken = Path(root), flaky, broken

    def list(self, repo, rev):
        base = self.root / repo
        return sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())

    def open(self, repo, rev, path):
        f = (self.root / repo / path).open("rb")
        if self.broken and self.broken in path:
            return _Flaky(f, path, always=True)
        return _Flaky(f, path) if self.flaky else f


def make_hub(spec=None):
    """None for the Hub. Tests: local:<dir>, local-flaky:<dir>, local-broken:<text>:<dir>."""
    if spec and spec.startswith("local:"):
        return LocalHub(spec[6:])
    if spec and spec.startswith("local-flaky:"):
        return LocalHub(spec[12:], flaky=True)
    if spec and spec.startswith("local-hang:"):
        hub = LocalHub(spec[11:])
        hub.open = lambda repo, rev, path: time.sleep(3600)   # a read that never returns
        return hub
    if spec and spec.startswith("local-broken:"):
        broken, root = spec[13:].split(":", 1)
        return LocalHub(root, broken=broken)
    return Hub(os.environ.get("HF_TOKEN"))


def resolve(hub, src):
    names = hub.list(src.repo, src.rev)
    files = sorted({f for pattern in src.files for f in names if fnmatch.fnmatch(f, pattern)})
    if not files:
        raise FileNotFoundError(f"No files match {src.files} in {src.repo}@{src.rev}")
    return files


# Network failures surface as OSError, EOFError or the Hub client's own httpx2 errors (not OSError),
# so every reader catches Exception, with a bounded number of attempts. GeneratorExit is not caught.
RESUMES = 4
BACKOFF = float(os.environ.get("COLLECT_BACKOFF", 10))   # seconds; tests set 0


def retry(fn, tries=RESUMES, wait=None):
    wait = BACKOFF if wait is None else wait
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  retry {i+1} after {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(min(wait * (i + 1), 60))


def parquet_rows(hub, src, path):
    """Open the file once and stream its row groups in small batches. After a network error,
    reopen and continue from the same row group and row. The attempt budget resets on progress."""
    import pyarrow.parquet as pq
    cols = list(src.columns) if src.columns else None
    group = skip = attempt = 0
    while True:
        try:
            with hub.open(src.repo, src.rev, path) as f:
                pf = pq.ParquetFile(f)
                while group < pf.metadata.num_row_groups:
                    seen = 0
                    for batch in pf.iter_batches(batch_size=512, row_groups=[group], columns=cols):
                        for row in batch.to_pylist():
                            seen += 1
                            if seen <= skip:
                                continue
                            skip += 1
                            attempt = 0
                            yield row
                    group, skip = group + 1, 0
            return
        except Exception as e:
            attempt += 1
            if attempt >= RESUMES:
                raise
            print(f"  resume {path} group {group} row {skip} after {type(e).__name__}", flush=True)
            time.sleep(min(BACKOFF * attempt, 60))


def line_rows(hub, src, path):
    """JSON lines with resume: after a network error, reopen and skip lines already read."""
    done, attempt = 0, 0
    while True:
        try:
            with hub.open(src.repo, src.rev, path) as raw:
                # fsspec readline re-reads its whole block per line; a buffer avoids 2.4x over-fetch.
                stream = gzip.GzipFile(fileobj=raw) if path.endswith(".gz") else io.BufferedReader(raw, 1 << 20)
                for i, line in enumerate(stream):
                    if i < done:
                        continue
                    done += 1
                    attempt = 0
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:          # bad JSON or invalid UTF-8: a data problem, not a network one
                        row = None
                    yield row
            return
        except Exception as e:
            attempt += 1
            if attempt >= RESUMES:
                raise
            print(f"  resume {path} at line {done} after {type(e).__name__}", flush=True)
            time.sleep(min(BACKOFF * attempt, 60))


WINDOW = 6


def spread(files):
    """Order files so any prefix samples the whole list (e.g. both JS and TS ranges)."""
    order, seen, n = [], set(), len(files)
    step = n
    while len(order) < n:
        for i in range(0, n, max(step, 1)):
            if i not in seen:
                seen.add(i)
                order.append(files[i])
        step //= 2
    return order


def rows_of(hub, src, files, errors=None):
    """Yield (path, row). With an errors list, a file that still fails after all resumes is
    recorded and skipped so the other files keep going; without one, the error is raised."""
    reader = parquet_rows if src.fmt == "parquet" else line_rows

    def pull(path, it):
        try:
            return next(it, StopIteration)
        except Exception as e:
            if errors is None:
                raise
            errors.append(f"{path}: {type(e).__name__}: {str(e)[:200]}")
            print(f"  giving up on {path} after {RESUMES} attempts: {type(e).__name__}", flush=True)
            return StopIteration

    if not src.interleave:
        for path in files:
            it = reader(hub, src, path)
            while (row := pull(path, it)) is not StopIteration:
                yield path, row
        return
    # Rotate over a few open files at a time; later files open as earlier ones finish.
    queue = spread(files)
    streams = [(p, reader(hub, src, p)) for p in queue[:WINDOW]]
    queue = queue[WINDOW:]
    while streams:
        alive = []
        for path, it in streams:
            for _ in range(256):
                row = pull(path, it)
                if row is StopIteration:
                    break
                yield path, row
            else:
                alive.append((path, it))
                continue
            if queue:
                nxt = queue.pop(0)
                alive.append((nxt, reader(hub, src, nxt)))
        streams = alive


_WORD = re.compile(r"[a-z0-9]+")
_MASK = (1 << 64) - 1


def _word_hashes(text):
    return np.fromiter((hash(w) & _MASK for w in _WORD.findall(text.lower())), dtype=np.uint64)


def _ngrams(h, n=NGRAM):
    if len(h) < n:
        return np.empty(0, dtype=np.uint64)
    out = np.zeros(len(h) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            out = out * np.uint64(1000003) + h[j:len(h) - n + 1 + j]
    return out


class Decontam:
    """Drops any document sharing a 13-word span with a benchmark item."""

    def __init__(self, texts):
        grams = [_ngrams(_word_hashes(t)) for t in texts]
        self.table = np.unique(np.concatenate(grams)) if grams else np.empty(0, dtype=np.uint64)

    def hit(self, text):
        g = _ngrams(_word_hashes(text))
        if not len(g) or not len(self.table):
            return False
        idx = np.searchsorted(self.table, g)
        idx[idx == len(self.table)] = 0
        return bool((self.table[idx] == g).any())


def _cell(value):
    return " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def benchmark_texts(hub):
    texts = []
    for repo, rev, pattern, cols in BENCHMARKS:
        src = Source(repo, rev, (pattern,), "parquet" if pattern.endswith(".parquet") else "jsonl", "", 1.)
        before = len(texts)
        for _, row in rows_of(hub, src, resolve(hub, src)):
            if row:
                texts.append("\n".join(_cell(row[c]) for c in cols if c in row and row[c]))
        if len(texts) == before:
            raise ValueError(f"No benchmark rows read from {repo}")
    return texts


def preflight(hub=None):
    """Network checks that must pass before the paid slot is reserved: benchmarks load, every
    source resolves at its pinned revision, and the first file of each source opens."""
    import pyarrow.parquet as pq
    client = make_hub(hub)
    files = {name: retry(lambda src=src: resolve(client, src)) for name, src in SOURCES.items()}

    def footer(src, path):
        with client.open(src.repo, src.rev, path) as f:
            return pq.ParquetFile(f).schema_arrow.names
    enc = encoding()
    for name, src in SOURCES.items():
        if src.fmt == "parquet":
            cols = retry(lambda: footer(src, files[name][0]))
            missing = [c for c in src.columns or () if c not in cols]
            if missing:
                raise ValueError(f"{name} lacks columns {missing}")
        # Run the same transforms the collector uses on the first rows; at least one must be usable.
        ok = 0
        for i, (_, row) in enumerate(rows_of(client, replace(src, interleave=False), files[name][:1])):
            if i >= 200 or ok >= 3:
                break
            if not isinstance(row, dict):
                continue
            text = src.text(row) if src.text else None
            chat = src.chat(row) if src.chat else None
            ok += bool(text) or bool(chat and chat_ok(enc, chat))
        if not ok:
            raise ValueError(f"{name}: no usable rows among the first rows of {files[name][0]}")
    bench = retry(lambda: benchmark_texts(client))
    print(f"preflight ok: {len(files)} sources, {len(bench):,} benchmark items", flush=True)
    return dict(files=files, bench=bench)


@dataclass
class Task:
    name: str
    shard: int
    shards: int
    files: list
    targets: dict                # output -> dict(mode, tokens)
    parts: str                   # folder for part files
    bench: str                   # path of benchmark texts JSON
    hub: str = None              # None for the Hub, "local:<dir>" in tests
    deadline: float = 0          # epoch seconds; the task stops reading after this and keeps what it wrote


def _snapshot(task, stats, left):
    out = dict(stats, files=dict(stats["files"]), shortfall={o: round(v) for o, v in left.items() if v > 0})
    return [task.name, task.shard, out]


def _save(result, data):
    if result:
        tmp = Path(str(result) + ".tmp")
        tmp.write_text(json.dumps(data, default=dict))
        os.replace(tmp, result)


def run_task(task, result=None):
    """Read one source shard and write one part file per output it feeds.
    With a result path, progress is saved there every minute so a killed task still reports."""
    src = SOURCES[task.name]
    hub = make_hub(task.hub)
    enc = encoding()
    decon = Decontam(json.loads(Path(task.bench).read_text()))
    left = {o: t["tokens"] for o, t in task.targets.items()}
    order = ordered(left)
    stats = {"rows_read": 0, "dropped": Counter(), "written": Counter(), "tokens_est": Counter(), "files": Counter(),
             "errors": []}
    caps = Counter()
    outs = {}
    tag, started, last = f"[{task.name}.{task.shard}]", time.time(), time.time()
    print(f"{tag} start {len(task.files)} files", flush=True)
    try:
        for path, row in rows_of(hub, src, task.files, stats["errors"]):
            if not any(v > 0 for v in left.values()):
                break
            if task.deadline and time.time() > task.deadline:
                stats["errors"].append("stopped at the collection deadline")
                print(f"{tag} deadline reached, keeping what was collected", flush=True)
                break
            if time.time() - last > 60:
                last = time.time()
                for f in outs.values():
                    f.flush()
                _save(result, _snapshot(task, stats, left))
                pct = {o: round(100 * (1 - max(v, 0) / task.targets[o]["tokens"])) for o, v in left.items()}
                print(f"{tag} progress rows={stats['rows_read']} elapsed={round(last - started)}s "
                      f"filled%={json.dumps(pct)} dropped={json.dumps(stats['dropped'])}", flush=True)
            try:
                _route(task, src, enc, decon, row, path, stats, left, order, outs, caps)
            except Exception as e:      # one odd row never ends the task
                stats["dropped"]["row_error"] += 1
                if stats["dropped"]["row_error"] <= 5:
                    print(f"{tag} row error {type(e).__name__}: {str(e)[:150]}", flush=True)
    finally:
        for f in outs.values():
            f.close()
    out = _snapshot(task, stats, left)
    _save(result, out)
    return tuple(out)


def _route(task, src, enc, decon, row, path, stats, left, order, outs, caps):
    """Filter, decontaminate and write one row to the first output that still needs it."""
    stats["rows_read"] += 1
    stats["files"][path] += 1
    if not isinstance(row, dict):
        stats["dropped"]["unparsable"] += 1
        return
    if src.cap and caps[row.get(src.cap[0])] >= src.cap[1]:
        stats["dropped"]["cap"] += 1
        return
    text = src.text(row) if src.text else None
    chat = src.chat(row) if src.chat else None
    if text is None and chat is None:
        stats["dropped"]["filtered"] += 1
        return
    probe = text if text is not None else "\n".join(m["content"] for m in chat)
    try:
        probe.encode("utf-8")
    except UnicodeEncodeError:
        stats["dropped"]["bad_unicode"] += 1
        return
    if decon.hit(probe):
        stats["dropped"]["benchmark_overlap"] += 1
        return
    for out in order:
        if left[out] <= 0:
            continue
        m = task.targets[out]["mode"]
        if m == "text":
            if text is None:
                continue
            record, cost = {"text": text}, len(text.encode()) / src.bpt
        elif m == "chat":
            if chat is None or not chat_ok(enc, chat):
                continue
            record = {"messages": chat}
            cost = sum(len(x["content"].encode()) for x in chat) / src.bpt
        else:
            cut, cost = fit_chat(enc, chat) if chat else (None, 0)
            if cut is None:
                continue
            record = {"messages": cut}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        data = line.encode("utf-8")          # encoded before writing, so a failure never leaves half a line
        if len(data) > MAX_LINE - 1024:
            stats["dropped"]["too_long"] += 1
            return
        if out not in outs:
            p = Path(task.parts) / out / f"{task.name}.{task.shard}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            outs[out] = p.open("xb")
        outs[out].write(data)
        left[out] -= cost
        stats["written"][out] += 1
        stats["tokens_est"][out] += round(cost)
        if src.cap:
            caps[row.get(src.cap[0])] += 1
        return
    stats["dropped"]["no_matching_output"] += 1


HARD_GRACE = 300   # seconds after the soft deadline before a stuck task is killed


def run_tasks(tasks, workers, folder):
    """Each task runs as its own Python process so a slow source never blocks the others.
    A failed task keeps the complete rows it wrote and is reported; the slot check before packing
    decides whether the remaining headroom covers it. Too many failures abort the collection."""
    if workers <= 1:
        return [run_task(t) for t in tasks]
    import threading
    folder.mkdir()
    here = Path(__file__).resolve().parent
    limit = max(1, len(tasks) // 4)
    failed, lock, stop, live = [], threading.Lock(), threading.Event(), {}

    def failure(task, why):
        with lock:
            failed.append(task.name)
            if len(failed) > limit and not stop.is_set():
                stop.set()
                print(f"ABORT: {len(failed)} tasks failed; stopping the others", flush=True)
                for proc in list(live.values()):
                    proc.terminate()
        print(f"  FAILED {task.name}.{task.shard}: {why}", flush=True)
        return [task.name, task.shard, {"rows_read": 0, "dropped": {}, "written": {}, "tokens_est": {},
                                        "files": {}, "errors": [why], "shortfall": {o: round(t["tokens"])
                                        for o, t in task.targets.items()}}]

    def one(i, task):
        if stop.is_set():
            return failure(task, "skipped after abort")
        spec, result = folder / f"{i}.task.json", folder / f"{i}.result.json"
        spec.write_text(json.dumps(asdict(task)))
        # Output streams straight to the job log so progress is visible while it runs.
        proc = subprocess.Popen([sys.executable, "-u", "-m", "collect", "--task", str(spec), "--result", str(result)],
                                cwd=here)
        live[i] = proc
        killed = False
        while True:
            try:
                code = proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                if task.deadline and time.time() > task.deadline + HARD_GRACE:
                    print(f"  killing {task.name}.{task.shard}: stuck past the collection deadline", flush=True)
                    proc.kill()
                    killed = True
        live.pop(i, None)
        if (code or killed) and result.exists():
            r = json.loads(result.read_text())          # last saved progress still counts
            r[2].setdefault("errors", []).append("killed at deadline" if killed else f"exit code {code}")
            print(f"  partial {r[0]}.{r[1]}: read {r[2]['rows_read']:,} ({r[2]['errors'][-1]})", flush=True)
            return r
        if code or not result.exists():
            return failure(task, f"exit code {code}")
        r = json.loads(result.read_text())
        print(f"  done {r[0]}.{r[1]}: read {r[2]['rows_read']:,} shortfall {r[2]['shortfall']}"
              + (f" errors {len(r[2]['errors'])}" if r[2].get("errors") else ""), flush=True)
        return r

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, range(len(tasks)), tasks))
    if stop.is_set():
        raise RuntimeError(f"Collection aborted: {len(failed)} of {len(tasks)} tasks failed")
    return results


def interleave(parts, dest, seed):
    """Merge part files so every prefix keeps the planned source proportions."""
    rng = random.Random(seed)
    files = [p.open("rb") for p in parts]
    remaining = [p.stat().st_size for p in parts]
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    try:
        with dest.open("xb") as out:
            while any(remaining):
                i = rng.choices(range(len(files)), weights=remaining)[0]
                line = files[i].readline()
                if not line or not line.endswith(b"\n"):   # end of file, or a line cut off by a crash
                    remaining[i] = 0
                    continue
                remaining[i] = max(remaining[i] - len(line), 1 if line else 0)
                out.write(line)
                rows += 1
    finally:
        for f in files:
            f.close()
    return rows


def collect(work, tokens, sft_unique, workers=8, hub=None, seed=1234, pre=None, deadline=0):
    """Write sources/ under work and return the provenance manifest. Never reuses a folder."""
    work = Path(work).absolute()
    work.mkdir(parents=True, exist_ok=False)
    pre = pre or preflight(hub)
    t0 = time.time()
    groups, table = quotas(tokens, sft_unique)
    bench = work / "benchmarks.json"
    texts = pre["bench"]
    bench.write_text(json.dumps(texts))
    print(f"stage benchmarks: {len(texts):,} items", flush=True)
    tasks = []
    for name, targets in table.items():
        src = SOURCES[name]
        files = pre["files"][name]
        k = min(src.shards, len(files))
        for s in range(k):
            share = {o: dict(t, tokens=t["tokens"] / k) for o, t in targets.items()}
            tasks.append(Task(name, s, k, files[s::k], share, str(work / "parts"), str(bench), hub, deadline))
    # Expected work: quota tokens, doubled for code sources where about half the rows fail the edu filter.
    def work_of(t):
        return sum(o["tokens"] for o in t.targets.values()) * (2 if t.name.startswith("stack-") else 1)
    tasks.sort(key=work_of, reverse=True)
    print(f"collecting {len(tasks)} tasks with {workers} workers", flush=True)
    results = run_tasks(tasks, workers, work / "tasks")
    short = {f"{n}.{s}": st["shortfall"] for n, s, st in results if st["shortfall"]}
    print("stage merge: interleaving sources per slot", flush=True)
    sources = work / "sources"
    merged = {}
    for out_dir in sorted({p.parent for p in (work / "parts").glob("*/*/*.jsonl")}):
        output = f"{out_dir.parent.name}/{out_dir.name}"
        phase, slot = output.split("/")
        dest = (sources / "validation.jsonl" if output == "val/pretrain" else
                sources / "sft" / "validation.jsonl" if output == "val/sft" else sources / phase / f"{slot}.jsonl")
        merged[output] = interleave(sorted(out_dir.glob("*.jsonl")), dest, seed)
    per_source = {}
    for name, shard, st in sorted(results):
        agg = per_source.setdefault(name, {"rows_read": 0, "dropped": Counter(), "written": Counter(),
                                           "tokens_est": Counter(), "files": {}})
        agg["rows_read"] += st["rows_read"]
        for k in ("dropped", "written", "tokens_est"):
            agg[k].update(st[k])
        agg["files"].update(st["files"])
        agg.setdefault("errors", []).extend(st.get("errors", []))
    manifest = dict(
        collector=VERSION, tokens=tokens, sft_unique=sft_unique, groups=groups, seconds=round(time.time() - t0),
        outputs=merged, shortfall=short, coverage=coverage(table, per_source),
        sources={n: dict(repo=SOURCES[n].repo, revision=SOURCES[n].rev, license=SOURCES[n].license,
                         **{k: dict(v) if isinstance(v, Counter) else v for k, v in agg.items()})
                 for n, agg in per_source.items()},
        benchmarks=[dict(repo=r, revision=v, files=g) for r, v, g, _ in BENCHMARKS],
    )
    (work / "provenance.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def coverage(table, per_source):
    """Estimated tokens collected per output divided by what packing consumes (no headroom)."""
    need, got = Counter(), Counter()
    for name, outs in table.items():
        for out, t in outs.items():
            need[out] += t["tokens"] / HEADROOM[t["mode"]]
            got[out] += per_source.get(name, {}).get("tokens_est", {}).get(out, 0)
    return {o: round(got[o] / need[o], 3) for o in sorted(need)}


def publish(data, dest, extra):
    """Copy verified shards into a side folder, verify the copy, then rename it into place, so a
    failed copy never leaves a half-written dest that blocks the next run."""
    data, dest = Path(data), Path(dest)
    side = dest.with_name(f"{dest.name}.partial-{int(time.time())}")
    side.mkdir(parents=True, exist_ok=False)
    for part in sorted(p for p in data.iterdir() if p.is_dir()):
        shutil.copytree(part, side / part.name)
    for name, path in extra.items():
        shutil.copyfile(path, side / name)
    shutil.copyfile(data / "meta.json", side / "meta.json")
    verify(side)
    os.rename(side, dest)


def heartbeat(work, stop):
    """Every minute: container memory and free disk, so a filling /tmp or RAM shows up early."""
    def mem():
        for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
            try:
                return int(Path(path).read_text()) / 2**30
            except (OSError, ValueError):
                pass
        return -1
    while not stop.wait(60):
        free = shutil.disk_usage(work).free / 2**30
        print(f"sys mem={mem():.1f}GiB disk_free={free:.0f}GiB", flush=True)


def _rescue(work, rescue, sources=True):
    if not rescue:
        return
    rescue = Path(rescue)
    rescue.mkdir(parents=True, exist_ok=True)
    if (work / "provenance.json").exists():
        shutil.copyfile(work / "provenance.json", rescue / "provenance.json")
    if sources and (work / "sources").exists() and not (rescue / "sources").exists():
        print(f"stage rescue: saving collected sources to {rescue}", flush=True)
        shutil.copytree(work / "sources", rescue / "sources")


def prepare(work, dest, tokens, sft_unique, workers=8, hub=None, pre=None, rescue=None,
            collect_by=0, save_first_after=0):
    """Collect, pack and verify on local disk, then publish to dest.
    collect_by: epoch seconds when collection stops and keeps what it has.
    save_first_after: if packing would start after this time, save sources to rescue first.
    rescue: folder that receives provenance and collected sources if anything after collection fails."""
    import threading
    work, dest = Path(work), Path(dest)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Use a new output folder.")
    work.mkdir(parents=True, exist_ok=False)
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(work, stop), daemon=True).start()
    try:
        manifest = collect(work / "run", tokens, sft_unique, workers, hub, pre=pre, deadline=collect_by)
        run = work / "run"
        try:
            print("coverage (collected / needed):", json.dumps(manifest["coverage"]), flush=True)
            if manifest["shortfall"]:
                print("WARNING source shortfalls:", json.dumps(manifest["shortfall"]), flush=True)
            # SFT and chat estimates are exact or close; text estimates come from measured bytes per token.
            low = {o: c for o, c in manifest["coverage"].items() if c < 1.02}
            if low:
                raise RuntimeError(f"Collected too little for {low}; not packing. See provenance.json.")
            if save_first_after and time.time() > save_first_after:
                _rescue(run, rescue)
            print(f"stage pack: collection took {manifest['seconds']}s", flush=True)
            t = time.time()
            meta = build(run / "sources", run / "data", tokens, sft_unique)
            print(f"stage verify: packing took {round(time.time() - t)}s", flush=True)
            verify(run / "data")
            manifest["pack_seconds"] = round(time.time() - t)
            (run / "provenance.json").write_text(json.dumps(manifest, indent=2))
            print("stage publish: copying shards to the Volume", flush=True)
            publish(run / "data", dest, {"provenance.json": run / "provenance.json"})
        except BaseException:
            _rescue(run, rescue)
            raise
    finally:
        stop.set()
    print("stage done", flush=True)
    return dict(meta=meta, manifest=manifest)


def check(hub=None):
    """List files at the pinned revisions and read parquet footers or one JSON line."""
    import pyarrow.parquet as pq
    hub = make_hub(hub) if hub else Hub(os.environ.get("HF_TOKEN"), block=2**18)
    report = {}
    for name, src in SOURCES.items():
        files = resolve(hub, src)
        if src.fmt == "parquet":
            with hub.open(src.repo, src.rev, files[0]) as f:
                cols = pq.ParquetFile(f).schema_arrow.names
        else:
            row = next(r for _, r in rows_of(hub, replace(src, interleave=False), files[:1]))
            cols = list(row)
        need = list(src.columns or [])
        missing = [c for c in need if c not in cols]
        report[name] = dict(files=len(files), columns=cols[:12], missing=missing)
        print(name, json.dumps(report[name]), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--task")
    p.add_argument("--result")
    p.add_argument("--tokens", type=int, default=3_000_000_000)
    p.add_argument("--sft-unique", type=int, default=25_000_000)
    a = p.parse_args()
    if a.task:
        run_task(Task(**json.loads(Path(a.task).read_text())), a.result)
    elif a.check:
        check()
    else:
        groups, table = quotas(a.tokens, a.sft_unique)
        print(json.dumps(groups))
        total = Counter()
        for name, outs in table.items():
            src = SOURCES[name]
            parts = []
            for o in ordered(outs):
                t = outs[o]["tokens"]
                total[o.split("/")[0]] += t
                parts.append(f"{o}={t/1e6:.1f}M")
            print(f"{name:24} {src.license[:24]:24} " + ", ".join(parts))
        print({k: f"{v/1e6:.0f}M" for k, v in total.items()})
