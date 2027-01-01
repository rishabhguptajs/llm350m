"""Offline collector tests. A local folder stands in for the Hub; no network or account needed."""
import gzip
import json
import os
import random
import tempfile
import time
from dataclasses import replace
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import collect
from collect import (SOURCES, Decontam, fit_chat, message_chat, omi_solution, pair_chat, prepare, quotas,
                     stack_text)
from mixture import verify
from tokenizer import chat_tokens, encoding

WORDS = sorted(set((Path(__file__).resolve().parents[1] / "docs/pipeline.md").read_text().replace("\n", " ").split(" ")) - {""})
GSM_QUESTION = ("Natalia sold clips to forty eight of her friends in April and then she sold half as many "
                "clips in May how many clips did Natalia sell altogether in April and May")
FIXTURE_FILES = {
    "stack-python": "stack-edu-0073.json.gz", "stack-c-cpp": "stack-edu-0018.json.gz",
    "stack-js-ts": "stack-edu-0050.json.gz", "stack-java": "stack-edu-0038.json.gz",
    "stack-markdown": "stack-edu-0000.json.gz", "stack-go-rust": "stack-edu-0034.json.gz",
    "stack-shell": "stack-edu-0087.json.gz", "stack-other": "stack-edu-0028.json.gz",
}
LANG = {"stack-python": "Python", "stack-c-cpp": "C++", "stack-js-ts": "JavaScript", "stack-java": "Java",
        "stack-markdown": "Markdown", "stack-go-rust": "Go", "stack-shell": "Shell", "stack-other": "PHP"}


def words(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def write_parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=64)


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r) + "\n" for r in rows).encode()
    path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)


def conversation(rng, i, name, turns=1, long=False):
    msgs = []
    for t in range(turns):
        msgs.append({"role": "user", "content": f"{name} {i}.{t} " + words(rng, 25)})
        msgs.append({"role": "assistant", "content": words(rng, 400 if long else 70)})
    return msgs


def fixtures(root, tokens, sft_unique, seed=5):
    """Enough rows per source for the quota table, plus rows each filter must reject."""
    rng = random.Random(seed)
    _, table = quotas(tokens, sft_unique)
    for name, src in SOURCES.items():
        need = sum(t["tokens"] for t in table.get(name, {}).values()) * 2.2 * src.bpt * (1.6 if name in ("omi1", "smol-magpie-ultra") else 1)
        repo = root / src.repo
        rows, size, i = [], 0, 0
        while size < need:
            body = f"src={name} row {i} " + words(rng, rng.randrange(60, 400))
            if name.startswith("stack-"):
                row = dict(text=body, int_score=3, metadata={"language": LANG[name], "license": "MIT"})
            elif name in ("numina-tir", "omr-tir"):
                key = "solution" if name == "numina-tir" else "generated_solution"
                row = {"problem": f"{name} problem {i} " + words(rng, 20), key: body}
            elif name == "omi1":
                q = f"omi question {i // 12}"          # 12 solutions per question, capped at 8
                row = dict(question=q, generated_solution=f"Use code <llm-code>print({i})</llm-code> " + words(rng, 12))
            elif name in ("self-oss-instruct", "opc-edu-instruct"):
                key = "response" if name == "self-oss-instruct" else "output"
                row = {"instruction": f"{name} task {i} " + words(rng, 20), key: words(rng, 80)}
            elif src.chat is collect.CHAT:
                long = name == "smol-magpie-ultra" and i % 3 == 0
                row = dict(messages=conversation(rng, i, name, turns=3 if long else 1, long=long))
            else:
                row = dict(text=body)
            rows.append(row)
            size += len(json.dumps(row))
            i += 1
        # Rows that must be rejected.
        if name.startswith("stack-"):
            rows.insert(3, dict(text="LOWSCOREMARK " + words(rng, 50), int_score=2, metadata={"language": LANG[name]}))
            rows.insert(5, dict(text="WRONGLANGMARK " + words(rng, 50), int_score=4, metadata={"language": "Fortran"}))
            rows.insert(7, dict(text="BADUNICODEMARK \ud800 " + words(rng, 50), int_score=3, metadata={"language": LANG[name]}))
            rows.insert(9, dict(text="BADTYPEMARK " + words(rng, 50), int_score="3", metadata={"language": LANG[name]}))
        if name == "finemath-4plus":
            rows.insert(2, dict(text="Worked example. " + GSM_QUESTION + " The answer is 72."))
        if name == "smol-magpie-ultra":
            rows.insert(1, dict(messages=[{"role": "assistant", "content": "ASSISTANTFIRSTMARK"}]))
        pattern = src.files[0]
        if name in FIXTURE_FILES:
            write_lines(repo / FIXTURE_FILES[name], rows)
        elif src.fmt == "parquet":
            write_parquet(repo / pattern.replace("*", "train-00000-of-00001"), rows)
        else:
            write_lines(repo / pattern.replace("*", "1"), rows)
    bench = {"openai/gsm8k": ("main/test-00000-of-00001.parquet", [dict(question=GSM_QUESTION, answer="72")]),
             "EleutherAI/hendrycks_math": ("algebra/test-00000-of-00001.parquet", [dict(problem="Solve x+1=2", solution="1")]),
             "openai/openai_humaneval": ("openai_humaneval/test-00000-of-00001.parquet",
                                         [dict(prompt="def add(a, b):", canonical_solution="return a + b")]),
             "google-research-datasets/mbpp": ("full/test-00000-of-00001.parquet", [dict(text="Write a function", code="pass")])}
    for repo, (path, rows) in bench.items():
        write_parquet(root / repo / path, rows)
    write_lines(root / "HuggingFaceH4/MATH-500/test.jsonl", [dict(problem="What is 1+1?", solution="2")])
    write_parquet(root / "Rowan/hellaswag/data/validation-00000-of-00001.parquet",
                  [dict(ctx="A man is", endings=["a", "b", "c", "d"], label="0")])


class Units(unittest.TestCase):
    def test_transforms(self):
        enc = encoding()
        self.assertIsNone(stack_text(dict(text="x", int_score=2, metadata={"language": "Python"}), {"Python"}))
        self.assertIsNone(stack_text(dict(text="x", int_score=3, metadata={"language": "C"}), {"Python"}))
        self.assertIsNone(stack_text(dict(text="x", int_score=4, metadata={"language": "Python", "is_vendor": True}),
                                     {"Python"}))
        self.assertEqual(stack_text(dict(text="x", int_score=3, metadata='{"language": "Python"}'), {"Python"}), "x")
        self.assertEqual(omi_solution("<llm-code>1</llm-code><llm-code-output>1</llm-code-output>"),
                         "```python\n1``````output\n1```")
        msgs = message_chat({"messages": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]})
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertIsNone(message_chat({"messages": [{"role": "tool", "content": "x"}]}))
        self.assertEqual(pair_chat(dict(q="a", r="b"), "q", "r")[1]["content"], "b")
        long = [{"role": "user", "content": "q " * 50}, {"role": "assistant", "content": "a " * 100},
                {"role": "user", "content": "q2"}, {"role": "assistant", "content": "word " * 3000}]
        cut, n = fit_chat(enc, long)
        self.assertEqual(len(cut), 2)
        self.assertEqual(n, len(chat_tokens(enc, cut)[0]))
        self.assertLessEqual(n, 1025)
        self.assertEqual(fit_chat(enc, long[:1] + [{"role": "assistant", "content": "w " * 3000}]), (None, 0))
        self.assertEqual(fit_chat(enc, [{"role": "assistant", "content": "x"}]), (None, 0))

    def test_hellaswag_conversion(self):
        import io
        import hellaswag
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pylist([dict(ctx="A cup holds", endings=["water", "sky", "up", "ran"], label="0",
                                                  extra=1)]), buf)
        work = Path(tempfile.mkdtemp(prefix="hs-", dir=".bench-local"))
        out = str(work / "val.jsonl")
        self.assertEqual(hellaswag.parquet_to_jsonl(buf.getvalue(), out), 1)
        tokens, mask, label = hellaswag.render(json.loads(Path(out).read_text()), encoding())
        self.assertEqual((label, tokens.shape[0]), (0, 4))

    def test_spread(self):
        order = collect.spread(list(range(19)))
        self.assertEqual(sorted(order), list(range(19)))
        self.assertTrue(any(i >= 15 for i in order[:collect.WINDOW]))   # TS files 15-18 appear early

    def test_decontam(self):
        d = Decontam([GSM_QUESTION])
        words13 = " ".join(GSM_QUESTION.split()[4:17])
        words12 = " ".join(GSM_QUESTION.split()[4:16])
        self.assertTrue(d.hit("Intro. " + words13.upper() + " outro"))
        self.assertFalse(d.hit("Intro. " + words12 + " outro"))
        self.assertFalse(Decontam([]).hit(GSM_QUESTION))

    def test_quotas(self):
        groups, table = quotas(3_000_000_000, 25_000_000)
        self.assertEqual(groups, {"foundation": 23437, "anneal": 5859, "sft": 244})
        # Every slot in every phase draws from at least one catalogued source.
        outs = {o for t in table.values() for o in t}
        for phase, weights in collect.MIX.items():
            for slot in weights:
                self.assertIn(f"{phase}/{slot}", outs)
        self.assertEqual(table["fineweb-edu"]["sft/replay"]["mode"], "text")
        self.assertEqual(table["smol-magpie-ultra"]["sft/chat"]["mode"], "sft")
        self.assertEqual(table["smol-magpie-ultra"]["foundation/chat"]["mode"], "chat")
        self.assertNotIn("val/sft", table["fineweb-edu"])   # SFT validation must be chats only


class EndToEnd(unittest.TestCase):
    TOKENS, SFT = 512_000, 102_400

    @classmethod
    def setUpClass(cls):
        work = Path(".bench-local")
        work.mkdir(exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="collect-", dir=work)).resolve()
        fixtures(cls.root / "hub", cls.TOKENS, cls.SFT)
        with patch.dict(collect.HEADROOM, {"text": 1.8, "chat": 1.8, "sft": 1.5}):
            cls.result = prepare(cls.root / "work", cls.root / "volume", cls.TOKENS, cls.SFT, workers=3,
                                 hub=f"local:{cls.root / 'hub'}")
        print("Collector artifacts", cls.root)

    def rows(self, path):
        return [json.loads(x) for x in path.read_text().splitlines()]

    def test_published(self):
        meta = verify(self.root / "volume")
        self.assertEqual(meta, self.result["meta"])
        self.assertTrue((self.root / "volume/provenance.json").is_file())
        self.assertFalse((self.root / "volume/dedup.sqlite").exists())
        with self.assertRaises(FileExistsError):
            prepare(self.root / "work2", self.root / "volume", self.TOKENS, self.SFT, workers=1,
                    hub=f"local:{self.root / 'hub'}")

    def test_disjoint_and_filtered(self):
        src = self.root / "work/run/sources"
        seen = {}
        for path in sorted(src.rglob("*.jsonl")):
            for row in self.rows(path):
                key = json.dumps(row, sort_keys=True)
                self.assertNotIn(key, seen, f"{path} repeats a row from {seen.get(key)}")
                seen[key] = path
        text = "\n".join(json.dumps(r) for r in seen)
        for banned in ("Natalia sold clips", "LOWSCOREMARK", "WRONGLANGMARK", "ASSISTANTFIRSTMARK", "BADUNICODEMARK", "BADTYPEMARK"):
            self.assertNotIn(banned, text)
        self.assertIn("```python", (src / "foundation/program_math.jsonl").read_text())
        omi = [r["text"] for r in self.rows(src / "foundation/program_math.jsonl") if r["text"].startswith("omi question")]
        for q in {t.split("\n\n")[0] for t in omi}:
            self.assertLessEqual(sum(t.startswith(q + "\n\n") for t in omi), 8)

    def test_sft_rows_fit_and_validation_mixed(self):
        enc = encoding()
        src = self.root / "work/run/sources"
        for path in (src / "sft").glob("*.jsonl"):
            if path.name == "replay.jsonl":
                continue
            for row in self.rows(path):
                self.assertLessEqual(len(chat_tokens(enc, row["messages"])[0]), 1025)
        head = self.rows(src / "validation.jsonl")[:40]
        names = {(r.get("text") or r["messages"][0]["content"]).split(" ")[0] for r in head}
        self.assertGreaterEqual(len(names), 4, "validation rows must interleave categories")

    def test_manifest(self):
        m = json.loads((self.root / "volume/provenance.json").read_text())
        self.assertEqual(m["sources"]["fineweb-edu"]["revision"], SOURCES["fineweb-edu"].rev)
        self.assertEqual(m["sources"]["finemath-4plus"]["dropped"]["benchmark_overlap"], 1)
        self.assertEqual(m["sources"]["stack-python"]["dropped"]["filtered"], 2)
        self.assertEqual(m["sources"]["stack-python"]["dropped"]["bad_unicode"], 1)
        self.assertEqual(m["sources"]["stack-python"]["dropped"]["row_error"], 1)
        self.assertGreater(m["sources"]["omi1"]["dropped"]["cap"], 0)
        self.assertGreater(m["sources"]["smol-magpie-ultra"]["dropped"].get("filtered", 0)
                           + m["sources"]["smol-magpie-ultra"]["dropped"].get("no_matching_output", 0), 0)
        self.assertEqual(m["shortfall"], {})
        self.assertIn("pack_seconds", m)


class Failures(unittest.TestCase):
    """Network failures: flaky reads resume, one dead source degrades, a dead major source stops early."""
    TOKENS, SFT = 512_000, 102_400

    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict(os.environ, {"COLLECT_BACKOFF": "0"})
        cls.env.start()
        collect.BACKOFF = 0
        cls.root = Path(tempfile.mkdtemp(prefix="collect-fail-", dir=".bench-local")).resolve()
        fixtures(cls.root / "hub", cls.TOKENS, cls.SFT)
        cls.pre = collect.preflight(f"local:{cls.root / 'hub'}")

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        collect.BACKOFF = float(os.environ.get("COLLECT_BACKOFF", 10))

    def run_prep(self, name, hub, workers=3, rescue=None):
        with patch.dict(collect.HEADROOM, {"text": 1.8, "chat": 1.8, "sft": 1.5}):
            return prepare(self.root / f"work-{name}", self.root / f"vol-{name}", self.TOKENS, self.SFT,
                           workers=workers, hub=hub, pre=self.pre, rescue=rescue)

    def test_flaky_reads_resume(self):
        r = self.run_prep("flaky", f"local-flaky:{self.root / 'hub'}")
        verify(self.root / "vol-flaky")
        m = r["manifest"]
        self.assertEqual(m["shortfall"], {})
        self.assertFalse(any(s.get("errors") for s in m["sources"].values()))
        self.assertTrue(all(c >= 1.02 for c in m["coverage"].values()))

    def test_preflight_fails_before_reservation(self):
        with self.assertRaises(collect.FakeTimeout):
            collect.preflight(f"local-broken:stack-edu-0087:{self.root / 'hub'}")

    def test_dead_minor_source_degrades(self):
        r = self.run_prep("minor", f"local-broken:stack-edu-0087:{self.root / 'hub'}")
        verify(self.root / "vol-minor")
        m = r["manifest"]
        self.assertTrue(m["sources"]["stack-shell"]["errors"])
        self.assertIn("stack-shell.0", m["shortfall"])
        self.assertGreaterEqual(m["coverage"]["foundation/code"], 1.02)

    def test_pack_failure_rescues_sources(self):
        rescue = self.root / "rescue"
        with patch.object(collect, "build", side_effect=RuntimeError("pack failed")):
            with self.assertRaisesRegex(RuntimeError, "pack failed"):
                self.run_prep("rescue", f"local:{self.root / 'hub'}", workers=1, rescue=rescue)
        self.assertTrue((rescue / "sources/foundation/web.jsonl").stat().st_size > 0)
        self.assertTrue((rescue / "provenance.json").is_file())
        self.assertFalse((self.root / "vol-rescue").exists())

    def test_deadline_keeps_rows(self):
        work = self.root / "deadline"
        work.mkdir()
        task = collect.Task("fineweb-edu", 0, 1, self.pre["files"]["fineweb-edu"],
                            {"foundation/web": {"mode": "text", "tokens": 1e9}}, str(work / "parts"),
                            str(work / "bench.json"), f"local:{self.root / 'hub'}", deadline=time.time() + 0.5)
        (work / "bench.json").write_text("[]")
        real = collect._route

        def slow(*a, **k):
            time.sleep(0.01)
            return real(*a, **k)
        with patch.object(collect, "_route", slow):
            name, shard, stats = collect.run_task(task, work / "result.json")
        self.assertIn("stopped at the collection deadline", stats["errors"])
        self.assertGreater(stats["written"]["foundation/web"], 0)
        self.assertEqual(json.loads((work / "result.json").read_text())[2]["written"]["foundation/web"],
                         stats["written"]["foundation/web"])

    def test_stuck_reader_is_killed(self):
        work = self.root / "hang"
        work.mkdir()
        (work / "bench.json").write_text("[]")
        task = collect.Task("numina-tir", 0, 1, self.pre["files"]["numina-tir"],
                            {"foundation/program_math": {"mode": "text", "tokens": 1e6}}, str(work / "parts"),
                            str(work / "bench.json"), f"local-hang:{self.root / 'hub'}", deadline=time.time())
        t = time.time()
        with patch.object(collect, "HARD_GRACE", 1):
            out = collect.run_tasks([task], 2, work / "tasks")
        self.assertLess(time.time() - t, 40)
        self.assertTrue(out[0][2]["errors"])

    def test_preflight_rejects_unusable_source(self):
        with patch.dict(collect.SOURCES, {"apigen": replace(collect.SOURCES["apigen"], chat=lambda row: None)}):
            with self.assertRaisesRegex(ValueError, "apigen: no usable rows"):
                collect.preflight(f"local:{self.root / 'hub'}")

    def test_dead_major_source_stops_before_packing(self):
        with self.assertRaisesRegex(RuntimeError, "Collected too little"):
            self.run_prep("major", f"local-broken:sample/10BT:{self.root / 'hub'}", workers=1)
        self.assertFalse((self.root / "vol-major").exists())
        self.assertFalse((self.root / "work-major/data").exists())


if __name__ == "__main__":
    unittest.main()
