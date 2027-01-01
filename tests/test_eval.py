"""Offline checks for the lm-eval adapter on a tiny random model (no downloads)."""
import unittest

import torch
import torch.nn.functional as F

from eval_suite import ProjectLM
from model import LM, PRESETS
from tokenizer import encoding


class Req:
    def __init__(self, *args):
        self.args = args


class Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.model = LM(PRESETS["tiny-gqa"]).eval()
        cls.lm = ProjectLM(cls.model, batch_tokens=64, gen_batch=3)
        cls.enc = encoding()

    def test_batched_generation_matches_sequential(self):
        prompts = ["def add(a, b):", "The capital of France", "1 + 1 =", "x"]
        reqs = [Req(p, {"until": ["\n\n"], "max_gen_toks": 12}) for p in prompts]
        batched = self.lm.generate_until(reqs)
        for p, got in zip(prompts, batched):
            ids = torch.tensor([[self.enc.eot_token] + self.enc.encode_ordinary(p)])
            ref = self.model.generate(ids, 12, temperature=0, top_k=0, eos_id=self.enc.eot_token)[0, ids.size(1):].tolist()
            if ref and ref[-1] == self.enc.eot_token:
                ref.pop()
            text = self.enc.decode(ref)
            if "\n\n" in text:
                text = text[:text.index("\n\n")]
            self.assertEqual(got, text, p)

    def test_loglikelihood_matches_direct(self):
        reqs = [Req("Question: 2+2?\nAnswer:", " 4"), Req("Question: 2+2?\nAnswer:", " 5"),
                Req("The sky is", " blue today"), Req("", "hello")]
        got = self.lm.loglikelihood(reqs)
        for r, (score, greedy) in zip(reqs, got):
            ctx, cont = self.lm._pair(*r.args)
            full = torch.tensor([ctx + cont])
            with torch.no_grad():
                logits = self.model(full[:, :-1], all_logits=True)[0].float()
            lp = F.log_softmax(logits[0, -len(cont):], -1)
            target = full[0, -len(cont):]
            self.assertAlmostEqual(score, lp.gather(1, target[:, None]).sum().item(), places=4)
            self.assertEqual(greedy, bool((lp.argmax(-1) == target).all()))

    def test_rolling_and_chat_prompt(self):
        self.assertLess(self.lm.loglikelihood_rolling([Req("some held out text " * 5)])[0], 0)
        chat = ProjectLM(self.model, chat=True)
        ids = chat._prompt("2+2?")
        self.assertTrue(self.enc.decode(ids).endswith("<|assistant|>\n"))


class HarnessEndToEnd(unittest.TestCase):
    """Full lm-eval path (task building, few-shot, metrics) on local fixture tasks, no downloads."""

    def test_custom_tasks(self):
        import json
        import tempfile
        from pathlib import Path
        import eval_suite
        root = Path(tempfile.mkdtemp(prefix="lmeval-", dir=".bench-local")).resolve()
        rows = [{"q": f"What is {i} plus {i}?", "choices": [str(2 * i), str(2 * i + 1)], "label": 0, "a": str(2 * i)}
                for i in range(6)]
        (root / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (root / "tiny_mc.yaml").write_text(f"""task: tiny_mc
dataset_path: json
dataset_kwargs:
  data_files: {{test: {root / 'data.jsonl'}}}
test_split: test
output_type: multiple_choice
doc_to_text: "Question: {{{{q}}}}\\nAnswer:"
doc_to_choice: choices
doc_to_target: label
metric_list:
  - metric: acc
""")
        (root / "tiny_gen.yaml").write_text(f"""task: tiny_gen
dataset_path: json
dataset_kwargs:
  data_files: {{test: {root / 'data.jsonl'}}}
test_split: test
output_type: generate_until
doc_to_text: "Question: {{{{q}}}}\\nAnswer:"
doc_to_target: a
generation_kwargs:
  until: ["\\n"]
  max_gen_toks: 8
metric_list:
  - metric: exact_match
""")
        torch.manual_seed(5)
        model = LM(PRESETS["tiny-gqa"]).eval()
        tasks = [("tiny_mc", 2, "acc"), ("tiny_gen", 0, "exact_match")]
        out = eval_suite.run_suite(model, root / "out", tasks=tasks, include_path=str(root))
        for name, _, _ in tasks:
            self.assertIsNone(out[name].get("error"), out[name].get("error"))
            self.assertTrue(0 <= out[name]["value"] <= 1)
        self.assertTrue((root / "out/results.json").is_file())


if __name__ == "__main__":
    unittest.main()
