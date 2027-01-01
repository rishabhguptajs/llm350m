"""Small offline fixtures for the complete mixed-data training path."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from data import packed_data
from evaluate import evaluate
import hellaswag
from mixture import MIX, build, verify
from model import LM, PRESETS
from sample import load_model
from tokenizer import chat_tokens, encoding
from train import TrainConfig, train


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def messages(title):
    return [{"role": "user", "content": title}, {"role": "assistant", "content": "four"}]


def fixtures(root):
    source = root / "inputs"
    write(source / "validation.jsonl", [{"text": "This is held out. " * 40}])
    write(source / "sft/validation.jsonl", [{"messages": messages("Two plus two?")}])
    for stage, weights in MIX.items():
        for key in weights:
            path = source / stage / f"{key}.jsonl"
            if stage == "sft" and key != "replay":
                write(path, ({"messages": messages(f"{key} {i} two plus two?")} for i in range(300)))
            else:
                write(path, ({"text": f"{stage}/{key} sample {i}. " + "token stream example. " * 30}
                             for i in range(250)))
    return build(source, root / "data", tokens=16000, sft_unique=3200, seq_len=32)


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        work = Path(".bench-local")
        work.mkdir(exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="pipeline-", dir=work))
        cls.meta = fixtures(cls.root)
        print("Local artifacts", cls.root)

    def config(self, out, **opts):
        return TrainConfig(preset="tiny-gqa", seq_len=32, micro_batch=2, grad_accum=2,
                           device="cpu", data_dir=str(self.root/"data"), out_dir=str(self.root/out),
                           log_every=1, eval_every=5, eval_batches=1, sample_every=0, ckpt_every=3,
                           warmup_steps=1, **opts)

    def test_model_and_tokenizer(self):
        with torch.device("meta"):
            self.assertEqual(LM(PRESETS["349m"]).num_params(), 349105152)
            self.assertEqual(LM(PRESETS["350m"]).num_params(), 350405632)
        enc = encoding()
        self.assertEqual(enc.n_vocab, 32768)
        for text in ["def f(x):\n    return x + 2\n", "2 × π = 6.28", "hello 🌍"]:
            self.assertEqual(enc.decode(enc.encode_ordinary(text)), text)
        ids, m = chat_tokens(enc, messages("2+2"))
        pref, _ = chat_tokens(enc, messages("2+2")[:1], prompt=True)
        self.assertEqual(ids[:len(pref)], pref)
        self.assertFalse(any(m[:len(pref)]))
        self.assertEqual(enc.decode([x for x,a in zip(ids,m) if a]),"four<|endoftext|>")

    @torch.no_grad()
    def test_attention(self):
        model = LM(PRESETS["tiny-gqa"]).eval()
        x = torch.randint(0,32768,(1,10))
        ref = model(x,all_logits=True)[0]
        cache = [[] for _ in model.blocks]
        model(x[:,:9],cache=cache)
        actual = model(x[:,9:],cache=cache)[0]
        torch.testing.assert_close(actual,ref[:,9:],atol=1e-5,rtol=1e-5)
        self.assertEqual(cache[0][0].shape,(1,1,10,16))
        torch.testing.assert_close(model(x[:,:4])[0],ref[:,3:4],atol=1e-5,rtol=1e-5)

    def test_manifest_and_masks(self):
        self.assertEqual(verify(self.root/"data"), self.meta)
        for stage,info in self.meta["phases"].items():
            for key,pct in MIX[stage].items():
                self.assertEqual(info["sources"][key]["rows"]*100,info["rows"]*pct)
        cfg = self.config("scratch")
        packed, val, _ = packed_data(cfg, True)
        x,y = val.get_eval_batch(0,1)
        self.assertEqual(encoding().decode(y[y!=-100].tolist()),"four<|endoftext|>")
        self.assertLess(x.max(),32768)
        cfg.seq_len=64
        with self.assertRaises(ValueError):
            packed_data(cfg,False)
        with self.assertRaises(FileExistsError):
            build(self.root/"inputs", self.root/"data", tokens=16000, sft_unique=3200, seq_len=32)

    def test_run(self):
        cfg=self.config("base",max_steps=10)
        def interrupt():
            raise InterruptedError("fixture interruption")
        self.assertRaises(InterruptedError,train,cfg,interrupt)
        result=train(cfg)
        self.assertEqual(result["step"],10)
        base=self.root/"base"
        ck=torch.load(base/"latest.pt",map_location="cpu",weights_only=True)
        self.assertEqual(ck["data_state"]["anneal_step"],8)
        self.assertTrue((base/"pre_decay.pt").is_file())
        logs=[json.loads(row) for row in (base/"log.jsonl").read_text().splitlines()]
        self.assertEqual([r["phase"] for r in logs if "phase" in r],["foundation"]*8+["anneal"]*2)
        # Resume must be exactly reproducible, including all model tensors.
        train(self.config("control",max_steps=10))
        full=torch.load(self.root/"control/final_model.pt",map_location="cpu",weights_only=True)
        for k,p in ck["model"].items():
            torch.testing.assert_close(p,full["model"][k],rtol=0,atol=0)
        result=train(self.config("sft",sft_from=str(base/"final_model.pt"),max_steps=4,lr=.0001))
        self.assertEqual(result["step"],4)
        self.assertTrue(math.isfinite(result["val_loss"]))
        m=load_model(self.root/"sft/final_model.pt","cpu")
        bench=self.root/"evaluation.jsonl"
        write(bench,[{"text":"Two plus two equals four.","group":"math"},
                     {"prompt":"2+2?","answer":"four","chat":True,"group":"chat"}])
        r=evaluate(m,bench,max_new=3)
        self.assertTrue(math.isfinite(r["math"]["bits_per_byte"]))
        self.assertEqual(r["chat"]["questions"],1)
        choices=self.root/"choices.jsonl"
        write(choices,[dict(ctx="A cup holds",endings=["water","sky","up","ran"],label=0)])
        self.assertEqual(hellaswag.evaluate(m,"cpu",choices)["n"],1)
        res=train(self.config("pilot",max_steps=10,save_checkpoints=False))
        self.assertTrue(res["tok_s"]>0 and res["fingerprint"])
        self.assertFalse((self.root/"pilot/final_model.pt").exists())


if __name__=="__main__":
    unittest.main()
