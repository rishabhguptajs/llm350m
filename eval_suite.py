"""Model-card benchmarks through EleutherAI lm-evaluation-harness, adapted to this project's LM.

Runs on Modal (eval_base, eval_sft). Multiple-choice tasks are scored by log-likelihood, with
identical inputs computed once (so MMLU's four answer letters share one forward pass).
Generation tasks use batched greedy decoding with left padding, an attention mask and a KV cache.
HumanEval and MBPP execute generated code, which only happens inside the Modal container.
"""
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tokenizer import chat_tokens, encoding

# (lm-eval task, few-shot examples, metric to report). Shot counts follow common small-model cards.
# Cheap multiple-choice tasks run first so a time limit only ever skips the slowest ones.
SUITE = [
    ("hellaswag", 0, "acc_norm"),
    ("arc_easy", 0, "acc_norm"),
    ("arc_challenge", 0, "acc_norm"),
    ("piqa", 0, "acc_norm"),
    ("winogrande", 0, "acc"),
    ("boolq", 0, "acc"),
    ("openbookqa", 0, "acc_norm"),
    ("mmlu", 5, "acc"),
    ("gsm8k", 5, "exact_match,flexible-extract"),
    ("humaneval", 0, "pass@1,create_test"),
    ("mbpp", 3, "pass_at_1"),
    ("minerva_math500", 4, "math_verify"),
]
MAX_NEW = 384   # generation cap; prompts keep at least the last 640 tokens of a 1,024 context


def _lm_base():
    from lm_eval.api.model import LM
    return LM


class ProjectLM(_lm_base()):
    """lm-eval adapter. chat=True wraps generation prompts in the SFT chat format."""

    def __init__(self, model, batch_tokens=32768, gen_batch=64, chat=False):
        super().__init__()
        self.model = model.eval()
        self.enc = encoding(model.cfg.tokenizer)
        self._dev = next(model.parameters()).device
        self.max_len = model.cfg.max_seq_len
        self.batch_tokens = batch_tokens
        self.gen_batch = gen_batch
        self.chat = chat
        self.eot = self.enc.eot_token

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._dev.type == "cuda")

    def _pair(self, context, continuation):
        # Same convention as lm-eval's HF model: trailing context spaces move to the continuation,
        # and the pair is encoded jointly so the token boundary matches real text.
        n = len(context) - len(context.rstrip())
        if n:
            continuation = context[-n:] + continuation
            context = context[:-n]
        whole = self.enc.encode_ordinary(context + continuation)
        ctx = self.enc.encode_ordinary(context)
        return [self.eot] + ctx, whole[len(ctx):]

    @torch.no_grad()
    def loglikelihood(self, requests, disable_tqdm=False):
        # Requests that share an input (e.g. MMLU's answer letters) are scored from one forward pass.
        wants = {}
        for k, r in enumerate(requests):
            ctx, cont = self._pair(*r.args)
            if not cont:
                cont = [self.eot]
            full = (ctx + cont)[-(self.max_len + 1):]
            n = min(len(cont), len(full) - 1)
            wants.setdefault(tuple(full[:-1]), []).append((k, full[-n:]))
        unique = sorted(wants, key=len, reverse=True)
        out = [None] * len(requests)
        i = 0
        while i < len(unique):
            width = len(unique[i])
            rows = max(1, self.batch_tokens // max(width, 1))
            batch = unique[i:i + rows]
            i += rows
            x = torch.zeros((len(batch), width), dtype=torch.long)
            for b, seq in enumerate(batch):
                x[b, :len(seq)] = torch.tensor(seq)
            with self._autocast():
                logits = self.model(x.to(self._dev), all_logits=True)[0]
            for b, seq in enumerate(batch):
                for k, cont in wants[seq]:
                    lp = F.log_softmax(logits[b, len(seq) - len(cont):len(seq)].float(), dim=-1)
                    target = torch.tensor(cont, device=lp.device)
                    out[k] = (lp.gather(1, target[:, None]).sum().item(),
                              bool((lp.argmax(-1) == target).all().item()))
            del logits
        return out

    @torch.no_grad()
    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        out = []
        for r in requests:
            seq = [self.eot] + self.enc.encode_ordinary(r.args[0])
            total = 0.0
            for j in range(0, len(seq) - 1, self.max_len):
                chunk = torch.tensor([seq[j:j + self.max_len + 1]], device=self._dev)
                with self._autocast():
                    logits = self.model(chunk[:, :-1], all_logits=True)[0].float()
                total += -F.cross_entropy(logits[0], chunk[0, 1:], reduction="sum").item()
            out.append(total)
        return out

    def _prompt(self, context):
        if self.chat:
            ids, _ = chat_tokens(self.enc, [{"role": "user", "content": context}], prompt=True)
            return ids
        return [self.eot] + self.enc.encode_ordinary(context)

    @torch.no_grad()
    def _step(self, idx, keep, cache):
        """One masked forward. idx (B,T); keep (B,S) marks real key positions; cache per layer."""
        m = self.model
        B, T = idx.shape
        past = cache[0][0].size(2) if cache[0] is not None else 0
        S = past + T
        q = torch.arange(past, S, device=idx.device)[:, None]
        k = torch.arange(S, device=idx.device)[None, :]
        mask = ((k <= q)[None, None] & keep[:, None, None, :S]) | (k == q)[None, None]
        x = m.embed(idx)
        cos, sin = m.rope_cos[past:], m.rope_sin[past:]
        from model import apply_rope
        for i, blk in enumerate(m.blocks):
            att = blk.attn
            C = x.size(-1)
            qh, kh, vh = att.qkv(blk.attn_norm(x)).split((C, att.kv_dim, att.kv_dim), dim=2)
            qh = apply_rope(qh.view(B, T, att.n_head, att.head_dim).transpose(1, 2), cos, sin)
            kh = apply_rope(kh.view(B, T, att.kv, att.head_dim).transpose(1, 2), cos, sin)
            vh = vh.view(B, T, att.kv, att.head_dim).transpose(1, 2)
            if cache[i] is not None:
                kh = torch.cat((cache[i][0], kh), 2)
                vh = torch.cat((cache[i][1], vh), 2)
            cache[i] = (kh, vh)
            if att.kv != att.n_head:
                rep = att.n_head // att.kv
                kh, vh = kh.repeat_interleave(rep, 1), vh.repeat_interleave(rep, 1)
            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
            x = x + att.proj(y.transpose(1, 2).reshape(B, T, C))
            x = x + blk.ffn(blk.ffn_norm(x))
        return m.lm_head(m.norm(x[:, -1]))

    @torch.no_grad()
    def generate_batch(self, prompts, max_new, stops):
        """Greedy decoding for a list of token prompts. Returns generated text per prompt."""
        B = len(prompts)
        L = max(len(p) for p in prompts)
        idx = torch.full((B, L), self.eot, dtype=torch.long)
        keep = torch.zeros((B, L + max_new), dtype=torch.bool)
        for b, p in enumerate(prompts):
            idx[b, L - len(p):] = torch.tensor(p)
            keep[b, L - len(p):] = True
        idx, keep = idx.to(self._dev), keep.to(self._dev)
        cache = [None] * len(self.model.blocks)
        out = [[] for _ in range(B)]
        done = [False] * B
        with self._autocast():
            logits = self._step(idx, keep, cache)
        for step in range(max_new):
            nxt = logits.float().argmax(-1)
            for b in range(B):
                if done[b]:
                    continue
                t = int(nxt[b])
                if t == self.eot:
                    done[b] = True
                    continue
                out[b].append(t)
                text = self.enc.decode(out[b][-48:])
                if any(s and s in text for s in stops[b]):
                    done[b] = True
            if all(done) or L + step + 1 >= self.max_len:
                break
            with self._autocast():
                logits = self._step(nxt[:, None], keep, cache)
        texts = []
        for b in range(B):
            text = self.enc.decode(out[b])
            for s in stops[b]:
                if s and s in text:
                    text = text[:text.index(s)]
            texts.append(text)
        return texts

    def generate_until(self, requests, disable_tqdm=False):
        jobs = []
        for i, r in enumerate(requests):
            context, kw = r.args
            until = kw.get("until") or []
            until = [until] if isinstance(until, str) else list(until)
            max_new = min(int(kw.get("max_gen_toks", 256)), MAX_NEW)
            prompt = self._prompt(context)[-(self.max_len - max_new):]
            jobs.append((len(prompt), i, prompt, max_new, until))
        jobs.sort(reverse=True)
        results = [None] * len(jobs)
        for j in range(0, len(jobs), self.gen_batch):
            group = jobs[j:j + self.gen_batch]
            texts = self.generate_batch([g[2] for g in group], max(g[3] for g in group), [g[4] for g in group])
            for g, t in zip(group, texts):
                results[g[1]] = t
        return results


def task_manager(include_path=None):
    from lm_eval.tasks import TaskManager
    return TaskManager(include_path=include_path) if include_path else TaskManager()


def preload(tasks=None, include_path=None):
    """Build every task (downloads and validates its dataset) before any paid slot is reserved."""
    from lm_eval.tasks import get_task_dict
    tm = task_manager(include_path)
    names = [t for t, _, _ in (tasks or SUITE)]
    found = get_task_dict(names, tm)
    print(f"preload ok: {len(found)} task groups", flush=True)
    return found


def run_suite(model, out_dir, chat=False, limit=None, tasks=None, include_path=None, deadline=0):
    """Run the suite and write results.json (per-task metrics) to out_dir.
    deadline: epoch seconds; tasks not started by then are recorded as skipped."""
    import lm_eval
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    lm = ProjectLM(model, chat=chat)
    tm = task_manager(include_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task, shots, metric in (tasks or SUITE):
        t = time.time()
        if deadline and t > deadline:
            summary[task] = dict(shots=shots, metric=metric, value=None, error="skipped: time limit")
            print(f"{task:18} skipped (time limit)", flush=True)
            (out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=str))
            continue
        try:
            res = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=shots, limit=limit, task_manager=tm,
                                          confirm_run_unsafe_code=True, bootstrap_iters=0,
                                          log_samples=False, random_seed=1234, numpy_random_seed=1234,
                                          torch_random_seed=1234, fewshot_random_seed=1234)
            metrics = res["results"][task]
            value = metrics.get(metric if "," in metric else f"{metric},none", metrics.get(metric))
            if value is None:   # metric key spelled differently: take the first reported score
                value = next((v for k, v in metrics.items() if isinstance(v, (int, float))
                              and "stderr" not in k and k != "alias"), None)
            summary[task] = dict(shots=shots, metric=metric, value=None if value is None else float(value),
                                 seconds=round(time.time() - t), all=metrics)
        except Exception as e:      # one broken task never loses the others
            summary[task] = dict(shots=shots, metric=metric, value=None, error=f"{type(e).__name__}: {e}"[:500])
        print(f"{task:18} {summary[task].get('value')} ({summary[task].get('seconds', '-')}s)", flush=True)
        (out_dir / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
