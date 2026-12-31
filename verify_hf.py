"""Check an exported Hugging Face folder against the original checkpoint. CPU, fp32.

  python verify_hf.py --ckpt models/llm350m-chat.pt --hf release/llm350m-sft --chat

Checks, all must pass:
  1. tokenizer.json gives the same ids as tiktoken on code, prose, unicode, whitespace and digits
  2. (chat) apply_chat_template gives the same ids as tokenizer.chat_tokens
  3. logits match on several prompts
  4. 64-token greedy continuations are identical
"""
import argparse
import sys
from pathlib import Path

import torch

from sample import load_model
from tokenizer import chat_tokens, encoding

ROOT = Path(__file__).resolve().parent
TEXTS = [
    "Hello world", " leading space", "trailing space ", "", "\n\n\n", "   \t  \n  x", "a\r\nb\rc",
    "1234567890 3.14159 1e-10 0x1F 100000000000", "naïve café 東京 😀 Ελληνικά العربية हिन्दी",
    "I'm you're they'll we've she'd IT'S", "def f(x):\n    return x**2  # comment\n\n\n",
    "<|user|>\nliteral header text", "x" * 300, "   " * 50, "!!!???...,,,;;;", "<html><body>\t</body></html>",
]
PROMPTS = ["The capital of France is", "def fibonacci(n):\n", "In 1905, Albert Einstein",
           "Q: What is 12 * 7?\nA:", "東京は"]
CHATS = [
    [{"role": "user", "content": "What is 2 + 2?"}],
    [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Name a prime."}],
    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
     {"role": "user", "content": "Write a haiku about rain.\nKeep it short."}],
]


def fuzz(n=3000, seed=0):
    """Random strings over the characters the split pattern treats differently."""
    import random
    rng = random.Random(seed)
    pieces = ["1", "23", "4567", "89012", " ", "  ", "\t", "\n", "\r\n", "\r", "'s", "'LL", "'ve", "a", "Ab",
              "word", "é", "東京", "😀", "١٢٣", "½", "Ⅻ", ".", "...", "!?", "-", "_", "(", ")", "{", "}", "\"\"\"",
              "#", "$", "€", "\u00a0", "\u2028", "<|", "|>", "x" * 20, "  \n  ", "0x", "1e-"]
    return ["".join(rng.choice(pieces) for _ in range(rng.randint(1, 30))) for _ in range(n)]


def corpus():
    texts = list(TEXTS) + fuzz()
    for f in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.md")):
        texts.append(f.read_text(encoding="utf-8"))
    return texts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--hf", required=True)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--atol", type=float, default=2e-3)
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    fails = []
    ours = load_model(a.ckpt, "cpu").float()
    enc = encoding(ours.cfg.tokenizer)
    tok = AutoTokenizer.from_pretrained(a.hf)
    hf = AutoModelForCausalLM.from_pretrained(a.hf, dtype=torch.float32).eval()

    # 1. tokenizer
    n = 0
    for t in corpus():
        # HF tokenizers turn the literal text <|endoftext|> into the special token, like tiktoken with allowed_special
        want = enc.encode(t, allowed_special="all")
        got = tok.encode(t, add_special_tokens=True)
        n += len(want)
        if got != want:
            i = next((j for j, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            fails.append(f"tokenizer: {t[:40]!r} differs at {i}: {got[i:i+5]} vs {want[i:i+5]}")
        elif tok.decode(got) != t:
            fails.append(f"decode round trip: {t[:40]!r}")
    if tok.encode("a<|endoftext|>b", add_special_tokens=False) != enc.encode("a<|endoftext|>b", allowed_special="all"):
        fails.append("special token <|endoftext|> not mapped to 32767")
    print(f"1. tokenizer: {len(corpus())} texts, {n:,} tokens compared")

    # 2. chat template
    if a.chat:
        for m in CHATS:
            want = chat_tokens(enc, m, prompt=True)[0]
            got = tok.apply_chat_template(m, add_generation_prompt=True, tokenize=True)
            got = got["input_ids"] if isinstance(got, dict) or hasattr(got, "keys") else got
            if list(got) != want:
                fails.append(f"chat template differs for {m[-1]['content'][:30]!r}")
            done = m + [{"role": "assistant", "content": "Sure."}]
            full = tok.apply_chat_template(done, tokenize=True)
            full = full["input_ids"] if hasattr(full, "keys") else full
            if list(full) != chat_tokens(enc, done)[0]:
                fails.append(f"chat template (training form) differs for {m[-1]['content'][:30]!r}")
        print(f"2. chat template: {len(CHATS)} conversations")

    # 3. logits and 4. greedy text
    worst = 0.0
    with torch.no_grad():
        for prompt in PROMPTS + ([tok.apply_chat_template(CHATS[0], add_generation_prompt=True, tokenize=False)]
                                 if a.chat else []):
            ids = enc.encode(prompt, allowed_special="all")
            x = torch.tensor([ids])
            mine, _ = ours(x, all_logits=True)
            theirs = hf(x).logits
            worst = max(worst, (mine - theirs).abs().max().item())
            g1 = ours.generate(x, 64, temperature=0, top_k=0)[0, len(ids):].tolist()
            g2 = hf.generate(x, max_new_tokens=64, do_sample=False, eos_token_id=None,
                             attention_mask=torch.ones_like(x))[0, len(ids):].tolist()
            if g1 != g2[:len(g1)] or len(g2) != 64:
                fails.append(f"greedy text differs for {prompt[:30]!r}: {enc.decode(g1)[:60]!r} vs {enc.decode(g2)[:60]!r}")
    if worst > a.atol:
        fails.append(f"max logit difference {worst:.2e} above {a.atol}")
    print(f"3. logits: max abs difference {worst:.2e} over {len(PROMPTS) + a.chat} prompts")
    print(f"4. greedy 64 tokens: {'identical' if not any(f.startswith('greedy') for f in fails) else 'DIFFERENT'}")
    print(f"\nsample ({'chat' if a.chat else 'base'}): {enc.decode(g2)[:200]!r}")
    if fails:
        print("\nFAILED:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
