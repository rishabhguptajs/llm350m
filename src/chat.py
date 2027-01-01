"""Talk to the model in the terminal.
  .venv/bin/python src/chat.py                      # uses models/llm350m-chat.pt
  .venv/bin/python src/chat.py --ckpt path.pt --temperature 0.7
Commands: /reset clears the conversation, /exit quits.
"""
import argparse
import sys

import torch
import torch.nn.functional as F

from sample import load_model, pick_device
from tokenizer import chat_tokens, encoding


def fit(enc, messages, limit):
    """Drop the oldest turns until the prompt leaves room for a reply."""
    while True:
        ids, _ = chat_tokens(enc, messages, prompt=True)
        if len(ids) <= limit or len(messages) <= 1:
            return ids[-limit:], messages
        messages = messages[2:]


@torch.no_grad()
def reply(model, enc, ids, max_new, temperature, top_k, device):
    """Stream one assistant reply token by token with a KV cache. Returns the full text."""
    cache = [[] for _ in model.blocks]
    x = torch.tensor([ids], device=device)
    out, pending = [], b""
    for _ in range(max_new):
        logits, _ = model(x, cache=cache)
        logits = logits[0, -1].float()
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[-1]] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(logits, -1), 1))
        if nxt == enc.eot_token or len(ids) + len(out) + 1 >= model.cfg.max_seq_len:
            break
        out.append(nxt)
        pending += enc.decode_single_token_bytes(nxt)
        try:                                  # print only complete UTF-8 characters
            sys.stdout.write(pending.decode("utf-8"))
            sys.stdout.flush()
            pending = b""
        except UnicodeDecodeError:
            pass
        x = torch.tensor([[nxt]], device=device)
    print()
    return enc.decode(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/llm350m-chat.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_new_tokens", type=int, default=400)
    a = p.parse_args()
    device = pick_device(a.device)
    model = load_model(a.ckpt, device)
    enc = encoding(model.cfg.tokenizer)
    print(f"llm350m chat on {device}. Type a message, /reset to start over, /exit to quit.\n")
    messages = []
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/exit", "/quit"):
            break
        if text == "/reset":
            messages = []
            print("(conversation cleared)\n")
            continue
        messages.append({"role": "user", "content": text})
        ids, messages = fit(enc, messages, model.cfg.max_seq_len - a.max_new_tokens)
        sys.stdout.write("bot> ")
        answer = reply(model, enc, ids, a.max_new_tokens, a.temperature, a.top_k, device)
        messages.append({"role": "assistant", "content": answer or "..."})
        print()


if __name__ == "__main__":
    main()
