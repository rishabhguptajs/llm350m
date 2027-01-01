"""
Generate text from a trained checkpoint (CUDA, Apple MPS or CPU).

  python src/sample.py --ckpt llm350m-base.pt --prompt "The history of the Roman Empire"
  python src/sample.py --ckpt llm350m-sft.pt --chat --prompt "What is photosynthesis?"
"""

import argparse

import torch

from model import LM, ModelConfig
from tokenizer import encoding, chat_tokens


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = LM(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


if __name__ == "__main__":

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="final_model.pt or latest.pt")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max_new_tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--chat", action="store_true")
    a = p.parse_args()

    dev = pick_device(a.device)
    model = load_model(a.ckpt, dev)
    enc = encoding(model.cfg.tokenizer)
    tokens = (chat_tokens(enc, [{"role": "user", "content": a.prompt}], prompt=True)[0]
              if a.chat else enc.encode_ordinary(a.prompt))
    idx = torch.tensor([tokens or [enc.eot_token]], dtype=torch.long, device=dev)
    for i in range(a.n):
        out = model.generate(idx, a.max_new_tokens, a.temperature, a.top_k, eos_id=enc.eot_token)
        print(f"--- sample {i+1} ---\n{enc.decode(out[0, idx.size(1) if a.chat else 0:].tolist())}\n")
