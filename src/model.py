"""
Llama-style decoder-only transformer, written from scratch.

Released model is the "349m" preset: 349.1M parameters, 29 layers, width 1024,
16 query heads sharing 4 key/value heads (GQA, head_dim 64), SwiGLU FFN 2688,
RoPE (interleaved pairs), RMSNorm pre-norm, no biases, tied input/output embeddings,
32,768-token cl32k-v1 vocabulary, 1,024-token context.

Runs on CUDA, Apple MPS and CPU. export_hf.py converts a checkpoint to transformers' Llama format.
"""

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50304      # GPT-2 BPE (50257) padded up to a multiple of 128 for speed
    n_layer: int = 24
    n_head: int = 16
    d_model: int = 1024
    ffn_hidden: int = 2688       # SwiGLU hidden size (~2.6x d_model, multiple of 128)
    max_seq_len: int = 2048      # RoPE table size; training seq_len can be shorter
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    n_kv_head: int | None = None
    tokenizer: str = "gpt2"

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "349m": ModelConfig(n_layer=29, n_kv_head=4, vocab_size=32768,
                        max_seq_len=1024, tokenizer="cl32k-v1"),
    "tiny-gqa": ModelConfig(n_layer=2, n_head=4, n_kv_head=1, d_model=64,
                            ffn_hidden=160, vocab_size=32768, max_seq_len=1024,
                            tokenizer="cl32k-v1"),
    # Original baseline
    "350m": ModelConfig(),
    # ~125M, for a cheaper run
    "125m": ModelConfig(n_layer=12, n_head=12, d_model=768, ffn_hidden=2048),
    # ~16M (mostly embeddings), for MPS / CPU smoke tests
    "tiny": ModelConfig(n_layer=4, n_head=4, d_model=256, ffn_hidden=704, max_seq_len=512),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # compute in fp32 for stability, cast back
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def build_rope_cache(seq_len: int, head_dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, inv_freq)            # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D). Rotate pairs (even, odd) with real ops (MPS has weak complex support).
    T = x.size(2)
    cos = cos[:T].to(x.dtype)[None, None]       # (1,1,T,D/2)
    sin = sin[:T].to(x.dtype)[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.kv = self.n_head if cfg.n_kv_head is None else cfg.n_kv_head
        if self.kv <= 0 or self.n_head % self.kv or self.head_dim % 2:
            raise ValueError("Invalid attention dimensions")
        self.kv_dim = self.kv * self.head_dim
        self.qkv = nn.Linear(cfg.d_model, cfg.d_model + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.RESIDUAL_SCALE = True

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split((C, self.kv_dim, self.kv_dim), dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.kv, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache:
                k = torch.cat((cache[0], k), dim=2)
                v = torch.cat((cache[1], v), dim=2)
            cache[:] = [k, v]
        grouped = self.kv != self.n_head
        if grouped and x.device.type == "mps":
            k = k.repeat_interleave(self.n_head // self.kv, dim=1)
            v = v.repeat_interleave(self.n_head // self.kv, dim=1)
            grouped = False
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, enable_gqa=grouped)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.down.RESIDUAL_SCALE = True

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None):
        a = self.attn_norm(x)
        x = x + (self.attn(a, cos, sin) if cache is None else self.attn(a, cos, sin, cache))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class LM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02
            if getattr(m, "RESIDUAL_SCALE", False):
                # GPT-2 style: shrink residual-branch outputs by depth
                std = 0.02 / math.sqrt(2 * self.cfg.n_layer)
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False):
        n = sum(p.numel() for p in self.parameters())  # tied weights counted once
        if non_embedding:
            n -= self.embed.weight.numel()
        return n

    def forward(self, idx, targets=None, all_logits=False, cache=None):
        B, T = idx.shape
        offset = cache[0][0].size(2) if cache is not None and cache[0] else 0
        if offset + T > self.cfg.max_seq_len or (offset and T != 1):
            raise ValueError("Invalid context length or cache update")
        x = self.embed(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.rope_cos[offset:], self.rope_sin[offset:],
                    None if cache is None else cache[i])
        x = self.norm(x)
        if targets is None and not all_logits:
            # inference: only the last position is needed
            return self.lm_head(x[:, [-1], :]), None
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def flops_per_token(self, seq_len: int):
        """Training FLOPs per token (fwd+bwd), PaLM-style estimate incl. attention."""
        N = self.num_params(non_embedding=True) + self.embed.weight.numel()  # lm_head matmul counts
        L, H, Q = self.cfg.n_layer, self.cfg.n_head, self.cfg.d_model // self.cfg.n_head
        return 6 * N + 12 * L * H * Q * seq_len

    def configure_optimizer(self, lr, weight_decay, betas, device_type):
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8, fused=fused)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, eos_id=None):
        cache = [[] for _ in self.blocks]
        for _ in range(max_new_tokens):
            if idx.size(1) > self.cfg.max_seq_len:
                cache = [[] for _ in self.blocks]
            idx_cond = idx[:, -1:] if cache[0] else idx[:, -self.cfg.max_seq_len:]
            logits, _ = self(idx_cond, cache=cache)
            logits = logits[:, -1, :].float() / max(temperature, 1e-5)
            if self.cfg.tokenizer == "gpt2":
                logits[:, 50257:] = -float("inf")
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = (logits.argmax(-1, keepdim=True) if temperature == 0 else
                   torch.multinomial(F.softmax(logits, dim=-1), num_samples=1))
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return idx
