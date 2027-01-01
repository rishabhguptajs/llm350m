"""Convert an llm350m checkpoint to a standard Hugging Face Llama model folder.

  python src/export_hf.py --ckpt models/llm350m-chat.pt --out release/llm350m-sft --chat
  python src/export_hf.py --ckpt runs/349m/final_model.pt --out release/llm350m-base

The result loads with transformers' AutoModelForCausalLM and AutoTokenizer, no custom code.
Three things differ from the training code and are handled here:
  - attention uses one fused qkv matrix; Llama has separate q, k and v projections
  - our RoPE rotates interleaved pairs (0,1), (2,3) ...; Llama rotates halves (i, i + d/2),
    so the q and k rows of every head are reordered (the attention scores do not change)
  - the tokenizer is a tiktoken rank file; it becomes tokenizer.json with the same split pattern
Run verify_hf.py afterwards to check tokens, chat prompts, logits and greedy text against the original.
"""
import argparse
import json
from pathlib import Path

import torch

from tokenizer import NAME, PATTERN, encoding

ROOT = Path(__file__).resolve().parent
EOT = "<|endoftext|>"
# Same turn layout as tokenizer.chat_tokens: "<|role|>\n" + content + <|endoftext|>.
# The role headers are plain text, only <|endoftext|> is a special token.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|' + message['role'] + '|>\n' + message['content'] + '<|endoftext|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
)


def interleaved_to_halves(w, heads, head_dim):
    """Reorder each head's rows from pairs (0,1),(2,3)... to (0..d/2-1),(d/2..d-1)."""
    return w.view(heads, head_dim // 2, 2, -1).transpose(1, 2).reshape(heads * head_dim, -1)


def llama_config(cfg):
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size=cfg["vocab_size"], hidden_size=cfg["d_model"], intermediate_size=cfg["ffn_hidden"],
        num_hidden_layers=cfg["n_layer"], num_attention_heads=cfg["n_head"],
        num_key_value_heads=cfg["n_kv_head"] or cfg["n_head"], head_dim=cfg["d_model"] // cfg["n_head"],
        max_position_embeddings=cfg["max_seq_len"], rms_norm_eps=cfg["norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
        tie_word_embeddings=cfg["tie_embeddings"], hidden_act="silu",
        bos_token_id=None, eos_token_id=cfg["vocab_size"] - 1, pad_token_id=None,
        attention_bias=False, mlp_bias=False, architectures=["LlamaForCausalLM"],
    )


def convert_state(sd, cfg):
    d, h = cfg["d_model"], cfg["n_head"]
    kv, hd = cfg["n_kv_head"] or h, d // h
    out = {"model.embed_tokens.weight": sd["embed.weight"], "model.norm.weight": sd["norm.weight"]}
    if not cfg["tie_embeddings"]:
        out["lm_head.weight"] = sd["lm_head.weight"]
    for i in range(cfg["n_layer"]):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        wq, wk, wv = sd[p + "attn.qkv.weight"].split((d, kv * hd, kv * hd), dim=0)
        out |= {
            q + "input_layernorm.weight": sd[p + "attn_norm.weight"],
            q + "post_attention_layernorm.weight": sd[p + "ffn_norm.weight"],
            q + "self_attn.q_proj.weight": interleaved_to_halves(wq, h, hd),
            q + "self_attn.k_proj.weight": interleaved_to_halves(wk, kv, hd),
            q + "self_attn.v_proj.weight": wv,
            q + "self_attn.o_proj.weight": sd[p + "attn.proj.weight"],
            q + "mlp.gate_proj.weight": sd[p + "ffn.gate.weight"],
            q + "mlp.up_proj.weight": sd[p + "ffn.up.weight"],
            q + "mlp.down_proj.weight": sd[p + "ffn.down.weight"],
        }
    return {k: v.contiguous() for k, v in out.items()}


# Oniguruma (used by tokenizers) reads "{1,3}+" as "repeat a group of 1 to 3", not possessive.
# Plain {1,3} splits digits the same way tiktoken does.
HF_PATTERN = PATTERN.replace(r"\p{N}{1,3}+", r"\p{N}{1,3}")


def hf_tokenizer(chat):
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import TikTokenConverter
    enc = encoding(NAME)   # checks the rank table digest
    tok = TikTokenConverter(vocab_file=str(ROOT / "cl32k.tiktoken"), pattern=HF_PATTERN,
                            extra_special_tokens={EOT: enc.eot_token}).converted()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=EOT, pad_token=EOT,
                                   model_max_length=1024, clean_up_tokenization_spaces=False)
    if chat:
        fast.chat_template = CHAT_TEMPLATE
    return fast


def export(ckpt, out, chat, dtype="float32"):
    from transformers import GenerationConfig, LlamaForCausalLM
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = ck["model_config"]
    if cfg.get("tokenizer") != NAME:
        raise ValueError(f"Only {NAME} checkpoints can be exported, got {cfg.get('tokenizer')}")
    config = llama_config(cfg)
    config.dtype = dtype
    model = LlamaForCausalLM(config)
    missing, unexpected = model.load_state_dict(convert_state(ck["model"], cfg), strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]   # tied to embed_tokens
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise RuntimeError("Output head is not tied to the embeddings")
    model = model.to(getattr(torch, dtype)).eval()
    out = Path(out)
    model.save_pretrained(out, safe_serialization=True)
    GenerationConfig(eos_token_id=config.eos_token_id, pad_token_id=config.eos_token_id,
                     do_sample=True, temperature=0.7, top_k=50, max_new_tokens=400).save_pretrained(out)
    hf_tokenizer(chat).save_pretrained(out)
    meta = {k: ck[k] for k in ("step", "tokens_seen", "best_val") if k in ck}
    (out / "llm350m_source.json").write_text(json.dumps({"checkpoint": Path(ckpt).name, **meta}, indent=2) + "\n")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chat", action="store_true", help="add the chat template (SFT model)")
    p.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    a = p.parse_args()
    print(export(a.ckpt, a.out, a.chat, a.dtype))


if __name__ == "__main__":
    main()
