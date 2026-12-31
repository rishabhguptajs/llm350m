"""Versioned 32K byte BPE. The local rank table is the prefix of cl100k_base."""
import base64
import hashlib
from functools import lru_cache
from pathlib import Path

NAME = "cl32k-v1"
DIGEST = "cef49320b5d32e57bfcd53e567c099b935104d24b7f8cb7fc1f76f64e5c793cc"
PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""


@lru_cache
def encoding(name=NAME):
    import tiktoken
    if name == "gpt2":
        return tiktoken.get_encoding("gpt2")
    if name != NAME:
        raise ValueError(f"Unknown tokenizer {name}")
    raw = Path(__file__).with_name("cl32k.tiktoken").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Wrong cl32k rank table")
    ranks = {base64.b64decode(k): int(v) for k, v in (line.split() for line in raw.splitlines())}
    return tiktoken.Encoding(name=NAME, pat_str=PATTERN, mergeable_ranks=ranks,
                             special_tokens={"<|endoftext|>": 32767}, explicit_n_vocab=32768)


def chat_tokens(enc, messages, *, prompt=False):
    """Encode the same turn boundaries at training and inference."""
    ids, mask = [], []
    expected = "user"
    for i, message in enumerate(messages):
        role, content = message["role"], message["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty chat message")
        if role != expected and not (i == 0 and role == "system"):
            raise ValueError(f"Unexpected role {role}")
        header = enc.encode_ordinary(f"<|{role}|>\n")
        body = enc.encode_ordinary(content) + [enc.eot_token]
        ids.extend(header + body)
        mask.extend([False] * len(header) + [role == "assistant"] * len(body))
        expected = "assistant" if role == "user" else "user"
    if not messages or expected != ("assistant" if prompt else "user") or (not prompt and not any(mask)):
        raise ValueError("Expected a final user message for prompting or assistant message for training")
    if prompt:
        header = enc.encode_ordinary("<|assistant|>\n")
        ids.extend(header)
        mask.extend([False] * len(header))
    return ids, mask
