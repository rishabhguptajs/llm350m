"""Run collect.py transforms on real Hub preview rows, in memory only.
  python -I research/sources/real_rows.py
Reports, per source, how many preview rows each output mode would accept.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from collect import SOURCES, chat_ok, fit_chat  # noqa: E402
from token_eval import viewer  # noqa: E402
from tokenizer import encoding  # noqa: E402

CONFIGS = {  # viewer dataset/config for each preview-able source
    "cosmo-openstax": ("HuggingFaceTB/cosmopedia", "openstax"),
    "numina-tir": ("AI-MO/NuminaMath-TIR", "default"),
    "omr-tir": ("nvidia/OpenMathReasoning", "default", "tir"),
    "self-oss-instruct": ("bigcode/self-oss-instruct-sc2-exec-filter-50k", "default"),
    "opc-edu-instruct": ("OpenCoder-LLM/opc-sft-stage2", "educational_instruct"),
    "smol-magpie-ultra": ("HuggingFaceTB/smoltalk", "smol-magpie-ultra"),
    "smol-rewrite": ("HuggingFaceTB/smoltalk", "smol-rewrite"),
    "smol-summarize": ("HuggingFaceTB/smoltalk", "smol-summarize"),
    "everyday-conversations": ("HuggingFaceTB/smoltalk", "everyday-conversations"),
    "smol-constraints": ("HuggingFaceTB/smoltalk", "smol-constraints"),
    "tulu3-if": ("allenai/tulu-3-sft-personas-instruction-following", "default"),
    "apigen": ("HuggingFaceTB/smoltalk", "apigen-80k"),
}


def main():
    enc = encoding()
    report = {}
    for name, (ds, cfg, *split) in CONFIGS.items():
        src = SOURCES[name]
        try:
            rows = viewer(ds, cfg, [0, 1000], split=split[0] if split else "train")
        except Exception as e:
            report[name] = {"error": str(e)[:150]}
            print(name, report[name], flush=True)
            continue
        r = dict(rows=len(rows), text=0, chat_valid=0, sft_fit=0, sft_tokens=0)
        for row in rows:
            if src.text and src.text(row):
                r["text"] += 1
            chat = src.chat(row) if src.chat else None
            if chat and chat_ok(enc, chat):
                r["chat_valid"] += 1
                cut, n = fit_chat(enc, chat)
                if cut:
                    r["sft_fit"] += 1
                    r["sft_tokens"] += n
        r["sft_mean_tokens"] = round(r.pop("sft_tokens") / max(r["sft_fit"], 1))
        report[name] = r
        print(name, json.dumps(r), flush=True)
    (Path(__file__).with_name("real_rows.json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
