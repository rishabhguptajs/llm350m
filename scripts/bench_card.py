"""Benchmark scorecard image: our models beside published models of similar size (270M to 600M).
  python scripts/bench_card.py            -> benchmarks.html and benchmarks.png (rendered with headless Chrome)
"""
import html
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BENCH = [("mmlu", "MMLU", 25), ("arc_easy", "ARC-E", 25), ("arc_challenge", "ARC-C", 25), ("hellaswag", "HellaSwag", 25),
         ("piqa", "PIQA", 50), ("winogrande", "Wino", 50), ("boolq", "BoolQ", 62.2), ("openbookqa", "OBQA", 25),
         ("gsm8k", "GSM8K", 0), ("math", "MATH", 0), ("humaneval", "HumanEval", 0), ("mbpp", "MBPP", 0)]
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be"]
FLAGGED_SFT = set()   # scores to show with a dagger instead of shading


def ours(path):
    raw = json.loads(Path(path).read_text())
    key = {"minerva_math500": "math"}
    return {key.get(t, t): round(100 * r["value"], 1) for t, r in raw.items() if r.get("value") is not None}


def main():
    models = json.loads((ROOT / "research/baselines.json").read_text())["models"]
    similar = [m for m in models if 0.25 <= m["params_b"] <= 0.62]
    rows = [dict(name="llm350m base", who="ours", params="349M", tokens="2.3B", scores=ours(ROOT / "evals/base.json")),
            dict(name="llm350m SFT", who="ours", params="349M", tokens="2.3B", scores=ours(ROOT / "evals/sft.json"))]
    for m in sorted(similar, key=lambda m: (m["params_b"], m["variant"])):
        tok = m.get("training_tokens_t")
        base, _, org = m["name"].partition(" (")
        if m["variant"] == "instruct" and not base.endswith("IT"):
            base += "-IT"
        rows.append(dict(name=f"{base} · {org.rstrip(')')}" if org else base,
                         who=m["variant"], params=f"{m['params_b'] * 1000:.0f}M",
                         tokens=(f"{tok:g}T" if tok else "n/a"), scores=m["scores"]))
    # Shade each column from its chance level to its best shown score.
    best = {k: max([r["scores"][k] for r in rows if k in r["scores"]
                    and not (r["name"] == "llm350m SFT" and k in FLAGGED_SFT)] or [1]) for k, _, _ in BENCH}

    def cell(r, k, chance):
        v = r["scores"].get(k)
        if v is None:
            return '<td class="na">–</td>'
        if r["name"] == "llm350m SFT" and k in FLAGGED_SFT:
            return f'<td class="na">{v:.1f}†</td>'
        t = 0 if best[k] <= chance else max(0.0, min(1.0, (v - chance) / (best[k] - chance)))
        i = round(t * (len(SEQ) - 1))
        ink = "#ffffff" if i >= 6 else "#191919"
        return f'<td style="background:{SEQ[i]};color:{ink}">{v:.1f}</td>'

    body = "".join(
        f'<tr class="{"ours" if r["who"] == "ours" else ""}"><th>{html.escape(r["name"])}</th>'
        f'<td class="meta">{r["params"]}</td><td class="meta">{r["tokens"]}</td>'
        + "".join(cell(r, k, c) for k, _, c in BENCH) + "</tr>" for r in rows)
    head = "".join(f"<th>{lbl}</th>" for _, lbl, _ in BENCH)
    chance = "".join(f"<td>{c:g}</td>" if c else "<td>0</td>" for _, _, c in BENCH)
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>llm350m benchmarks</title><style>
body{{margin:0;background:#ffffff;color:#191919;font:14px -apple-system,system-ui,sans-serif}}
.wrap{{padding:28px 32px;width:1240px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:#666;font-size:13px;margin-bottom:16px}}
table{{border-collapse:separate;border-spacing:2px;width:100%}}th,td{{padding:8px 6px;text-align:center;font-size:13px}}
thead th{{color:#666;font-weight:600;font-size:12px}}tbody th{{text-align:left;font-weight:500;white-space:nowrap;padding-right:12px}}
td{{border-radius:4px;font-variant-numeric:tabular-nums}}td.meta{{color:#666;background:#f6f6f6}}td.na{{color:#9c9c9c;background:#f6f6f6}}
tr.ours th{{font-weight:700}}tr.ours th::before{{content:"";display:inline-block;width:4px;height:14px;background:#257de0;
border-radius:2px;margin-right:8px;vertical-align:-2px}}tr.chance td,tr.chance th{{color:#9c9c9c;font-size:11px;background:none;padding-top:2px}}
.key{{display:flex;align-items:center;gap:8px;color:#666;font-size:12px;margin:14px 0 6px}}
.ramp{{display:flex}}.ramp i{{width:22px;height:12px}}ul{{margin:8px 0 0;padding-left:18px;color:#666;font-size:12px}}li{{margin:3px 0}}
</style></head><body><div class="wrap">
<h1>llm350m vs. published models of similar size</h1>
<div class="sub">Scores in %, higher is better. Our 349M model was trained from scratch on 2.3B tokens for about $21. The others used 0.6T to 36T tokens, about 270 to 16,000 times more.</div>
<table><thead><tr><th style="text-align:left">Model</th><th>Params</th><th>Tokens</th>{head}</tr></thead>
<tbody>{body}<tr class="chance"><th>random guessing</th><td></td><td></td>{chance}</tr></tbody></table>
<div class="key">Shading: from random guessing<span class="ramp">{"".join(f'<i style="background:{c}"></i>' for c in SEQ)}</span>to the best score in each column</div>
<ul>
<li>Our rows: EleutherAI lm-evaluation-harness 0.4.13 (MMLU 5-shot, GSM8K 5-shot, MATH-500 4-shot, MBPP 3-shot, others 0-shot). SFT GSM8K and MATH prompts use the chat format; HumanEval and MBPP run as plain code completions for both models.</li>
<li>Published rows come from each model's card or paper, often with other harnesses and shot counts (Olmicro uses olmo-eval, which reads high on WinoGrande), so treat them as context, not an exact ranking. MATH mixes MATH-500, full MATH and Minerva variants.</li>
<li>Training data was filtered for 13-word overlaps with the GSM8K, MATH, MATH-500, HumanEval, MBPP and HellaSwag evaluation sets. MMLU, ARC, PIQA, WinoGrande, BoolQ and OpenBookQA were not filtered. Published scores: research/baselines.json, retrieved 2026-12-30.</li>
</ul></div></body></html>"""
    out = ROOT / "docs/benchmarks.html"
    out.write_text(doc)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    "--window-size=1304,664", f"--screenshot={ROOT / 'docs/benchmarks.png'}", out.as_uri()],
                   capture_output=True, timeout=120)
    print(ROOT / "docs/benchmarks.png")


if __name__ == "__main__":
    main()
