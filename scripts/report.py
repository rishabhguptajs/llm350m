"""Model-card report: our lm-eval results beside published small-model numbers, with charts.
  python scripts/report.py --base evals/base.json --sft evals/sft.json --train-log monitor/train.log --out report.html
Either result file may be missing; the report shows what exists. Writes one self-contained HTML file.
"""
import argparse
import html
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Display order, label, chance level (multiple-choice guessing or majority class; generation tasks are 0).
BENCH = [
    ("mmlu", "MMLU", 25), ("arc_easy", "ARC-Easy", 25), ("arc_challenge", "ARC-Challenge", 25),
    ("hellaswag", "HellaSwag", 25), ("piqa", "PIQA", 50), ("winogrande", "WinoGrande", 50),
    ("boolq", "BoolQ", 62.2), ("openbookqa", "OpenBookQA", 25), ("gsm8k", "GSM8K", 0),
    ("math", "MATH-500", 0), ("humaneval", "HumanEval", 0), ("mbpp", "MBPP", 0),
]
TASK_KEY = {"minerva_math500": "math"}   # lm-eval task name -> report key
PARAMS_B, TOKENS_PER_STEP = 0.349, 524_288
# Scores that measure prompt format rather than skill: shown with a dagger in the table, left out of charts.
FLAGGED = {"sft": {}}


def load_ours(path):
    if not path or not Path(path).exists():
        return {}, {}
    raw = json.loads(Path(path).read_text())
    scores, meta = {}, {}
    for task, r in raw.items():
        key = TASK_KEY.get(task, task)
        if r.get("value") is not None:
            scores[key] = round(100 * float(r["value"]), 1)
        meta[key] = dict(shots=r.get("shots"), metric=r.get("metric"), error=r.get("error"))
    return scores, meta


def train_curve(path):
    if not path or not Path(path).exists():
        return [], []
    steps, vals, last = [], [], 0
    for line in Path(path).read_text(errors="ignore").splitlines():
        if m := re.search(r"step\s+(\d+) \| loss ([\d.]+)", line):
            last = int(m[1])
            steps.append([last * TOKENS_PER_STEP / 1e9, float(m[2]), last])
        elif m := re.search(r"val loss ([\d.]+)", line):
            vals.append([last * TOKENS_PER_STEP / 1e9, float(m[1]), last])
    return steps, vals


CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e6;--context:#b3b3b3;--series-1:#257de0;--series-2:#f47230}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--context:#5c5c5c;
--series-1:#338ced;--series-2:#e76624}}
body{margin:0}.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px -apple-system,system-ui,sans-serif;
padding:28px;max-width:1180px;margin:0 auto}
h1{font-size:24px;margin:0 0 6px}h2{font-size:17px;margin:28px 0 8px}.sub{color:var(--text-secondary);font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--surface-2);border-radius:10px;padding:12px 14px}.tile .k{color:var(--text-secondary);font-size:12px}
.tile .v{font-size:22px;font-weight:600;margin-top:4px}.tile .n{color:var(--text-secondary);font-size:12px}
.card{background:var(--surface-2);border-radius:10px;padding:16px;position:relative}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:0 0 8px}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
svg text{fill:var(--text-secondary);font-size:11px}svg .strong{fill:var(--text-primary);font-size:12px}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--grid);
border-radius:6px;padding:6px 8px;font-size:12px;display:none;max-width:340px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{padding:5px 7px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}tr.ours td{font-weight:600}.scroll{overflow-x:auto}
ul.notes li{margin:4px 0;color:var(--text-secondary)}a{color:var(--series-1)}
"""

JS = r"""
const tipOf = id => document.getElementById(id);
function hover(svg, tip) {
  svg.querySelectorAll('[data-tip]').forEach(el => {
    el.addEventListener('mouseenter', e => { tip.innerHTML = el.dataset.tip; tip.style.display = 'block'; });
    el.addEventListener('mousemove', e => { const r = svg.parentElement.getBoundingClientRect();
      tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 340) + 'px'; tip.style.top = (e.clientY - r.top + 14) + 'px'; });
    el.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
  });
}
document.querySelectorAll('svg[data-hover]').forEach(svg => hover(svg, tipOf(svg.dataset.hover)));
"""


def esc(s):
    return html.escape(str(s), quote=True)


def strip_chart(base, sft, models):
    """One row per benchmark: published models as gray dots, ours highlighted."""
    W, L, R, rowh, T = 1100, 130, 40, 46, 26
    H = T + rowh * len(BENCH) + 26
    sx = lambda v: L + v / 100 * (W - L - R)  # noqa: E731
    g = []
    for v in range(0, 101, 20):
        g.append(f'<line x1="{sx(v)}" x2="{sx(v)}" y1="{T - 8}" y2="{H - 24}" stroke="var(--grid)"/>'
                 f'<text x="{sx(v)}" y="{H - 8}" text-anchor="middle">{v}</text>')
    for i, (key, label, chance) in enumerate(BENCH):
        y = T + i * rowh + rowh / 2
        g.append(f'<text x="{L - 10}" y="{y + 4}" text-anchor="end" class="strong">{esc(label)}</text>')
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y}" y2="{y}" stroke="var(--grid)" stroke-dasharray="2 4"/>')
        if chance:
            g.append(f'<line x1="{sx(chance)}" x2="{sx(chance)}" y1="{y - 10}" y2="{y + 10}" stroke="var(--text-secondary)" '
                     f'stroke-width="1.5" stroke-dasharray="3 2" data-tip="Random guessing: {chance}%"/>')
        for m in models:
            v = m["scores"].get(key)
            if v is None:
                continue
            tip = (f"<b>{esc(m['name'])}</b> ({m['variant']})<br>{label}: <b>{v}</b><br>{m['params_b']*1000:.0f}M params, "
                   f"{'%.2gT' % m['training_tokens_t'] if m.get('training_tokens_t') else 'unknown'} tokens, {m['release']}")
            g.append(f'<circle cx="{sx(v)}" cy="{y}" r="5" fill="var(--context)" stroke="var(--surface-2)" stroke-width="2" '
                     f'data-tip="{esc(tip)}"/>')
        for scores, color, name, dy, off in ((base, "--series-1", "ours base", -14, -5), (sft, "--series-2", "ours SFT", 19, 5)):
            v = scores.get(key)
            if v is None:
                continue
            # Base sits slightly above the row line and SFT slightly below, so equal scores stay visible.
            g.append(f'<circle cx="{sx(v)}" cy="{y + off}" r="6" fill="var({color})" stroke="var(--surface-2)" stroke-width="2" '
                     f'data-tip="<b>llm350m {name[5:]}</b><br>{label}: <b>{v}</b>"/>')
            g.append(f'<text x="{sx(v)}" y="{y + dy}" text-anchor="middle" class="strong" style="font-size:10px">{v}</text>')
    return f'<svg data-hover="tip-strip" viewBox="0 0 {W} {H}" width="100%">{"".join(g)}</svg>'


def scale_chart(base, sft, models, key="hellaswag", label="HellaSwag"):
    """Score against training tokens (log scale): data volume explains most of the gap."""
    W, H, L, R, T, B = 1100, 340, 60, 160, 16, 40
    pts = [(m["training_tokens_t"], m["scores"][key], m) for m in models
           if m.get("training_tokens_t") and m["scores"].get(key) is not None]
    ours_t = None
    if base.get(key) is not None or sft.get(key) is not None:
        ours_t = 0.002
    xs = [p[0] for p in pts] + ([ours_t] if ours_t else [])
    ys = [p[1] for p in pts] + [v for v in (base.get(key), sft.get(key)) if v is not None]
    if not xs:
        return '<div class="sub">No data yet.</div>'
    lx0, lx1 = math.floor(math.log10(min(xs))), math.ceil(math.log10(max(xs)))
    y0, y1 = 20, max(80, math.ceil(max(ys) / 10) * 10)
    sx = lambda t: L + (math.log10(t) - lx0) / max(lx1 - lx0, 1) * (W - L - R)  # noqa: E731
    sy = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)  # noqa: E731
    g = []
    for e in range(lx0, lx1 + 1):
        lab = f"{10**e * 1000:g}B" if e < 0 else f"{10**e:g}T"
        g.append(f'<line x1="{sx(10**e)}" x2="{sx(10**e)}" y1="{T}" y2="{H - B}" stroke="var(--grid)"/>'
                 f'<text x="{sx(10**e)}" y="{H - B + 16}" text-anchor="middle">{lab}</text>')
    for v in range(y0, y1 + 1, 10):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(v)}" y2="{sy(v)}" stroke="var(--grid)"/>'
                 f'<text x="{L - 8}" y="{sy(v) + 4}" text-anchor="end">{v}</text>')
    g.append(f'<text x="{(W - R + L) / 2}" y="{H - 6}" text-anchor="middle">Training tokens (log scale)</text>')
    for t, v, m in pts:
        tip = f"<b>{esc(m['name'])}</b> ({m['variant']})<br>{label}: <b>{v}</b>, {t:g}T tokens, {m['params_b']*1000:.0f}M params"
        g.append(f'<circle cx="{sx(t)}" cy="{sy(v)}" r="6" fill="var(--context)" stroke="var(--surface-2)" stroke-width="2" data-tip="{esc(tip)}"/>')
    for v, color, name, dy in ((base.get(key), "--series-1", "llm350m base", 18), (sft.get(key), "--series-2", "llm350m SFT", -10)):
        if v is not None:
            g.append(f'<circle cx="{sx(ours_t)}" cy="{sy(v)}" r="7" fill="var({color})" stroke="var(--surface-2)" stroke-width="2" '
                     f'data-tip="<b>{name}</b><br>{label}: <b>{v}</b>, about 0.002T tokens"/>'
                     f'<text x="{sx(ours_t) + 12}" y="{sy(v) + dy}" class="strong">{name} {v}</text>')
    return f'<svg data-hover="tip-scale" viewBox="0 0 {W} {H}" width="100%">{"".join(g)}</svg>'


def loss_chart(steps, vals):
    if not steps:
        return '<div class="sub">Training log not available yet.</div>'
    W, H, L, R, T, B = 1100, 300, 50, 90, 12, 34
    xs = [s[0] for s in steps]
    ys = [s[1] for s in steps] + [v[1] for v in vals]
    x0, x1, y0, y1 = 0, max(xs), math.floor(min(ys)), math.ceil(min(max(ys), 11))
    sx = lambda x: L + (x - x0) / max(x1 - x0, 1e-9) * (W - L - R)  # noqa: E731
    sy = lambda y: T + (y1 - min(y, y1)) / max(y1 - y0, 1e-9) * (H - T - B)  # noqa: E731
    g = []
    for i in range(5):
        y = y0 + (y1 - y0) * i / 4
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(y)}" y2="{sy(y)}" stroke="var(--grid)"/>'
                 f'<text x="{L - 8}" y="{sy(y) + 4}" text-anchor="end">{y:.1f}</text>')
        x = x1 * i / 4
        g.append(f'<text x="{sx(x)}" y="{H - 12}" text-anchor="middle">{x:.2f}B</text>')
    path = " ".join(("L" if i else "M") + f"{sx(x):.1f} {sy(y):.1f}" for i, (x, y, _) in enumerate(steps))
    g.append(f'<path d="{path}" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round"/>')
    for x, y, st in vals:
        g.append(f'<circle cx="{sx(x)}" cy="{sy(y)}" r="4.5" fill="var(--series-2)" stroke="var(--surface-2)" stroke-width="2" '
                 f'data-tip="Validation loss <b>{y:.3f}</b> at step {st} ({x:.2f}B tokens)"/>')
    ty, vy = sy(steps[-1][1]), sy(vals[-1][1]) if vals else None
    if vy is not None and abs(ty - vy) < 16:     # keep the two end labels apart
        ty, vy = min(ty, vy) - 8, max(ty, vy) + 8
    g.append(f'<text x="{sx(steps[-1][0]) + 8}" y="{ty + 4}" class="strong">train {steps[-1][1]:.2f}</text>')
    if vals:
        g.append(f'<text x="{sx(steps[-1][0]) + 8}" y="{vy + 4}" class="strong">val {vals[-1][1]:.2f}</text>')
    return f'<svg data-hover="tip-loss" viewBox="0 0 {W} {H}" width="100%">{"".join(g)}</svg>'


def table(base, sft, models, sft_flagged=None):
    sft_flagged = sft_flagged or {}
    head = "".join(f"<th>{esc(lbl)}</th>" for _, lbl, _ in BENCH)
    rows = []
    for name, scores, flagged in (("llm350m base (ours)", base, {}), ("llm350m SFT (ours)", sft, sft_flagged)):
        cells = "".join(f"<td>{scores[k] if k in scores else (str(flagged[k]) + '†') if k in flagged else '–'}</td>"
                        for k, _, _ in BENCH)
        rows.append(f'<tr class="ours"><td>{name}</td><td>349M</td><td>~0.002T</td>{cells}</tr>')
    for m in models:
        cells = "".join(f"<td>{m['scores'].get(k, '–')}</td>" for k, _, _ in BENCH)
        tok = f"{m['training_tokens_t']:g}T" if m.get("training_tokens_t") else "–"
        rows.append(f'<tr><td><a href="{esc(m["source_url"])}">{esc(m["name"])}</a> <span class="sub">{m["variant"]}</span></td>'
                    f'<td>{m["params_b"]*1000:.0f}M</td><td>{tok}</td>{cells}</tr>')
    return (f'<div class="scroll"><table><tr><th>Model</th><th>Params</th><th>Tokens</th>{head}</tr>'
            f'{"".join(rows)}</table></div>')


def build(base_path, sft_path, train_log, baselines, out, spend=None):
    base, base_meta = load_ours(base_path)
    sft, sft_meta = load_ours(sft_path)
    sft_flagged = {k: sft.pop(k) for k in FLAGGED["sft"] if k in sft}
    models = json.loads(Path(baselines).read_text())["models"]
    steps, vals = train_curve(train_log)
    tokens = steps[-1][0] if steps else None
    errors = [f"{k}: {v['error']}" for meta in (base_meta, sft_meta) for k, v in meta.items() if v.get("error")]
    shots = {k: f"{v['shots']}-shot {v['metric']}" for k, v in (base_meta or sft_meta).items()}
    tiles = [("Parameters", "349M", "29 layers, GQA 16/4, cl32k tokenizer"),
             ("Training tokens", f"{tokens:.2f}B" if tokens else "–", "from random initialization"),
             ("Final validation loss", f"{vals[-1][1]:.3f}" if vals else "–", "pretraining mix"),
             ("Compute spend", spend or "–", "Modal, all stages")]
    tile_html = "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div></div>'
                        for k, v, n in tiles)
    notes = [
        "Our scores come from EleutherAI lm-evaluation-harness 0.4.13 with the shot counts listed below. "
        "Published rows come from each model's own card or paper, often with other harnesses and shot counts, "
        "so compare them as context, not as an exact ranking.",
        "Training data was filtered for 13-word overlaps with the GSM8K, MATH, MATH-500, HumanEval, MBPP and HellaSwag evaluation sets. MMLU, ARC, PIQA, WinoGrande, BoolQ and OpenBookQA were not filtered.",
        "MATH for published rows mixes MATH-500, full MATH and Minerva variants; see research/baselines.json notes.",
        "Olmicro numbers use Ai2's olmo-eval, which reads high on WinoGrande; PIQA is omitted for that reason.",
    ]
    if shots:
        notes.append("Our settings: " + "; ".join(f"{dict((k, l) for k, l, _ in BENCH).get(k, k)} {v}" for k, v in shots.items()))
    if sft_flagged:
        notes.append("† The SFT model's HumanEval and MBPP scores ("
                     + ", ".join(f"{k} {v}" for k, v in sft_flagged.items())
                     + ") are a prompt-format artifact: the harness wrapped raw code-completion prompts in a chat turn, "
                     "so the model answered as an assistant instead of continuing the function. They are left out of the "
                     "charts. The base model, prompted with plain code, scores HumanEval 6.1.")
    if errors:
        notes.append("Tasks that did not produce a score: " + "; ".join(errors))
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>llm350m benchmark report</title>
<style>{CSS}</style></head><body><div class="viz-root">
<h1>llm350m benchmark report</h1>
<div class="sub">A 349M decoder trained from scratch on a $30 budget, compared with the latest published small models.</div>
<div class="tiles">{tile_html}</div>
<h2>Benchmarks (score, higher is better)</h2>
<div class="legend"><span><i class="sw" style="background:var(--series-1)"></i>llm350m base</span>
<span><i class="sw" style="background:var(--series-2)"></i>llm350m SFT</span>
<span><i class="sw" style="background:var(--context)"></i>Published small models (hover for details)</span>
<span>┆ random guessing</span></div>
<div class="card">{strip_chart(base, sft, models)}<div class="tip" id="tip-strip"></div></div>
<h2>Data volume versus HellaSwag</h2>
<div class="sub">Published models trained on about 270 to 16,000 times more tokens than our 2.3B. This explains most of the gap.</div>
<div class="card">{scale_chart(base, sft, models)}<div class="tip" id="tip-scale"></div></div>
<h2>Pretraining loss</h2>
<div class="legend"><span><i class="sw" style="background:var(--series-1)"></i>Training loss</span>
<span><i class="sw" style="background:var(--series-2)"></i>Validation loss</span></div>
<div class="card">{loss_chart(steps, vals)}<div class="tip" id="tip-loss"></div></div>
<h2>All scores</h2>
<div class="card">{table(base, sft, models, sft_flagged)}</div>
<h2>Notes on comparability</h2><ul class="notes">{"".join(f"<li>{esc(n)}</li>" for n in notes)}</ul>
</div><script>{JS}</script></body></html>"""
    Path(out).write_text(doc)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base")
    p.add_argument("--sft")
    p.add_argument("--train-log", default=str(ROOT / "monitor/train.log"))
    p.add_argument("--baselines", default=str(ROOT / "research/baselines.json"))
    p.add_argument("--spend")
    p.add_argument("--out", default=str(ROOT / "docs/report.html"))
    a = p.parse_args()
    print(build(a.base, a.sft, a.train_log, a.baselines, a.out, a.spend))
