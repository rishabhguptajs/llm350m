"""Post-training jobs for the public release. Separate from the budgeted training app.

  modal run src/release.py::fill_evals      # base MBPP + MATH-500, SFT HumanEval + MBPP as plain completions
  modal run src/release.py::export          # both checkpoints to Hugging Face Llama format, verified

Outputs land on the Volume under /vol/release and /vol/evals/fill. upload_hf.py pushes them to the Hub.
"""
import time
from pathlib import Path

import modal

from modal_app import RUNS_DIR, VOL, base_image, eval_image, hf_secret, vol, with_code

app = modal.App("llm350m-release")
gpu_image = eval_image.add_local_python_source("modal_app")
export_image = with_code(
    base_image.pip_install("transformers==5.27.1", "safetensors==0.8.0", "tokenizers==0.23.3"),
    "export_hf", "verify_hf", "modal_app", "release",
).add_local_dir(str(Path(__file__).resolve().parents[1] / "hf"), "/root/hf")

OUT = f"{VOL}/release"
MODELS = {"base": "349m", "sft": "349m-sft"}
CPU = dict(cpu=(4.0, 4.0), memory=(16384, 16384), max_containers=1, retries=0, scaledown_window=2)


@app.function(image=gpu_image, gpu="L40S", cpu=(2.0, 2.0), memory=(12288, 12288), timeout=25 * 60,
              volumes={VOL: vol}, secrets=[hf_secret], max_containers=1, retries=0, scaledown_window=2)
def fill_evals():
    """Tasks the first runs skipped or scored with the wrong prompt format."""
    from eval_suite import run_suite
    from sample import load_model
    start = time.time()
    plan = {
        "base": [("mbpp", 3, "pass_at_1"), ("minerva_math500", 4, "math_verify")],
        # Code benchmarks are completion prompts. Wrapping them in a chat turn scored 0.
        "sft": [("humaneval", 0, "pass@1,create_test"), ("mbpp", 3, "pass_at_1")],
    }
    results = {}
    for name, tasks in plan.items():
        model = load_model(f"{RUNS_DIR}/{MODELS[name]}/final_model.pt", "cuda")
        results[name] = run_suite(model, f"{VOL}/evals/fill/{name}", chat=False, tasks=tasks,
                                  deadline=start + 25 * 60 - 150)
        vol.commit()
        del model
    return {k: {t: r.get("value", r.get("error")) for t, r in v.items()} for k, v in results.items()}


@app.function(image=export_image, timeout=20 * 60, volumes={VOL: vol}, **CPU)
def export():
    import subprocess
    from export_hf import export as to_hf
    report = {}
    for name, run in MODELS.items():
        ckpt, out = f"{RUNS_DIR}/{run}/final_model.pt", f"{OUT}/llm350m-{name}"
        to_hf(ckpt, out, chat=name == "sft")
        cmd = ["python", "-B", "/root/verify_hf.py", "--ckpt", ckpt, "--hf", out] + (["--chat"] if name == "sft" else [])
        r = subprocess.run(cmd, capture_output=True, text=True, cwd="/root")
        print(r.stdout[-1500:], r.stderr[-800:] if r.returncode else "")
        report[name] = "passed" if r.returncode == 0 else "FAILED"
        vol.commit()
    return report


@app.function(image=export_image, timeout=10 * 60, volumes={VOL: vol}, **CPU)
def inspect_checkpoints():
    """Everything in the published .pt files that is not a tensor, and whether they load with weights_only."""
    import torch
    for run, name in [("349m", "final_model.pt"), ("349m", "pre_decay.pt"), ("349m-sft", "final_model.pt")]:
        path = f"{RUNS_DIR}/{run}/{name}"
        try:
            ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except Exception as e:
            print(path, "weights_only load FAILED:", e)
            continue
        print(f"\n{path}: keys {list(ck)}")
        for k, v in ck.items():
            if k in ("model", "optimizer"):
                print(f"  {k}: {len(v) if hasattr(v, '__len__') else type(v).__name__} entries")
                if k == "optimizer":
                    print("   param_groups:", [{a: b for a, b in g.items() if a != 'params'} for g in v["param_groups"]])
            else:
                print(f"  {k}: {v!r}"[:1500])
