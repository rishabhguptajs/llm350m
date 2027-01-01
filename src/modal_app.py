"""Budgeted Modal jobs. Each stage reserves its budget slot once (see budget.py) before paid work."""
from pathlib import Path

import modal
from budget import STAGES, FINAL_SAVE_SECONDS, claim, validate

validate()
BUDGET_HOURS = STAGES["train"].seconds / 3600
GPU_HOURLY_USD = STAGES["train"].rate * 3600
RUN_NAME = "349m"

APP_NAME = "llm350m"
VOL_NAME = "llm350m-vol"
VOL = "/vol"
DATA_DIR = f"{VOL}/data/mixed-v1"
RUNS_DIR = f"{VOL}/runs"

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("gcc")  # Triton (torch.compile) needs a C compiler at runtime
    # Versions match the local environment the offline tests ran in.
    .pip_install("torch==2.16.0", "numpy==2.6.0", "tiktoken==0.14.0", "huggingface_hub==2.8.0", "pyarrow==27.0.0")
    # The Hub client's default 10 s read timeout is too short for large Stack-Edu files.
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "45", "HF_HUB_ETAG_TIMEOUT": "45"})
)
SOURCES = ("budget", "model", "data", "train", "mixture", "tokenizer", "hellaswag", "sample", "evaluate", "collect")


def with_code(img, *extra, exclude=()):
    mods = [m for m in (*SOURCES, *extra) if m not in exclude]
    return (img.add_local_file(str(Path(__file__).with_name("cl32k.tiktoken")), "/root/cl32k.tiktoken")
            .add_local_python_source(*mods))


# Training keeps exactly the layers the smoke test ran on. Benchmarks add lm-eval on top of the same base.
image = with_code(base_image)
eval_image = with_code(
    base_image.pip_install("lm-eval[math]==0.4.13", "datasets==5.2.0", "evaluate==0.4.6", "math-verify==0.9.0")
    # Container-local cache: the Hub client keeps log files open, which blocks Volume reload and commit.
    .env({"HF_ALLOW_CODE_EVAL": "1", "HF_HOME": "/tmp/hf"}),
    "eval_suite", exclude=("evaluate",))   # our evaluate.py would shadow Hugging Face's evaluate package

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


ledger = modal.Dict.from_name(f"{APP_NAME}-budget-v1", create_if_missing=True)


def job(name, secrets=(), image=None):
    extra = {"image": image} if image is not None else {}
    return app.function(volumes={VOL: vol}, secrets=list(secrets), **extra, **STAGES[name].resources())


# A read-only Hugging Face token avoids anonymous rate limits on shared datacenter IPs.
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])


def reserve(name, **kwargs):
    # Dict entries expire after inactivity. Keep a durable receipt as well.
    vol.reload()
    receipt = Path(VOL) / "budget-v1" / name
    if receipt.exists() and ledger.get(name) is None:
        raise RuntimeError(f"Prior {name} reservation found. Check usage before restarting.")
    start = claim(ledger, name, modal.current_function_call_id(), **kwargs)
    if receipt.exists():
        if float(receipt.read_text()) != start:
            raise RuntimeError("Inconsistent reservation. Review actual usage before restarting.")
    else:
        receipt.parent.mkdir(exist_ok=True)
        with receipt.open("x") as f:
            f.write(str(start))
        vol.commit()
    return start


@job("prepare_data_retry2", secrets=[hf_secret])
def prepare_data_retry2(tokens: int = 3_000_000_000, sft_unique: int = 25_000_000):
    """Stream the selected sources from the Hub, pack and verify on container disk, then publish
    shards, provenance.json and finally meta.json to the Volume."""
    import time
    entered = time.time()
    stage = STAGES["prepare_data_retry2"]
    vol.reload()
    if Path(DATA_DIR).exists():
        raise FileExistsError(f"{DATA_DIR} already exists. Nothing was reserved.")
    from collect import preflight, prepare
    pre = preflight()   # external fetches and row transforms fail here, before the slot is reserved
    started = reserve("prepare_data_retry2")
    rescue = f"{VOL}/rescue/{int(started)}"   # provenance and collected sources land here on failure
    # Time plan inside the container limit: collection stops at 50%, stuck readers die 5 min later,
    # and if packing would start in the last 35 minutes the sources are saved to the Volume first.
    try:
        result = prepare("/tmp/prep", DATA_DIR, tokens, sft_unique, workers=stage.cores, pre=pre, rescue=rescue,
                         collect_by=entered + 0.5 * stage.seconds,
                         save_first_after=entered + stage.seconds - 35 * 60)
    finally:
        vol.commit()
    m = result["manifest"]
    return dict(rows={k: v["rows"] for k, v in result["meta"]["phases"].items()},
                collect_seconds=m["seconds"], pack_seconds=m["pack_seconds"], shortfall=m["shortfall"])


def accumulation(micro_batch):
    if micro_batch < 1 or 512 % micro_batch:
        raise ValueError("Microbatch must divide 512")
    return 512 // micro_batch


@job("smoke_test")
def smoke_test(micro_batch: int = 8, steps: int = 40):
    """Short real run on real data: checks memory fit, compile, loss going down, and
    measures throughput to see how many tokens BUDGET_HOURS buys."""
    accumulation(micro_batch)
    if steps < 10:
        raise ValueError("Pilot needs at least ten steps")
    reserve("smoke_test")
    import time
    from train import TrainConfig, train

    cfg = TrainConfig(
        preset="349m", data_dir=DATA_DIR, out_dir=f"{RUNS_DIR}/smoke-{int(time.time())}",
        micro_batch=micro_batch, grad_accum=accumulation(micro_batch),
        max_steps=steps, warmup_steps=10, eval_every=20, eval_batches=5,
        sample_every=0, save_checkpoints=False, gpu_name="H100", gpu_hourly_usd=GPU_HOURLY_USD,
    )
    r = train(cfg)
    import torch
    r["gpu"] = torch.cuda.get_device_name()
    r["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    r["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    r["total_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    print(f"\nGPU {r['gpu']}: peak allocated {r['peak_alloc_gib']} GiB, reserved {r['peak_reserved_gib']} GiB "
          f"of {r['total_gib']} GiB at micro-batch {micro_batch}")
    usable_s = STAGES["train"].seconds - FINAL_SAVE_SECONDS
    proj = r["tok_s"] * usable_s
    print(f"\nThroughput: {r['tok_s']/1e3:.0f}k tokens/s on H100")
    print(f"Steady-state projection before overhead for BUDGET_HOURS={BUDGET_HOURS}: ~{proj/1e9:.2f}B tokens "
          f"(~{proj/r['params']:.1f} tokens/param), ~${BUDGET_HOURS*GPU_HOURLY_USD:.2f}")
    vol.commit()
    if r["tok_s"] > 0 and r["step"] == steps:
        ledger["pilot_complete"] = (micro_batch, r["fingerprint"])
    return r


@job("train")
def train(hours: float = BUDGET_HOURS, run_name: str = RUN_NAME, lr: float = 6e-4,
          micro_batch: int = 8, resume_from: str = ""):
    pilot = ledger.get("pilot_complete")
    if not pilot or not isinstance(pilot, tuple) or pilot[0] != micro_batch:
        raise RuntimeError("Require a successful pilot with the same microbatch before training")
    started = reserve("train", hours=hours)
    import hashlib
    if hashlib.sha256((Path(DATA_DIR) / "meta.json").read_bytes()).hexdigest() != pilot[1]:
        raise ValueError("Data manifest changed after pilot")
    from train import TrainConfig, train as run_train
    cfg = TrainConfig(
        preset="349m", data_dir=DATA_DIR, out_dir=f"{RUNS_DIR}/{run_name}",
        time_budget_hours=hours - FINAL_SAVE_SECONDS / 3600, lr=lr, micro_batch=micro_batch, grad_accum=accumulation(micro_batch),
        gpu_name="H100", gpu_hourly_usd=GPU_HOURLY_USD,
        resume_from=f"{VOL}/{resume_from}" if resume_from else "",
    )
    try:
        result = run_train(cfg, on_checkpoint=vol.commit, budget_started_at=started)
    except FloatingPointError as e:
        vol.commit()
        print("STOPPED:", e)
        return {"error": str(e)}
    if result["step"] > 0:
        ledger["base_complete"] = run_name
    print(result)
    return result


@job("sft")
def sft(run_name: str = RUN_NAME, micro_batch: int = 8):
    """Separate optimizer, assistant masks and two passes at most."""
    if ledger.get("base_complete") != run_name:
        raise RuntimeError("Complete base training before fine-tuning")
    if micro_batch < 1 or 32 % micro_batch:
        raise ValueError("SFT microbatch must divide 32")
    started = reserve("sft")
    from train import TrainConfig, train as run_train
    cfg = TrainConfig(
        preset="349m", data_dir=DATA_DIR, out_dir=f"{RUNS_DIR}/{run_name}-sft",
        sft_from=f"{RUNS_DIR}/{run_name}/final_model.pt", micro_batch=micro_batch,
        grad_accum=32 // micro_batch, lr=3e-5, warmup_steps=30, decay_frac=.9,
        ckpt_every=150, sample_every=0, gpu_hourly_usd=GPU_HOURLY_USD,
        time_budget_hours=(STAGES["sft"].seconds - FINAL_SAVE_SECONDS) / 3600,
    )
    return run_train(cfg, on_checkpoint=vol.commit, budget_started_at=started)


def run_benchmarks(stage, run_name, chat):
    """Model-card suite with lm-eval. Datasets load before the slot is reserved; results are
    written after every task, and tasks are skipped near the time limit so results always land."""
    import time
    entered = time.time()
    vol.reload()
    ckpt = Path(RUNS_DIR) / run_name / "final_model.pt"
    out = Path(VOL) / "evals" / stage
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} is missing. Nothing was reserved.")
    if (out / "results.json").exists():
        raise FileExistsError(f"{out} already has results. Nothing was reserved.")
    from eval_suite import preload, run_suite
    preload()
    reserve(stage)
    from sample import load_model
    model = load_model(str(ckpt), "cuda")
    try:
        return run_suite(model, out, chat=chat, deadline=entered + STAGES[stage].seconds - 150)
    finally:
        vol.commit()


@job("eval_base", secrets=[hf_secret], image=eval_image)
def eval_base(run_name: str = RUN_NAME):
    return run_benchmarks("eval_base", run_name, chat=False)


@job("eval_sft", secrets=[hf_secret], image=eval_image)
def eval_sft(run_name: str = RUN_NAME + "-sft"):
    return run_benchmarks("eval_sft", run_name, chat=True)


@job("generate")
def generate(prompt: str = "The most important thing about science is", run_name: str = RUN_NAME,
             ckpt: str = "final_model.pt", max_new_tokens: int = 200, n: int = 3):
    reserve("generate")
    from tokenizer import encoding, chat_tokens
    import torch
    from sample import load_model

    model = load_model(f"{RUNS_DIR}/{run_name}/{ckpt}", "cuda")
    enc = encoding(model.cfg.tokenizer)
    ids = (chat_tokens(enc, [{"role": "user", "content": prompt}], prompt=True)[0]
           if run_name.endswith("-sft") else enc.encode_ordinary(prompt))
    idx = torch.tensor([ids or [enc.eot_token]], dtype=torch.long, device="cuda")
    outs = []
    for i in range(n):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(idx, max_new_tokens, 0.8, 50, eos_id=enc.eot_token)
        text = enc.decode(out[0].tolist())
        print(f"--- sample {i+1} ---\n{text}\n")
        outs.append(text)
    return outs
