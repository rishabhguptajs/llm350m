"""
Trainer. The same file runs locally (MPS / CPU smoke tests) and on Modal (H100).

Built for a fixed dollar budget:
  - Time-budget mode uses elapsed time, including interruptions on Modal.
  - WSD schedule (warmup, stable, linear decay), so the model is annealed when the
    budget runs out.
  - Full checkpoints (model + optimizer + step + elapsed time) every N steps, so a
    preempted container resumes where it stopped.

Local smoke test:
  python src/train.py --preset tiny --data_dir data/local --out_dir runs/local \
      --seq_len 256 --micro_batch 8 --grad_accum 2 --max_steps 50 --eval_every 25
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, asdict, fields

import torch

from data import ShardedDataset, packed_data
from tokenizer import NAME, encoding
from model import LM, PRESETS, ModelConfig

PEAK_BF16_FLOPS = {"H100": 989e12, "H200": 989e12, "A100": 312e12, "B200": 2250e12, "L40S": 362e12}


@dataclass
class TrainConfig:
    preset: str = "349m"
    data_dir: str = "data"
    out_dir: str = "runs/default"
    device: str = "auto"
    seq_len: int = 1024
    micro_batch: int = 8           # sequences per forward pass
    grad_accum: int = 64           # 8 * 64 * 1024 = 524,288 tokens per optimizer step
    lr: float = 6e-4
    min_lr_frac: float = 0.0       # final LR as a fraction of peak
    warmup_steps: int = 250
    decay_frac: float = 0.25       # last 25% of the run is linear LR decay
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    max_steps: int = 0             # >0: step-based schedule
    time_budget_hours: float = 0.0 # >0: time-based schedule (used on Modal)
    eval_every: int = 250
    eval_batches: int = 20
    sample_every: int = 1000
    ckpt_every: int = 400
    save_checkpoints: bool = True
    resume_from: str = ""          # start from this checkpoint if out_dir has none (e.g. a pre_decay.pt)
    sft_from: str = ""             # start a new optimizer from pretrained weights
    sft_epochs: int = 2
    log_every: int = 10
    compile: bool = True
    seed: int = 1337
    gpu_name: str = "H100"         # only used for the MFU estimate
    gpu_hourly_usd: float = 0.0    # only used for the running cost estimate in logs


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(cfg: TrainConfig, step: int, progress: float):
    peak = cfg.lr
    if step < cfg.warmup_steps:
        return peak * (step + 1) / cfg.warmup_steps
    decay_start = 1.0 - cfg.decay_frac
    if progress < decay_start:
        return peak
    frac = min(1.0, (progress - decay_start) / max(cfg.decay_frac, 1e-8))
    floor = peak * cfg.min_lr_frac
    return peak - (peak - floor) * frac


def progress_of(cfg: TrainConfig, step: int, elapsed_s: float):
    if cfg.max_steps > 0:
        return step / cfg.max_steps
    return elapsed_s / (cfg.time_budget_hours * 3600)


def save_checkpoint(path, raw_model, optimizer, cfg, step, elapsed_s, best_val, state=None):
    tmp = path + ".tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": raw_model.cfg.to_dict(),
            "train_config": asdict(cfg),
            "step": step,
            "elapsed_s": elapsed_s,
            "best_val": best_val,
            "data_state": state,
        },
        tmp,
    )
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the last good checkpoint


def save_weights(path, raw_model, extra=None):
    tmp = path + ".tmp"
    torch.save({"model": raw_model.state_dict(), "model_config": raw_model.cfg.to_dict(), **(extra or {})}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, val_ds, cfg, device, autocast):
    model.eval()
    total = count = 0
    for i in range(cfg.eval_batches):
        x, y = val_ds.get_eval_batch(i, cfg.micro_batch)
        n = int((y != -100).sum())
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast():
            loss = model(x, y)[1]
        total += loss.item() * n
        count += n
    model.train()
    if count == 0 or not math.isfinite(total):
        raise FloatingPointError("No valid finite evaluation loss")
    return total / count


@torch.no_grad()
def sample_text(raw_model, device, prompts, max_new_tokens=64):
    enc = encoding(raw_model.cfg.tokenizer)
    raw_model.eval()
    outs = []
    for p in prompts:
        idx = torch.tensor([enc.encode_ordinary(p)], dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            out = raw_model.generate(idx, max_new_tokens, temperature=0.8, top_k=50, eos_id=enc.eot_token)
        outs.append(enc.decode(out[0].tolist()))
    raw_model.train()
    return outs


def train(cfg: TrainConfig, on_checkpoint=None, *, budget_started_at=None):
    """on_checkpoint: optional callback run after each save (Modal uses it to commit the Volume)."""
    t_start = time.monotonic()
    budgeted = budget_started_at is not None
    spent_at_entry = time.time() - budget_started_at if budgeted else 0.0
    if budgeted and (cfg.max_steps or not 0 <= spent_at_entry < cfg.time_budget_hours * 3600):
        raise TimeoutError("Invalid or expired training window")
    sft = bool(cfg.sft_from)
    if sft and cfg.resume_from:
        raise ValueError("Use sft_from in a separate output folder")
    if min(cfg.micro_batch, cfg.grad_accum, cfg.seq_len, cfg.sft_epochs) < 1:
        raise ValueError("Invalid training dimensions")
    if cfg.max_steps <= 0 and cfg.time_budget_hours <= 0 and not sft:
        raise ValueError("Set either --max_steps or --time_budget_hours")
    device = pick_device(cfg.device)
    device_type = "cuda" if device.startswith("cuda") else device
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device_type == "cuda"))

    packed = PRESETS[cfg.preset].tokenizer == NAME
    rows_per_step = cfg.micro_batch * cfg.grad_accum
    tokens_per_step = rows_per_step * cfg.seq_len
    state = None
    fingerprint = None
    if packed:
        datasets, val_ds, fingerprint = packed_data(cfg, sft)
        state = dict(fingerprint=fingerprint, anneal_step=None, sft=sft, seed=cfg.seed,
                     rows_per_step=rows_per_step)
        capacity = {k: ds.n_windows * (cfg.sft_epochs if sft else 1) // rows_per_step
                    for k, ds in datasets.items()}
        if min(capacity.values()) < 1:
            raise ValueError("Insufficient data for one optimizer step per phase")
        step_limit = sum(capacity.values())
        if cfg.max_steps:
            step_limit = min(step_limit, cfg.max_steps)
        if not sft:
            cfg.decay_frac = .20
    else:
        if sft:
            raise ValueError("SFT needs a packed 32K preset")
        train_ds = ShardedDataset(cfg.data_dir, "train", cfg.seq_len, seed=cfg.seed)
        val_ds = ShardedDataset(cfg.data_dir, "val", cfg.seq_len, seed=cfg.seed)
    print(f"val tokens: {val_ds.n_tokens:,} | tokens/step: {tokens_per_step:,}")

    # latest.pt in out_dir takes precedence over resume_from.
    ckpt_path = os.path.join(cfg.out_dir, "latest.pt")
    ckpt = None
    src = ckpt_path if os.path.exists(ckpt_path) else (cfg.resume_from or None)
    if src:
        ckpt = torch.load(src, map_location="cpu", weights_only=True)
        mcfg = ModelConfig(**ckpt["model_config"])
        if mcfg != PRESETS[cfg.preset]:
            raise ValueError("Checkpoint does not match the selected preset")
        saved = ckpt.get("data_state")
        if packed:
            if not saved or any(saved.get(k) != v for k,v in state.items() if k != "anneal_step"):
                raise ValueError("Checkpoint data or training phase mismatch")
            state = saved
        print(f"Resuming from {src} at step {ckpt['step']} "
              f"({ckpt['elapsed_s']/3600:.2f}h already used)")
    else:
        mcfg = PRESETS[cfg.preset]
    assert cfg.seq_len <= mcfg.max_seq_len
    raw_model = LM(mcfg)
    if ckpt:
        raw_model.load_state_dict(ckpt["model"])
    elif sft:
        init = torch.load(cfg.sft_from, map_location="cpu", weights_only=True)
        if ModelConfig(**init["model_config"]) != mcfg:
            raise ValueError("SFT initialization and model preset differ")
        raw_model.load_state_dict(init["model"])
        del init
    raw_model.to(device)
    n_params = raw_model.num_params()
    print(f"model params: {n_params/1e6:.1f}M (non-embedding {raw_model.num_params(True)/1e6:.1f}M) "
          f"| device: {device}")

    optimizer = raw_model.configure_optimizer(cfg.lr, cfg.weight_decay, (cfg.beta1, cfg.beta2), device_type)
    step, elapsed_prev, best_val = 0, 0.0, float("inf")
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        step, elapsed_prev, best_val = ckpt["step"], ckpt["elapsed_s"], ckpt.get("best_val", float("inf"))
        del ckpt

    model = raw_model
    if cfg.compile and device_type == "cuda":
        print("compiling model (takes ~1-2 min)...")
        model = torch.compile(raw_model)

    flops_per_step = raw_model.flops_per_token(cfg.seq_len) * tokens_per_step
    peak_flops = PEAK_BF16_FLOPS.get(cfg.gpu_name, 989e12)
    log_path = os.path.join(cfg.out_dir, "log.jsonl")
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump({"train": asdict(cfg), "model": mcfg.to_dict(), "params": n_params}, f, indent=2)

    def elapsed():
        return max(elapsed_prev, spent_at_entry) + (time.monotonic() - t_start)

    def expired():
        return budgeted and elapsed() >= cfg.time_budget_hours * 3600

    def log(rec):
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    pre_decay_path = os.path.join(cfg.out_dir, "pre_decay.pt")
    pre_decay_saved = os.path.exists(pre_decay_path)

    def checkpoint(final=False):
        if not cfg.save_checkpoints:
            return
        save_checkpoint(ckpt_path, raw_model, optimizer, cfg, step, elapsed(), best_val, state)
        if final:
            save_weights(os.path.join(cfg.out_dir, "final_model.pt"), raw_model,
                         {"step": step, "tokens_seen": step * tokens_per_step, "best_val": best_val})
        if on_checkpoint:
            on_checkpoint()
        print(f"  checkpoint saved at step {step}{' (final)' if final else ''}")

    prompts = ["The meaning of life is", "In a recent study, scientists found that",
               "The best way to learn programming is"]

    model.train()
    t_log = time.time()
    tokens_since_log = 0
    last_tps = 0.0
    while True:
        if packed:
            prog = step / step_limit
            if cfg.time_budget_hours:
                prog = max(prog, elapsed() / (cfg.time_budget_hours * 3600))
        else:
            prog = progress_of(cfg, step, elapsed())
        if prog >= 1.0:
            break
        phase, phase_step = "baseline", step
        if packed:
            if not sft and state["anneal_step"] is None and (prog >= .8 or step >= capacity["foundation"]):
                state["anneal_step"] = step
            phase = "sft" if sft else "foundation" if state["anneal_step"] is None else "anneal"
            if phase == "anneal":
                phase_step = step - state["anneal_step"]
                prog = max(prog, .8 + .2 * phase_step / capacity["anneal"])
            if phase_step >= capacity[phase]:
                break
            train_ds = datasets[phase]
        if (cfg.save_checkpoints and not pre_decay_saved and not sft and step >= cfg.warmup_steps
                and prog >= 1.0 - cfg.decay_frac):
            # End of the stable phase. A later run with a bigger budget can resume from here
            # and extend training without re-warming.
            save_checkpoint(pre_decay_path, raw_model, optimizer, cfg, step, elapsed(), best_val, state)
            pre_decay_saved = True
            if on_checkpoint:
                on_checkpoint()
            print(f"  pre-decay checkpoint saved at step {step}")
        lr = lr_at(cfg, step, prog)
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_accum = 0.0
        supervised = 0
        for micro in range(cfg.grad_accum):
            if expired():
                break
            x, y = train_ds.get_batch(phase_step * cfg.grad_accum + micro, cfg.micro_batch)
            if sft:
                n = int((y != -100).sum())
                if not n:
                    raise ValueError("SFT batch has no supervised targets")
                supervised += n
            if device_type == "cuda":
                x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
            else:
                x, y = x.to(device), y.to(device)
            with autocast():
                loss = model(x, y)[1]
            loss = loss * n if sft else loss / cfg.grad_accum
            loss_accum += loss.detach()
            loss.backward()
        if expired():
            optimizer.zero_grad(set_to_none=True)
            break
        if sft:
            loss_accum /= supervised
            for p in raw_model.parameters():
                if p.grad is not None:
                    p.grad.div_(supervised)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
        if not torch.isfinite(grad_norm) or not torch.isfinite(loss_accum):
            raise FloatingPointError(f"Non-finite gradient at step {step}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_since_log += tokens_per_step

        if step % cfg.log_every == 0 or step == 1:
            if device_type == "cuda":
                torch.cuda.synchronize()
            lv = loss_accum.item()
            dt = time.time() - t_log
            tps = tokens_since_log / dt
            if step > 1:
                last_tps = tps
            mfu = (flops_per_step * tokens_since_log / tokens_per_step) / dt / peak_flops if device_type == "cuda" else 0.0
            el = elapsed()
            cost = el / 3600 * cfg.gpu_hourly_usd
            print(f"step {step:6d} | loss {lv:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                  f"{tps/1e3:.0f}k tok/s | mfu {mfu*100:.1f}% | {el/3600:.2f}h | "
                  f"tokens {step*tokens_per_step/1e9:.2f}B" + (f" | ~${cost:.2f}" if cost else ""))
            log({"step": step, "phase": phase, "loss": lv, "lr": lr, "grad_norm": float(grad_norm), "tok_s": tps,
                 "mfu": mfu, "elapsed_h": el / 3600, "tokens": step * tokens_per_step})
            t_log, tokens_since_log = time.time(), 0

        if expired():
            break
        if step % cfg.eval_every == 0:
            vl = evaluate(model, val_ds, cfg, device, autocast)
            best_val = min(best_val, vl)
            print(f"  val loss {vl:.4f} (ppl {math.exp(vl):.1f})")
            log({"step": step, "val_loss": vl})

        if not expired() and cfg.sample_every and step % cfg.sample_every == 0:
            for s in sample_text(raw_model, device, prompts[:2], 48):
                print("  sample:", repr(s))

        if not expired() and step % cfg.ckpt_every == 0:
            checkpoint()

    if budgeted:
        # Spend the remaining time on durable weights before any optional work.
        checkpoint(final=True)
        result = {"step": step, "tokens": step * tokens_per_step, "hours": elapsed() / 3600,
                  "tok_s": last_tps, "params": n_params, "final": True}
        log(result)
        return result

    vl = evaluate(model, val_ds, cfg, device, autocast)
    best_val = min(best_val, vl)
    print(f"FINAL step {step} | val loss {vl:.4f} (ppl {math.exp(vl):.1f}) | "
          f"tokens seen {step*tokens_per_step/1e9:.2f}B | wall {elapsed()/3600:.2f}h")
    log({"step": step, "val_loss": vl, "final": True})
    checkpoint(final=True)
    if cfg.sample_every:
        for s in sample_text(raw_model, device, prompts, 64):
            print("  sample:", repr(s))
    return {"step": step, "val_loss": vl, "tokens": step * tokens_per_step, "hours": elapsed() / 3600,
            "fingerprint": fingerprint, "tok_s": last_tps, "params": n_params}


def parse_args():
    p = argparse.ArgumentParser()
    for f in fields(TrainConfig):
        if f.type is bool or f.type == "bool":
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return TrainConfig(**vars(p.parse_args()))


if __name__ == "__main__":
    train(parse_args())
