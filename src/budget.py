"""One project allocation. Run this module locally for a free cost preview."""
import math
import time
from dataclasses import dataclass

CREDIT_CENTS = 3000
RESERVE_CENTS = 332
BUFFER_CENTS = 198
SFT_CENTS = 142
FINAL_SAVE_SECONDS = 180
# https://modal.com/pricing, USD/second.
GPU = {None: 0., "H100!": .001192, "L40S": .000553, "L4": .000206}
CPU = .0000131
RAM = .00000222


@dataclass(frozen=True)
class Stage:
    cents: int
    seconds: int
    gpu: str | None
    cores: int
    gib: int

    @property
    def rate(self):
        return GPU[self.gpu] + CPU * self.cores + RAM * self.gib

    def resources(self):
        return dict(gpu=self.gpu, cpu=(float(self.cores), float(self.cores)),
                    memory=(self.gib * 1024, self.gib * 1024), timeout=self.seconds,
                    startup_timeout=120, scaledown_window=2, max_containers=1, retries=0)


STAGES = {
    # Prep ran three times; the first two failed early (a dead benchmark link, then an uncaught
    # Hub read timeout). Their ledger records stay, and the three stages share $1.
    "prepare_data": Stage(5, 300, None, 8, 16),
    "prepare_data_retry": Stage(12, 855, None, 8, 16),
    "prepare_data_retry2": Stage(83, 5915, None, 8, 16),
    "smoke_test": Stage(190, 23 * 60, "H100!", 4, 24),
    "train": Stage(1896, 4 * 3600, "H100!", 4, 24),
    "sft": Stage(SFT_CENTS, 17 * 60, "H100!", 4, 24),
    # The model-card suite runs twice, once for the base model and once for SFT.
    "eval_base": Stage(60, 985, "L40S", 2, 12),
    "eval_sft": Stage(60, 985, "L40S", 2, 12),
    "generate": Stage(22, 600, "L4", 2, 8),
}


def validate():
    if STAGES["sft"].cents != SFT_CENTS:
        raise ValueError("SFT allocation mismatch")
    planned = sum(s.cents for s in STAGES.values())
    if planned + RESERVE_CENTS + BUFFER_CENTS > CREDIT_CENTS:
        raise ValueError("Stage allocations would use protected funds")
    for name, s in STAGES.items():
        if not 0 < s.seconds * s.rate <= s.cents / 100:
            raise ValueError(f"{name} exceeds its allocation at the configured rates")
    return planned


def claim(ledger, name, call_id, *, hours=None):
    """Claim a stage once across containers. Never clear the ledger on failure."""
    validate()
    stage = STAGES[name]
    seconds = stage.seconds if hours is None else hours * 3600
    if not call_id or not math.isfinite(seconds) or not 0 < seconds <= stage.seconds:
        raise ValueError(f"Invalid call or duration for {name}")
    if name in ("train", "sft") and seconds <= FINAL_SAVE_SECONDS:
        raise ValueError("Training needs time for a final checkpoint")
    now = time.time()
    record = (call_id, now, seconds)
    if not ledger.put(name, record, skip_if_exists=True):
        owner, start, duration = ledger[name]
        if name not in ("train", "sft") or owner != call_id or duration != seconds:
            raise RuntimeError(f"{name} already reserved. Review actual Modal usage before any new run.")
        if not math.isfinite(start) or start > now or now >= start + duration - FINAL_SAVE_SECONDS:
            raise TimeoutError("Original training window has ended")
        return start
    return now


if __name__ == "__main__":
    print("Offline planning amounts. Check current pricing and account usage before launch.")
    for name, stage in STAGES.items():
        print(f"{name:18} {stage.seconds // 60:3d} min   compute ~${stage.seconds * stage.rate:.2f}   allocation ${stage.cents / 100:.2f}")
    print(f"Planned ${validate()/100:.2f}. "
          f"Locked ${RESERVE_CENTS/100:.2f}. Buffer ${BUFFER_CENTS/100:.2f}.")
