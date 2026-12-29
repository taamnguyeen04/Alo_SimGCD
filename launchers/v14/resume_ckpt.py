"""Step 13: stop a training run after some epochs, look at it, and go on later from the same point (another Kaggle session).
save_state / load_state hold everything the next epochs need: weights that are trained, buffers, both optimizers, schedulers, the AMP scaler, random states
and the loop variables of the trainer. The frozen backbone blocks are the public DINOv2 weights and are not stored. The prototype bank is not stored
either: a run stops at a refresh epoch, so the resumed run builds it anew exactly where an unbroken run would.
Step 14, --ckpt_every N (machines that can be taken away in the middle of a run, Modal): last.pt is written after every N epochs, with the prototype bank, so it can be
any epoch. The same command started again finds last.pt and goes on from there. prev.pt is the one before, used only if last.pt cannot be read."""
import copy
import os
import random
from pathlib import Path

import numpy as np
import torch

SAME = ("run_name", "dataset", "seed", "epochs", "batch_size", "imb_ratio", "pe_weight", "pe_free", "pe_start", "pe_ramp", "pe_lab", "pe_novel_slots", "pe_pull",
        "memax_weight", "known_sampling_power", "freq_ema", "lr", "pe_group", "soft_until", "bb_lr_scale")  # must agree between the two parts


def _trained(m):
    grad = {n for n, p in m.named_parameters() if p.requires_grad}
    frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
    return {n: v.detach().cpu() for n, v in m.state_dict().items() if n in grad or n not in frozen}


def save_state(path, args, epoch, modules, steppers, extra):
    torch.save({"epoch": int(epoch), "args": {k: getattr(args, k) for k in SAME if hasattr(args, k)},
                "modules": {k: _trained(m) for k, m in modules.items()}, "steppers": {k: s.state_dict() for k, s in steppers.items()}, "extra": extra,
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                        "numpy": np.random.get_state(), "python": random.getstate()}}, str(path))


def load_state(path, args, modules, steppers):
    s = torch.load(str(path), map_location="cpu", weights_only=False)  # our own file
    bad = {k: (v, getattr(args, k)) for k, v in s["args"].items() if getattr(args, k) != v}
    assert not bad, f"the checkpoint is from another setting: {bad}"
    for k, m in modules.items():
        miss, more = m.load_state_dict(s["modules"][k], strict=False)
        need = {n for n, p in m.named_parameters() if p.requires_grad}
        assert not more and not need & set(miss), f"{k}: missing {sorted(need & set(miss))[:3]}, unexpected {more[:3]}"
    for k, o in steppers.items():
        o.load_state_dict(s["steppers"][k])
    torch.set_rng_state(s["rng"]["torch"])
    if torch.cuda.is_available() and s["rng"]["cuda"]:
        torch.cuda.set_rng_state_all(s["rng"]["cuda"][: torch.cuda.device_count()])
    np.random.set_state(s["rng"]["numpy"])
    random.setstate(s["rng"]["python"])
    print(f"[RESUMED] from epoch {s['epoch']} of {args.epochs}: {path}", flush=True)
    return s["epoch"], s["extra"]


def _pack(p):
    """The prototype bank as plain data (None stays None)."""
    return None if p is None else {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in vars(p).items()}


def load_banks(pe, banks, device):
    """Puts the stored prototype bank back into pe and returns the second one (only runs with --pe_on both have it)."""
    def fill(p, d):
        vars(p).update({k: v.to(device) if torch.is_tensor(v) else v for k, v in d.items()})
        return p
    if banks[0] is not None:
        fill(pe, banks[0])
    return None if len(banks) < 2 or banks[1] is None else fill(copy.copy(pe), banks[1])


def save_last(out_dir, args, epoch, modules, steppers, extra, banks):
    """Never leaves a half-written last.pt: the new file is complete before it takes the name."""
    d = Path(out_dir)
    save_state(d / "last.pt.tmp", args, epoch, modules, steppers, {**extra, "banks": [_pack(b) for b in banks]})
    if (d / "last.pt").is_file():
        os.replace(d / "last.pt", d / "prev.pt")
    os.replace(d / "last.pt.tmp", d / "last.pt")
    print(f"[CKPT] epoch {epoch} of {args.epochs} saved, {(d / 'last.pt').stat().st_size / 1e6:.0f} MB", flush=True)


def find_last(out_dir):
    """The newest checkpoint that can be read, or "" (then the run starts at epoch 0)."""
    for n in ("last.pt", "prev.pt"):
        f = Path(out_dir) / n
        if f.is_file():
            try:
                torch.load(str(f), map_location="cpu", weights_only=False)["epoch"]
                return str(f)
            except Exception as e:  # cut short when the machine was taken away
                print(f"[CKPT] {n} cannot be read ({type(e).__name__}), trying the one before", flush=True)
    return ""
