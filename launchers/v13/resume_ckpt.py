"""Step 13: stop a training run after some epochs, look at it, and go on later from the same point (another Kaggle session).
save_state / load_state hold everything the next epochs need: weights that are trained, buffers, both optimizers, schedulers, the AMP scaler, random states
and the loop variables of the trainer. The frozen backbone blocks are the public DINOv2 weights and are not stored. The prototype bank is not stored
either: a run stops at a refresh epoch, so the resumed run builds it anew exactly where an unbroken run would."""
import random

import numpy as np
import torch

SAME = ("run_name", "dataset", "seed", "epochs", "batch_size", "imb_ratio", "pe_weight", "pe_free", "pe_start", "pe_ramp", "pe_lab", "pe_novel_slots", "pe_pull",
        "memax_weight", "known_sampling_power", "freq_ema", "lr")  # must agree between the two parts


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
