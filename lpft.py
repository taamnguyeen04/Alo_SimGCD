"""Pure LP-FT (Linear Probing then Fine-Tuning) schedule helpers for SimGCD.

Zero external dependencies (stdlib math only) so this module can be imported
anywhere (train.py, tools/collect_results.py, unit tests).

Recipes (0-indexed epochs):
  - Base / off : warmup=0, ramp=0, scale=1.0
  - HW         : warmup=5, ramp=3, scale=1.0
  - M1         : warmup=5, ramp=3, scale=0.2
  - LR02       : warmup=0, ramp=0, scale=0.2
"""
import math


def bb_lr_multiplier(epoch, warmup, ramp, scale):
    """Backbone LR multiplier at 0-indexed `epoch`.

    - epoch < warmup                  -> 0.0 (frozen)
    - ramp > 0 and epoch < warmup+ramp -> scale * (epoch - warmup + 1) / ramp
    - otherwise                       -> scale
    """
    epoch = int(epoch)
    warmup = int(warmup)
    ramp = int(ramp)
    scale = float(scale)
    if epoch < warmup:
        return 0.0
    if ramp > 0 and epoch < warmup + ramp:
        return scale * float(epoch - warmup + 1) / float(ramp)
    return scale


def cosine_factor(epoch, total_epochs, eta_ratio=1e-3):
    """Closed-form CosineAnnealingLR(T_max=total_epochs, eta_min=lr*eta_ratio) factor."""
    total = max(int(total_epochs), 1)
    e = min(max(int(epoch), 0), total)
    eta = float(eta_ratio)
    return eta + (1.0 - eta) * 0.5 * (1.0 + math.cos(math.pi * float(e) / float(total)))


def lpft_active(args):
    """True iff any LP-FT flag deviates from the Base (0, 0, 1.0) defaults."""
    w = int(getattr(args, 'head_warmup_epochs', 0) or 0)
    r = int(getattr(args, 'bb_ramp_epochs', 0) or 0)
    s = float(getattr(args, 'bb_lr_scale', 1.0))
    return w > 0 or r > 0 or s != 1.0


def recipe_name(warmup, ramp, scale):
    """Canonical recipe name: 'M1' | 'HW' | 'LR02' | 'custom' | 'off'."""
    w = int(warmup or 0)
    r = int(ramp or 0)
    s = float(scale)
    if w == 0 and r == 0 and math.isclose(s, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return 'off'
    if w == 5 and r == 3 and math.isclose(s, 0.2, rel_tol=0.0, abs_tol=1e-9):
        return 'M1'
    if w == 5 and r == 3 and math.isclose(s, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return 'HW'
    if w == 0 and r == 0 and math.isclose(s, 0.2, rel_tol=0.0, abs_tol=1e-9):
        return 'LR02'
    return 'custom'


def phase(mult, scale):
    """Current LP-FT phase name given backbone multiplier and target scale."""
    m = float(mult)
    s = float(scale)
    if m <= 0.0:
        return 'frozen'
    if m + 1e-12 < s:
        return 'ramp'
    return 'full'


def set_backbone_trainable(bb_params, trainable):
    """Toggle requires_grad strictly on the captured backbone parameter list."""
    flag = bool(trainable)
    for p in bb_params:
        p.requires_grad_(flag)
    return sum(1 for p in bb_params if p.requires_grad)
