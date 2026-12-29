"""Investigation V3 — B4 (Offline Sample-by-Sample Trace):
Traces EVERY held-out Test Novel sample from:
  Frozen Pretrained (z_0) -> Teacher h(z_0) [Within / Dual-Pow] -> Raw Student (no filter at test!)
Measures exact 4-quadrant transitions:
  - Frozen Wrong -> Teacher Right (how many does Raw Student genuinely learn to fix?)
  - Frozen Right -> Teacher Wrong (how many does Teacher drag wrong in Raw Student?)
  - Frozen Right -> Teacher Right (retention rate)
  - Frozen Wrong -> Teacher Wrong (beyond-teacher recovery)
Strictly asserts exact label alignment across all checkpoints!
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm

V3_OUT = Path(r"D:\gcd-hosts\investigation_v3\20261228_v3\results")
EVID = Path(r"D:\gcd-hosts\research_redesign\evidence")
E4_NPZ = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\e4_npzs")


def load_f(p: Path):
    d = np.load(p, allow_pickle=False)
    return dict(
        xl=l2_norm(d["x_lab"].astype(np.float32)),
        yl=d["y_lab"].astype(np.int64),
        xu=l2_norm(d["x_du"].astype(np.float32)),
        xt=l2_norm(d["x_test"].astype(np.float32)),
        yt=d["y_test"].astype(np.int64),
        K=int(d["num_known"]),
        C=int(d["num_classes"]),
    )


def top1_correct(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xn = l2_norm(x).astype(np.float32)
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    pred = y[S.argmax(axis=1)]
    return pred == y


def top1_margin(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """For each sample i, max cosine to same class minus max cosine to different class."""
    xn = l2_norm(x).astype(np.float32)
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    same = y[:, None] == y[None, :]
    np.fill_diagonal(same, False)
    s_pos = np.where(same, S, -1e9).max(axis=1)
    s_neg = np.where(~same, S, -1e9).max(axis=1)
    return s_pos - s_neg


def main() -> None:
    # Aircraft IR10: Frozen ep0 vs Teacher h(z0) vs Raw Student checkpoints
    f0 = load_f(EVID / "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz")
    yt = f0["yt"]
    K = f0["K"]
    m_n = yt >= K

    flt_dp = SpectralOpenWorldFilter(mode="dual_pow", dual_beta=0.20, shrinkage="oas").fit(f0["xl"], f0["yl"], f0["xu"])
    zt_teacher = flt_dp.transform(f0["xt"])

    c_f0 = top1_correct(f0["xt"], yt)
    c_te = top1_correct(zt_teacher, yt)
    m_f0 = top1_margin(f0["xt"], yt)
    m_te = top1_margin(zt_teacher, yt)

    # 4 quadrants on Novel samples
    q_wr = m_n & (~c_f0) & c_te      # Frozen Wrong -> Teacher Right
    q_rw = m_n & c_f0 & (~c_te)      # Frozen Right -> Teacher Wrong
    q_rr = m_n & c_f0 & c_te         # Frozen Right -> Teacher Right
    q_ww = m_n & (~c_f0) & (~c_te)   # Frozen Wrong -> Teacher Wrong

    print(f"=== [B4-OFFLINE] AIRCRAFT NOVEL (N={m_n.sum()}) ===")
    print(f"  Frozen 1-NN New = {100*c_f0[m_n].mean():.2f}% (margin={m_f0[m_n].mean():+.4f})")
    print(f"  Teacher Dual-Pow 1-NN New = {100*c_te[m_n].mean():.2f}% (margin={m_te[m_n].mean():+.4f})")
    print(f"  Quadrants: W->R={q_wr.sum()} ({100*q_wr.sum()/m_n.sum():.1f}%), R->W={q_rw.sum()} ({100*q_rw.sum()/m_n.sum():.1f}%), R->R={q_rr.sum()} ({100*q_rr.sum()/m_n.sum():.1f}%), W->W={q_ww.sum()} ({100*q_ww.sum()/m_n.sum():.1f}%)")

    rows = []
    students = [
        ("Raw-Cal", E4_NPZ / "e4_air_simgcd_raw_cal.npz"),
        ("CloSeR-reimpl", E4_NPZ / "e4_air_simgcd_closer.npz"),
        ("Host-LR0.2", E4_NPZ / "e4_air_simgcd_lr02_tuned.npz"),
        ("Within-Only", E4_NPZ / "e4_air_simgcd_within_only.npz"),
        ("Dual-Pow (SW-GCD)", E4_NPZ / "e4_air_simgcd_dual_pow.npz"),
    ]
    for sname, sp in students:
        fs = load_f(sp)
        assert np.array_equal(fs["yt"], yt), f"Label order mismatch in {sname}!"
        cs = top1_correct(fs["xt"], yt)
        ms = top1_margin(fs["xt"], yt)
        r = {
            "dataset": "Aircraft_IR10",
            "student": sname,
            "new_1nn_acc": 100.0 * float(cs[m_n].mean()),
            "new_margin": float(ms[m_n].mean()),
            "n_WR": int(q_wr.sum()),
            "student_acc_on_WR": 100.0 * float(cs[q_wr].mean()),
            "n_RW": int(q_rw.sum()),
            "student_err_on_RW": 100.0 * float((~cs[q_rw]).mean()),
            "n_RR": int(q_rr.sum()),
            "student_acc_on_RR": 100.0 * float(cs[q_rr].mean()),
            "n_WW": int(q_ww.sum()),
            "student_acc_on_WW": 100.0 * float(cs[q_ww].mean()),
        }
        rows.append(r)
        print(f"  {sname:18s} | New 1-NN={r['new_1nn_acc']:5.2f}% (m={r['new_margin']:+.4f}) | Fix(W->R)={r['student_acc_on_WR']:5.1f}% | DragErr(R->W)={r['student_err_on_RW']:5.1f}% | Keep(R->R)={r['student_acc_on_RR']:5.1f}% | Beyond(W->W)={r['student_acc_on_WW']:5.1f}%")

    pd.DataFrame(rows).to_csv(V3_OUT / "b4_offline_teacher_student_trace.csv", index=False)
    print("\n[SAVED b4_offline_teacher_student_trace.csv]")


if __name__ == "__main__":
    main()
