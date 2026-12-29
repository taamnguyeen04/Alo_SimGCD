"""Adversarial Investigation v2 — Track A5 (Part 2): Exact 4-Way Error Decomposition (K->K, K->N, N->K, N->N),
Wrong->Right / Right->Wrong transitions, and Per-Class Win/Loss Distribution across E4 pairs!

Uses the 10 pulled E4 final_features.npz files on Aircraft & CIFAR-100 IR=50 (plus IN100-LT Kaggle NPZs).
Saves: `adversarial_v2/results/a5_e4_4way_and_perclass.csv`
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm

NPZ_DIR = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\e4_npzs")
OUT = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results")
OUT.mkdir(parents=True, exist_ok=True)


def load_npz(p: Path) -> Dict[str, object]:
    d = np.load(p, allow_pickle=False)
    def _g(*ks):
        for k in ks:
            if k in d: return d[k]
        return None
    return dict(
        xl=l2_norm(_g("x_lab", "xl").astype(np.float32)),
        yl=_g("y_lab", "yl").astype(np.int64),
        xu=l2_norm(_g("x_du", "xu").astype(np.float32)),
        xt=l2_norm(_g("x_test", "xt").astype(np.float32)),
        yt=_g("y_test", "yt").astype(np.int64),
        K=int(_g("num_known")),
        C=int(_g("num_classes")),
    )


def map_hungarian(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    D = max(int(y_true.max()), int(y_pred.max())) + 1
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    r, c = linear_sum_assignment(w.max() - w)
    mp = {int(ri): int(ci) for ri, ci in zip(r, c)}
    return np.array([mp.get(int(p), -1) for p in y_pred], dtype=np.int64)


def four_way(y_true: np.ndarray, y_map: np.ndarray, K: int) -> Dict[str, float]:
    m_k, m_n = y_true < K, y_true >= K
    err = y_map != y_true
    k2k = 100.0 * float((err[m_k] & (y_map[m_k] < K)).mean())
    k2n = 100.0 * float((err[m_k] & (y_map[m_k] >= K)).mean())
    n2k = 100.0 * float((err[m_n] & (y_map[m_n] < K)).mean())
    n2n = 100.0 * float((err[m_n] & (y_map[m_n] >= K)).mean())
    return {
        "All": 100.0 * float((~err).mean()),
        "Old": 100.0 * float((~err[m_k]).mean()),
        "New": 100.0 * float((~err[m_n]).mean()),
        "K2K": k2k, "K2N": k2n, "N2K": n2k, "N2N": n2n,
    }


def per_class_acc(y_true: np.ndarray, y_map: np.ndarray, C: int) -> np.ndarray:
    out = np.zeros(C, dtype=np.float64)
    for c in range(C):
        m = y_true == c
        out[c] = 100.0 * float((y_map[m] == c).mean()) if m.any() else np.nan
    return out


def predict_decoders(u: Dict) -> Dict[str, np.ndarray]:
    xl, yl, xu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["xt"], u["yt"], u["K"], u["C"]
    p_km = map_hungarian(yt, run_greedy_kmeans_gpu(xt, C, seed=0))
    tr = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", dual_beta=0.20).fit(xl, yl, xu)
    zl, zt = tr.transform(xl), tr.transform(xt)
    p_pcw = map_hungarian(yt, eb_ward_merge(zt, C, xl=zl, yl=yl, mode="cap_ward", seed=0)["pred"])
    return {"RAW+KM": p_km, "PLDA+CW": p_pcw}


def main() -> None:
    groups = [
        ("Aircraft", "e4_air_simgcd_raw_cal", [
            "e4_air_simgcd_raw_cal", "e4_air_simgcd_lr02_tuned", "e4_air_simgcd_closer",
            "e4_air_simgcd_within_only", "e4_air_simgcd_dual_pow",
        ]),
        ("CIFAR100_IR50", "e4_c100ir50_bacon_raw_cal", [
            "e4_c100ir50_bacon_raw_cal", "e4_c100ir50_bacon_shuffled_known",
            "e4_c100ir50_bacon_lr02_tuned", "e4_c100ir50_bacon_within_only", "e4_c100ir50_bacon_dual_pow",
        ]),
    ]
    rows = []
    for gname, base_name, run_list in groups:
        base_p = NPZ_DIR / f"{base_name}.npz"
        if not base_p.is_file():
            continue
        u_base = load_npz(base_p)
        yt, K, C = u_base["yt"], u_base["K"], u_base["C"]
        preds_base = predict_decoders(u_base)
        print(f"\n================ {gname} (Baseline = {base_name}) ================", flush=True)
        for rn in run_list:
            p = NPZ_DIR / f"{rn}.npz"
            if not p.is_file(): continue
            u = load_npz(p)
            preds = predict_decoders(u)
            for dec in ["RAW+KM", "PLDA+CW"]:
                ym, yb = preds[dec], preds_base[dec]
                fw = four_way(yt, ym, K)
                cor_m, cor_b = (ym == yt), (yb == yt)
                w2r = 100.0 * float((~cor_b & cor_m).mean())
                r2w = 100.0 * float((cor_b & ~cor_m).mean())
                m_n = yt >= K
                w2r_n = 100.0 * float((~cor_b[m_n] & cor_m[m_n]).mean())
                r2w_n = 100.0 * float((cor_b[m_n] & ~cor_m[m_n]).mean())

                pca_m, pca_b = per_class_acc(yt, ym, C), per_class_acc(yt, yb, C)
                diff = pca_m - pca_b
                k_up = int((diff[:K] > 0.5).sum()); k_dn = int((diff[:K] < -0.5).sum())
                n_up = int((diff[K:] > 0.5).sum()); n_dn = int((diff[K:] < -0.5).sum())
                rows.append({
                    "group": gname, "run_name": rn, "decoder": dec, **fw,
                    "W2R_all": w2r, "R2W_all": r2w, "W2R_new": w2r_n, "R2W_new": r2w_n,
                    "Known_cls_up": k_up, "Known_cls_dn": k_dn, "Novel_cls_up": n_up, "Novel_cls_dn": n_dn,
                    "Novel_median_delta": float(np.nanmedian(diff[K:])),
                })
                print(f"  [{dec:7s}] {rn:32s} | Old={fw['Old']:5.1f} New={fw['New']:5.1f} | N2K={fw['N2K']:4.1f} N2N={fw['N2N']:4.1f} | "
                      f"W2R/R2W(New)={w2r_n:4.1f}/{r2w_n:4.1f} | ClsUp/Dn Known={k_up:2d}/{k_dn:2d} Novel={n_up:2d}/{n_dn:2d}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "a5_e4_4way_and_perclass.csv", index=False)
    print("\n[SAVED a5_e4_4way_and_perclass.csv!]", flush=True)


if __name__ == "__main__":
    main()
