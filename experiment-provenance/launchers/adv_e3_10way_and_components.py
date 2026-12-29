"""Adversarial Investigation v2 — Tracks A3, A4 (offline) & A8 (Cap-Ward mass-cap isolation).

Directly addresses Critiques #3, #4, and #8 from NCD_GCD (1).docx on cached pretrained features:
  1. 10-Way E3 Controlled Intervention:
     1) Raw features
     2) Centering only
     3) Within-class whitening (Sigma_W^{-1/2}, OAS, class-balanced)
     4) Binary spectral removal (drop gamma <= 1)
     5) Continuous Wiener weighting (sqrt(max(0, 1 - 1/gamma)))
     6) Dual-Pow weighting (gamma^-0.2 * sqrt(max(0, 1 - 1/gamma)))
     7) Random removal matched dimension (same # dropped dims as gamma <= 1)
     8) Random removal matched energy (same % total variance dropped as gamma <= 1)
     9) Random eigenvalue permutation (keep eigenvectors U of (Sigma_T, Sigma_W), permute gamma!)
     10) Progressive restoration of gamma <= 1 from 0% -> 10% -> 25% -> 50% -> 75% -> 100%
  2. Component-by-Component Isolation (Paired ablations):
     - Known labels (Real vs Shuffled)
     - Class-balanced Sigma_W (EB w_k vs unweighted)
     - OAS shrinkage (OAS vs fixed lam=0.05 vs tiny lam=1e-4)
     - Unlabeled Sigma_T (Within-Only vs Wiener vs Dual-Pow vs Total ZCA)
     - Cap-Ward mass cap vs ordinary Anchored-Ward (`eb_ward` vs `anchored_ward` vs `kmeans`)
  Measures: Known pur@5, Novel pur@5, Novel-Few pur@5, Within-scatter, Between-scatter, Fisher SNR,
            K-Means (All/Old/New/uFew), Anchored-Ward (All/Old/New/uFew), Cap-Ward (All/Old/New/uFew).

Saves CSVs under D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results\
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
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, _oas_shrinkage_alpha, l2_norm

OUT = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results")
OUT.mkdir(parents=True, exist_ok=True)
EVIDENCE = Path(r"D:\gcd-hosts\research_redesign\evidence")


def load_npz(p: Path) -> Dict[str, object]:
    d = np.load(p, allow_pickle=False)
    def _g(*ks):
        for k in ks:
            if k in d:
                return d[k]
        return None
    return dict(
        xl=l2_norm(_g("x_lab", "xl").astype(np.float32)),
        yl=_g("y_lab", "yl").astype(np.int64),
        xu=l2_norm(_g("x_du", "xu").astype(np.float32)),
        yu=_g("y_du", "yu").astype(np.int64),
        xt=l2_norm(_g("x_test", "xt").astype(np.float32)),
        yt=_g("y_test", "yt").astype(np.int64),
        K=int(_g("num_known")),
        C=int(_g("num_classes")),
    )


def get_novel_few_classes(yu: np.ndarray, K: int, C: int) -> set:
    cnts = [(c, int((yu == c).sum())) for c in range(K, C)]
    cnts.sort(key=lambda t: t[1])
    n_few = max(1, len(cnts) // 3)
    return {c for c, _ in cnts[:n_few]}


def knn_purity(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    xn = l2_norm(x).astype(np.float32)
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    idx = np.argpartition(-S, kth=min(k, len(y) - 2), axis=1)[:, :k]
    return 100.0 * float((y[idx] == y[:, None]).mean())


def scatter_metrics(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    xn = l2_norm(x).astype(np.float64)
    uniq = np.unique(y)
    mus, ws = [], []
    for c in uniq:
        m = y == c
        if m.sum() < 2:
            continue
        xc = xn[m]
        mu = xc.mean(axis=0)
        mus.append(mu)
        ws.append(float(np.mean(np.sum((xc - mu) ** 2, axis=1))))
    if len(mus) < 2:
        return np.nan, np.nan, np.nan
    mus_a = np.asarray(mus)
    g_mu = mus_a.mean(axis=0)
    sb = float(np.mean(np.sum((mus_a - g_mu) ** 2, axis=1)))
    sw = float(np.mean(ws))
    return sw, sb, sb / max(sw, 1e-12)


def hungarian_metrics(y_true: np.ndarray, y_pred: np.ndarray, K: int, nfew_set: set) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    D = max(int(y_true.max()), int(y_pred.max())) + 1
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    r, c = linear_sum_assignment(w.max() - w)
    mp = {int(ri): int(ci) for ri, ci in zip(r, c)}
    mapped = np.array([mp.get(int(p), -1) for p in y_pred], dtype=np.int64)
    cor = mapped == y_true
    is_k = y_true < K
    is_nf = np.isin(y_true, list(nfew_set))
    return {
        "all": 100.0 * float(cor.mean()),
        "old": 100.0 * float(cor[is_k].mean()) if is_k.any() else np.nan,
        "new": 100.0 * float(cor[~is_k].mean()) if (~is_k).any() else np.nan,
        "ufew": 100.0 * float(cor[is_nf].mean()) if is_nf.any() else np.nan,
    }


def fit_eig_parts(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, class_balanced: bool = True, shrinkage: str = "oas", lam_w: float = 0.05):
    xl64 = l2_norm(xl).astype(np.float64)
    xu64 = l2_norm(xu).astype(np.float64)
    D = xl64.shape[1]
    xa = np.concatenate([xl64, xu64], axis=0)
    mu = xa.mean(axis=0, keepdims=True)
    dt = xa - mu
    st = (dt.T @ dt) / max(len(xa) - 1, 1)
    sw = np.zeros((D, D), dtype=np.float64)
    tot_w, n_eff = 0.0, 0.0
    for k in np.unique(yl):
        m = yl == k
        nk = int(m.sum())
        if nk < 2:
            continue
        xk = xl64[m]
        dk = xk - xk.mean(axis=0, keepdims=True)
        cov_k = (dk.T @ dk) / float(nk - 1)
        wk = (nk - 1.0) / ((nk - 1.0) + 5.0) if class_balanced else float(nk - 1)
        sw += wk * cov_k
        tot_w += wk
        n_eff += float(nk - 1)
    sw /= max(tot_w, 1e-12)
    tr_w = float(np.trace(sw)) / D
    tr_t = float(np.trace(st)) / D
    if shrinkage == "oas":
        rho = _oas_shrinkage_alpha(sw, n_eff=max(n_eff, 2.0))
        sw_reg = (1.0 - rho) * sw + rho * max(tr_w, 1e-8) * np.eye(D)
    else:
        rho = lam_w / (1.0 + lam_w)
        sw_reg = sw + lam_w * max(tr_w, 1e-8) * np.eye(D)
    st_reg = st + 1e-6 * max(tr_t, 1e-8) * np.eye(D)
    ew, vw = np.linalg.eigh(sw_reg)
    ew = np.maximum(ew, 1e-12)
    sw_ih = (vw * (ew ** -0.5)[None, :]) @ vw.T
    M = sw_ih @ st_reg @ sw_ih
    M = 0.5 * (M + M.T)
    gamma, U = np.linalg.eigh(M)
    return mu, sw_ih, np.maximum(gamma, 1e-12), U, float(rho)


def eval_transform(ds_name: str, t_name: str, xl: np.ndarray, yl: np.ndarray, xt: np.ndarray, yt: np.ndarray,
                   mu: np.ndarray, T: np.ndarray, K: int, C: int, nfew_set: set, run_cluster: bool = True) -> Dict:
    zl = l2_norm((xl.astype(np.float64) - mu) @ T).astype(np.float32)
    zt = l2_norm((xt.astype(np.float64) - mu) @ T).astype(np.float32)
    m_k, m_n, m_nf = yt < K, yt >= K, np.isin(yt, list(nfew_set))
    sw_k, sb_k, snr_k = scatter_metrics(zt[m_k], yt[m_k])
    sw_n, sb_n, snr_n = scatter_metrics(zt[m_n], yt[m_n])
    row = {
        "dataset": ds_name, "transform": t_name,
        "pur5_old": knn_purity(zt[m_k], yt[m_k], 5),
        "pur5_new": knn_purity(zt[m_n], yt[m_n], 5),
        "pur5_ufew": knn_purity(zt[m_nf], yt[m_nf], 5),
        "sw_old": sw_k, "sb_old": sb_k, "fisher_old": snr_k,
        "sw_new": sw_n, "sb_new": sb_n, "fisher_new": snr_n,
    }
    if run_cluster:
        p_km = run_greedy_kmeans_gpu(zt, C, seed=0)
        m_km = hungarian_metrics(yt, p_km, K, nfew_set)
        p_aw = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="ward", seed=0)["pred"]
        m_aw = hungarian_metrics(yt, p_aw, K, nfew_set)
        p_cw = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="cap_ward", seed=0)["pred"]
        m_cw = hungarian_metrics(yt, p_cw, K, nfew_set)
        for pfx, md in [("KM", m_km), ("AW", m_aw), ("CW", m_cw)]:
            for k_m, v_m in md.items():
                row[f"{pfx}_{k_m}"] = v_m
    return row


def main() -> None:
    datasets = [
        ("IN100-LT_ep0", EVIDENCE / "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr00/final_features.npz"),
        ("Aircraft_ep0", EVIDENCE / "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz"),
        ("C100-IR50_plain", EVIDENCE / "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_plain/final_features.npz"),
    ]
    rows_10way, rows_prog, rows_comp = [], [], []

    for ds_name, p in datasets:
        if not p.is_file():
            continue
        u = load_npz(p)
        xl, yl, xu, yu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["yu"], u["xt"], u["yt"], u["K"], u["C"]
        D = xl.shape[1]
        nfew = get_novel_few_classes(yu, K, C)
        mu, sw_ih, gamma, U, rho = fit_eig_parts(xl, yl, xu, class_balanced=True, shrinkage="oas")
        keep_hi = gamma > 1.0
        n_low = int((~keep_hi).sum())
        low_energy_frac = float(gamma[~keep_hi].sum() / gamma.sum())
        print(f"\n=== {ds_name} (D={D}, n_low={n_low}, low_energy={100*low_energy_frac:.1f}%, rho={rho:.3f}) ===", flush=True)

        # ---- 10-Way Controlled Intervention ----
        rng = np.random.default_rng(42)
        g_bin = np.where(keep_hi, 1.0, 0.0)
        g_wie = np.sqrt(np.maximum(0.0, 1.0 - 1.0 / gamma))
        g_dp = (gamma ** -0.20) * g_wie

        # Random matched dimension (in whitened U coordinates)
        rand_dim_keep = np.zeros(D)
        rand_dim_keep[rng.choice(D, size=int(keep_hi.sum()), replace=False)] = 1.0

        # Random matched energy: greedily drop random eigenvectors until dropped gamma energy ~= low_energy_frac
        perm_idx = rng.permutation(D)
        cum_e = np.cumsum(gamma[perm_idx]) / gamma.sum()
        n_drop_e = int(np.searchsorted(cum_e, low_energy_frac)) + 1
        rand_e_keep = np.ones(D)
        rand_e_keep[perm_idx[:min(n_drop_e, D - 10)]] = 0.0

        # Random eigenvalue permutation (keep U fixed, permute Dual-Pow gains across eigenvectors!)
        g_perm = g_dp[rng.permutation(D)]

        ten_list = [
            ("01_Raw", np.zeros((1, D)), np.eye(D)),
            ("02_Center_Only", mu, np.eye(D)),
            ("03_Within_Whiten", mu, sw_ih),
            ("04_Binary_Drop_g<=1", mu, sw_ih @ (U * g_bin[None, :]) @ U.T),
            ("05_Wiener_b0", mu, sw_ih @ (U * g_wie[None, :]) @ U.T),
            ("06_DualPow_b02", mu, sw_ih @ (U * g_dp[None, :]) @ U.T),
            ("07_Rand_Matched_Dim", mu, sw_ih @ (U * rand_dim_keep[None, :]) @ U.T),
            ("08_Rand_Matched_Energy", mu, sw_ih @ (U * rand_e_keep[None, :]) @ U.T),
            ("09_Rand_Eig_Perm", mu, sw_ih @ (U * g_perm[None, :]) @ U.T),
        ]
        for t_name, mu_t, T_t in ten_list:
            r = eval_transform(ds_name, t_name, xl, yl, xt, yt, mu_t, T_t, K, C, nfew, run_cluster=True)
            rows_10way.append(r)
            print(f"  {t_name:24s} | pur5 Old={r['pur5_old']:5.1f} New={r['pur5_new']:5.1f} uF={r['pur5_ufew']:5.1f} | "
                  f"KM All/New={r['KM_all']:5.1f}/{r['KM_new']:5.1f} | AW={r['AW_all']:5.1f} | CW All/New={r['CW_all']:5.1f}/{r['CW_new']:5.1f}", flush=True)

        # ---- Progressive Restoration 0% -> 100% of gamma <= 1 ----
        low_idx = np.where(~keep_hi)[0]  # sorted ascending by gamma
        for frac in [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]:
            k_rest = int(round(frac * len(low_idx)))
            g_pr = np.where(keep_hi, 1.0, 0.0)
            if k_rest > 0:
                # Restore highest-gamma portion of low_idx first (most conservative test)
                g_pr[low_idx[len(low_idx) - k_rest :]] = 1.0
            r = eval_transform(ds_name, f"restore_{int(100*frac):03d}pct", xl, yl, xt, yt, mu, sw_ih @ (U * g_pr[None, :]) @ U.T, K, C, nfew, run_cluster=True)
            r["restore_frac"] = frac
            rows_prog.append(r)

        # ---- Component-by-Component Isolation ----
        # (a) Shuffled Known labels (3 seeds)
        shuf_yl = rng.permutation(yl)
        mu_s, sw_s, gam_s, U_s, _ = fit_eig_parts(xl, shuf_yl, xu, class_balanced=True, shrinkage="oas")
        # (b) Unweighted Sigma_W (frequency-weighted by nk-1 instead of class-balanced)
        mu_u, sw_u, gam_u, U_u, _ = fit_eig_parts(xl, yl, xu, class_balanced=False, shrinkage="oas")
        # (c) Fixed shrinkage (no OAS) lam=0.05 & tiny lam=1e-4
        mu_f, sw_f, gam_f, U_f, _ = fit_eig_parts(xl, yl, xu, class_balanced=True, shrinkage="fixed", lam_w=0.05)
        mu_t, sw_t, gam_t, U_t, _ = fit_eig_parts(xl, yl, xu, class_balanced=True, shrinkage="fixed", lam_w=1e-4)
        # (d) Total ZCA
        tr_zca = SpectralOpenWorldFilter(mode="zca_total", shrinkage="oas").fit(xl, yl, xu)

        comp_list = [
            ("C1_Raw", np.zeros((1, D)), np.eye(D)),
            ("C2_Total_ZCA_no_W", tr_zca.mu, tr_zca.T),
            ("C3_Shuffled_Known_Within", mu_s, sw_s),
            ("C4_Unweighted_W_OAS_Within", mu_u, sw_u),
            ("C5_ClassBal_W_NoOAS_1e-4_Within", mu_t, sw_t),
            ("C6_ClassBal_W_Fixed005_Within", mu_f, sw_f),
            ("C7_ClassBal_W_OAS_Within", mu, sw_ih),
            ("C8_ClassBal_W_OAS_Wiener_b0", mu, sw_ih @ (U * g_wie[None, :]) @ U.T),
            ("C9_ClassBal_W_OAS_DualPow_b02", mu, sw_ih @ (U * g_dp[None, :]) @ U.T),
            ("C10_Unweighted_W_OAS_DualPow", mu_u, sw_u @ (U_u * ((gam_u ** -0.20) * np.sqrt(np.maximum(0.0, 1.0 - 1.0 / gam_u)))[None, :]) @ U_u.T),
        ]
        for c_name, mu_c, T_c in comp_list:
            rows_comp.append(eval_transform(ds_name, c_name, xl, yl, xt, yt, mu_c, T_c, K, C, nfew, run_cluster=True))

    pd.DataFrame(rows_10way).to_csv(OUT / "a3_10way_e3_intervention.csv", index=False)
    pd.DataFrame(rows_prog).to_csv(OUT / "a3_progressive_restoration.csv", index=False)
    pd.DataFrame(rows_comp).to_csv(OUT / "a4_9component_isolation.csv", index=False)
    print("\n[SAVED ALL A3/A4 OFFLINE CSVs!]", flush=True)


if __name__ == "__main__":
    main()
