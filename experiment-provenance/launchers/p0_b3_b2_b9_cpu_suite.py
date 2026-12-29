"""Investigation V3 — CPU Audit Suite:
  - P0: V2 Reconciliation & Exact Denominator / Protocol Audit
  - B3: Shuffled-Labels Paradox Resolution (audit_bacon_v3par + E4 C100/Aircraft)
  - B2: W_K -> W_N Directional Variance Transferability (Raw + De-anisotropized T-whitened + 100 matched-spectrum perms)
  - B9: Classical Metric Baselines Benchmark (RCA JMLR 2005, XQDA Known-Only CVPR 2015, Total-ZCA vs SW-GCD)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, _oas_shrinkage_alpha, l2_norm

V3 = Path(r"D:\gcd-hosts\investigation_v3\20261228_v3")
OUT = V3 / "results"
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
    return {c for c, _ in cnts[: max(1, len(cnts) // 3)]}


def mixed_and_novel_only_knn(xt: np.ndarray, yt: np.ndarray, K: int, nfew: set, k: int = 5) -> Dict[str, float]:
    xn = l2_norm(xt).astype(np.float32)
    S = xn @ xn.T
    np.fill_diagonal(S, -1e9)
    idx = np.argpartition(-S, kth=k, axis=1)[:, :k]
    nbr_y = yt[idx]
    m_k = yt < K
    m_n = ~m_k
    m_nf = np.isin(yt, list(nfew))
    pur_old = 100.0 * float((nbr_y[m_k] == yt[m_k, None]).mean())
    pur_new = 100.0 * float((nbr_y[m_n] == yt[m_n, None]).mean())
    pur_nf = 100.0 * float((nbr_y[m_nf] == yt[m_nf, None]).mean()) if m_nf.any() else float("nan")
    wrong_n = nbr_y[m_n] != yt[m_n, None]
    n2k_knn = 100.0 * float((wrong_n & (nbr_y[m_n] < K)).mean())
    n2n_knn = 100.0 * float((wrong_n & (nbr_y[m_n] >= K)).mean())
    # Verify exact sum = 100%
    assert abs((pur_new + n2k_knn + n2n_knn) - 100.0) < 1e-4

    # Novel-only pool
    xn_n = xn[m_n]
    yt_n = yt[m_n]
    Sn = xn_n @ xn_n.T
    np.fill_diagonal(Sn, -1e9)
    idx_n = np.argpartition(-Sn, kth=k, axis=1)[:, :k]
    pur_new_only = 100.0 * float((yt_n[idx_n] == yt_n[:, None]).mean())
    return {
        "pur5_old_mixed": pur_old,
        "pur5_new_mixed": pur_new,
        "pur5_ufew_mixed": pur_nf,
        "pur5_new_only": pur_new_only,
        "knn_n2k": n2k_knn,
        "knn_n2n": n2n_knn,
    }


def full_cluster_audit(yt: np.ndarray, yp: np.ndarray, K: int, C: int, nfew: set) -> Dict[str, float]:
    D_m = max(int(yt.max()), int(yp.max())) + 1
    w = np.zeros((D_m, D_m), dtype=np.int64)
    np.add.at(w, (yp, yt), 1)
    r, c = linear_sum_assignment(w.max() - w)
    mp = {int(ri): int(ci) for ri, ci in zip(r, c)}
    mapped = np.array([mp.get(int(p), -1) for p in yp], dtype=np.int64)

    # Macro per-class
    cls_acc = {}
    for cls in range(C):
        m = yt == cls
        if m.any():
            cls_acc[cls] = 100.0 * float((mapped[m] == cls).mean())
    mac_all = float(np.mean(list(cls_acc.values())))
    mac_old = float(np.mean([cls_acc[c] for c in range(K) if c in cls_acc]))
    mac_new = float(np.mean([cls_acc[c] for c in range(K, C) if c in cls_acc]))
    mac_uf = float(np.mean([cls_acc[c] for c in nfew if c in cls_acc]))

    # Exact identity check
    assert abs(mac_all - ((K / C) * mac_old + ((C - K) / C) * mac_new)) < 1e-4

    # Conditional micro confusion rates (denominators strictly separated!)
    m_k = yt < K
    m_n = ~m_k
    new_mic = 100.0 * float((mapped[m_n] == yt[m_n]).mean())
    n2k = 100.0 * float(((mapped[m_n] != yt[m_n]) & (mapped[m_n] < K)).mean())
    n2n = 100.0 * float(((mapped[m_n] != yt[m_n]) & (mapped[m_n] >= K)).mean())
    assert abs((new_mic + n2k + n2n) - 100.0) < 1e-4

    k2n = 100.0 * float(((mapped[m_k] != yt[m_k]) & (mapped[m_k] >= K)).mean())
    k2k = 100.0 * float(((mapped[m_k] != yt[m_k]) & (mapped[m_k] < K)).mean())
    pred_novel_frac = 100.0 * float((mapped >= K).mean())
    true_novel_frac = 100.0 * float(m_n.mean())

    # Permutation-invariant metrics (independent of Hungarian!)
    ari_all = 100.0 * float(adjusted_rand_score(yt, yp))
    ari_old = 100.0 * float(adjusted_rand_score(yt[m_k], yp[m_k]))
    ari_new = 100.0 * float(adjusted_rand_score(yt[m_n], yp[m_n]))
    nmi_new = 100.0 * float(normalized_mutual_info_score(yt[m_n], yp[m_n]))

    return {
        "mac_all": mac_all, "mac_old": mac_old, "mac_new": mac_new, "mac_ufew": mac_uf,
        "new_mic": new_mic, "n2k": n2k, "n2n": n2n, "k2k": k2k, "k2n": k2n,
        "pred_novel_pct": pred_novel_frac, "true_novel_pct": true_novel_frac,
        "ari_all": ari_all, "ari_old": ari_old, "ari_new": ari_new, "nmi_new": nmi_new,
    }


def fit_cov_matrix(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, kind: str, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Returns (mu, cov_matrix, shrinkage_rho)."""
    D = xl.shape[1]
    x_all = np.concatenate([xl, xu], axis=0).astype(np.float64)
    mu = x_all.mean(axis=0, keepdims=True)
    xl64 = xl.astype(np.float64)

    if kind == "T_LU":
        dt = x_all - mu
        S = (dt.T @ dt) / max(len(x_all) - 1, 1)
        rho = _oas_shrinkage_alpha(S, n_eff=float(len(x_all) - 1))
        return mu, (1.0 - rho) * S + rho * (float(np.trace(S)) / D) * np.eye(D), rho
    if kind == "T_L":
        mu_l = xl64.mean(axis=0, keepdims=True)
        dt = xl64 - mu_l
        S = (dt.T @ dt) / max(len(xl64) - 1, 1)
        rho = _oas_shrinkage_alpha(S, n_eff=float(len(xl64) - 1))
        return mu, (1.0 - rho) * S + rho * (float(np.trace(S)) / D) * np.eye(D), rho

    yl_use = np.random.default_rng(seed).permutation(yl) if "shuf" in kind else yl

    if kind in ("v3_fixed01_true", "v3_fixed01_shuf"):
        # EXACT formula from NCD_GCD (3).docx Section B3!
        res_list = []
        for k in np.unique(yl_use):
            m = yl_use == k
            nk = int(m.sum())
            if nk < 2:
                continue
            dk = xl64[m] - xl64[m].mean(axis=0, keepdims=True)
            res_list.append(dk / np.sqrt(float(nk - 1 + 5)))
        R = np.concatenate(res_list, axis=0)
        W = R.T @ R
        Wp = 0.9 * W + 0.1 * (float(np.trace(W)) / D) * np.eye(D)
        return mu, Wp, 0.10

    # Standard pooled or class-balanced W
    W = np.zeros((D, D), dtype=np.float64)
    tot_w, n_eff = 0.0, 0.0
    class_bal = "unweighted" not in kind and "rca" not in kind
    for k in np.unique(yl_use):
        m = yl_use == k
        nk = int(m.sum())
        if nk < 2:
            continue
        dk = xl64[m] - xl64[m].mean(axis=0, keepdims=True)
        wk = (nk - 1.0) / ((nk - 1.0) + 5.0) if class_bal else float(nk - 1)
        W += wk * ((dk.T @ dk) / float(nk - 1))
        tot_w += wk
        n_eff += float(nk - 1)
    W /= max(tot_w, 1e-12)
    if "nooas" in kind or kind == "rca_orig":
        rho = 1e-4
    else:
        rho = _oas_shrinkage_alpha(W, n_eff=max(n_eff, 2.0))
    Wp = (1.0 - rho) * W + rho * (float(np.trace(W)) / D) * np.eye(D)
    return mu, Wp, rho


def inv_sqrt_sym(M: np.ndarray) -> np.ndarray:
    e, v = np.linalg.eigh(0.5 * (M + M.T))
    return (v * (np.maximum(e, 1e-12) ** -0.5)[None, :]) @ v.T


# ==================== PART 1: P0 V2 RECONCILIATION ====================
def run_p0_reconciliation() -> None:
    print("\n================ [P0] V2 RECONCILIATION & PROTOCOL AUDIT ================", flush=True)
    rows = []
    # 1. Count all unique E4 runs across modal_pulled, full_mmf_table, kaggle_in100, kaggle_wave8
    mp_jsons = list(Path(r"D:\gcd-hosts\icml_investigation_20261228\results\modal_pulled").rglob("summary.json"))
    mmf_df = pd.read_csv(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results\a5_all_e4_mmf_combined.csv")
    e4_oldnew = pd.read_csv(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results\a5_e4_36runs_old_new_exact.csv")
    k_in100 = [
        Path(r"D:\gcd-hosts\icml_investigation_20261228\results\kaggle_in100_shuffled_known\sowf_out\e4_in100_simgcd_shuffled_known\summary.json"),
        Path(r"D:\gcd-hosts\icml_investigation_20261228\results\kaggle_in100_within_only\sowf_out\e4_in100_simgcd_within_only\summary.json"),
    ]
    e4_npzs = sorted(Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\e4_npzs").glob("*.npz"))

    rows.append({"item": "modal_pulled_e4_summary_jsons", "count": len([p for p in mp_jsons if "e4_" in p.parent.name]), "note": "Aircraft (16) + C100-IR50 (18, incl. s1/s2 lr02) = 34 Modal E4 runs"})
    rows.append({"item": "a5_e4_36runs_old_new_exact.csv", "count": len(e4_oldnew), "note": "Updated after tam12 lr02 s1/s2 pull -> 34 rows (was 32 before s1/s2 finished!)"})
    rows.append({"item": "kaggle_in100_e4_runs", "count": sum(1 for p in k_in100 if p.is_file()), "note": "e4_in100_simgcd_shuffled_known & e4_in100_simgcd_within_only"})
    rows.append({"item": "a5_all_e4_mmf_combined_unique_runs", "count": int(mmf_df["run_name"].nunique()), "note": "Combined Modal + Kaggle MMF table unique run_names"})
    rows.append({"item": "e4_npzs_pulled_for_4way", "count": len(e4_npzs), "note": "10 checkpoints x 2 decoders = 20 rows in a5_e4_4way_and_perclass.csv"})

    # 2. Protocol reconciliation on e4_air_simgcd_dual_pow.npz & e4_c100ir50_bacon_dual_pow.npz
    for npz_p in [
        Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\e4_npzs\e4_air_simgcd_dual_pow.npz"),
        Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\e4_npzs\e4_c100ir50_bacon_dual_pow.npz"),
    ]:
        u = load_npz(npz_p)
        xl, yl, xu, yu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["yu"], u["xt"], u["yt"], u["K"], u["C"]
        nfew = get_novel_few_classes(yu, K, C)
        for mode_lbl, f_mode, beta in [("Raw", None, 0.0), ("Wiener_b0", "wiener", 0.0), ("DualPow_b02", "dual_pow", 0.20)]:
            if f_mode is None:
                zl, zt = xl, xt
            else:
                flt = SpectralOpenWorldFilter(mode=f_mode, dual_beta=beta, shrinkage="oas").fit(xl, yl, xu)
                zl, zt = flt.transform(xl), flt.transform(xt)
            for dec in ["KM", "AW", "CW"]:
                if dec == "KM":
                    yp = run_greedy_kmeans_gpu(zt, C, seed=0)
                elif dec == "AW":
                    yp = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="ward", seed=0)["pred"]
                else:
                    yp = eb_ward_merge(zt, num_classes=C, xl=zl, yl=yl, mode="cap_ward", seed=0)["pred"]
                m = full_cluster_audit(yt, yp, K, C, nfew)
                rows.append({
                    "item": f"proto_check::{npz_p.stem}::{mode_lbl}+{dec}",
                    "count": 1,
                    "note": f"All={m['mac_all']:.2f} Old={m['mac_old']:.2f} New={m['mac_new']:.2f} uF={m['mac_ufew']:.2f} | N2K={m['n2k']:.1f} N2N={m['n2n']:.1f} ARI_new={m['ari_new']:.1f}",
                })
                print(f"  [P0] {npz_p.stem:30s} {mode_lbl:11s}+{dec:2s} -> All={m['mac_all']:5.2f} Old={m['mac_old']:5.2f} New={m['mac_new']:5.2f} uF={m['mac_ufew']:5.2f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "v2_reconciliation.csv", index=False)


# ==================== PART 2: B3 SHUFFLED-LABELS PARADOX ====================
def run_b3_shuffled_paradox() -> None:
    print("\n================ [B3] SHUFFLED-LABELS PARADOX RESOLUTION ================", flush=True)
    rows = []
    # 1. Exact reproduction on audit_bacon_v3par_c100_ir50_s0_ema_{plain,noplda,swgcd}
    audit_root = EVIDENCE / "colab_pack4_audit"
    for ckpt in ["audit_bacon_v3par_c100_ir50_s0_ema_plain", "audit_bacon_v3par_c100_ir50_s0_ema_noplda", "audit_bacon_v3par_c100_ir50_s0_ema_swgcd"]:
        p = audit_root / ckpt / "final_features.npz"
        u = load_npz(p)
        xl, yl, xu, yu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["yu"], u["xt"], u["yt"], u["K"], u["C"]
        nfew = get_novel_few_classes(yu, K, C)
        assert xl.shape == (4418, 768) and xu.shape == (6931, 768) and xt.shape == (10000, 768) and K == 80 and C == 100

        transforms = [
            ("Raw", None, 0),
            ("V3_Fixed01_Within_True", "v3_fixed01_true", 0),
            ("V3_Fixed01_Within_Shuf_s0", "v3_fixed01_shuf", 0),
            ("V3_Fixed01_Within_Shuf_s1", "v3_fixed01_shuf", 1),
            ("V3_Fixed01_Within_Shuf_s2", "v3_fixed01_shuf", 2),
            ("OAS_Within_True", "oas_true", 0),
            ("OAS_Within_Shuf_s0", "oas_shuf", 0),
            ("OAS_Total_ZCA_L", "T_L", 0),
            ("OAS_Total_ZCA_LU", "T_LU", 0),
        ]
        print(f"\n  --- {ckpt} ---", flush=True)
        for tname, kind, sd in transforms:
            if kind is None:
                zt = xt
                rho = 0.0
            else:
                mu, Wp, rho = fit_cov_matrix(xl, yl, xu, kind, seed=sd)
                Wih = inv_sqrt_sym(Wp)
                zt = l2_norm(((xt.astype(np.float64) - mu) @ Wih).astype(np.float32))
            knn = mixed_and_novel_only_knn(zt, yt, K, nfew, k=5)
            # Run KM on key transforms (skip s1/s2 repeats for speed)
            if not tname.endswith(("_s1", "_s2")):
                yp = run_greedy_kmeans_gpu(zt, C, seed=0)
                cl = full_cluster_audit(yt, yp, K, C, nfew)
            else:
                cl = {}
            r = {"dataset": ckpt, "transform": tname, "rho": rho, **knn, **cl}
            rows.append(r)
            km_str = f"KM All/Old/New={cl['mac_all']:5.2f}/{cl['mac_old']:5.2f}/{cl['mac_new']:5.2f} ARI_N={cl['ari_new']:4.1f} predN={cl['pred_novel_pct']:4.1f}%" if cl else ""
            print(f"    {tname:26s} | pur5 Old={knn['pur5_old_mixed']:5.2f} New(mix)={knn['pur5_new_mixed']:5.2f} New(only)={knn['pur5_new_only']:5.2f} N2K={knn['knn_n2k']:4.1f} N2N={knn['knn_n2n']:4.1f} | {km_str}", flush=True)

    # 2. Training E4 checkpoints on CIFAR-100 IR50 & Aircraft (Raw Student Features!)
    print("\n  --- E4 Training Checkpoints (Raw Student Features: Shuffled-Known vs Dual-Pow vs LR0.2) ---", flush=True)
    for npz_p in sorted(Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\e4_npzs").glob("*.npz")):
        u = load_npz(npz_p)
        xl, yl, xu, yu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["yu"], u["xt"], u["yt"], u["K"], u["C"]
        nfew = get_novel_few_classes(yu, K, C)
        knn = mixed_and_novel_only_knn(xt, yt, K, nfew, k=5)
        yp = run_greedy_kmeans_gpu(xt, C, seed=0)
        cl = full_cluster_audit(yt, yp, K, C, nfew)
        rows.append({"dataset": f"E4_RAW::{npz_p.stem}", "transform": "Raw_Student", "rho": 0.0, **knn, **cl})
        print(f"    {npz_p.stem:34s} | pur5 Old/New={knn['pur5_old_mixed']:5.2f}/{knn['pur5_new_mixed']:5.2f} (only={knn['pur5_new_only']:5.2f}) | KM All/Old/New={cl['mac_all']:5.2f}/{cl['mac_old']:5.2f}/{cl['mac_new']:5.2f} | ARI Old/New={cl['ari_old']:4.1f}/{cl['ari_new']:4.1f} | K2N={cl['k2n']:4.1f} N2K={cl['n2k']:4.1f} predN={cl['pred_novel_pct']:4.1f}% (true={cl['true_novel_pct']:4.1f}%)", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "b3_shuffled_paradox.csv", index=False)


# ==================== PART 3: B2 W_K -> W_N TRANSFERABILITY ====================
def run_b2_wk_wn_transfer() -> None:
    print("\n================ [B2] DOES W_K PREDICT W_N BETTER THAN UNLABELED T? ================", flush=True)
    datasets = [
        ("IN100-LT_ep0", EVIDENCE / "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr00/final_features.npz"),
        ("Aircraft_ep0", EVIDENCE / "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz"),
        ("C100-IR50_plain", EVIDENCE / "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_plain/final_features.npz"),
        ("C100-IR50_v3par_plain", EVIDENCE / "colab_pack4_audit/audit_bacon_v3par_c100_ir50_s0_ema_plain/final_features.npz"),
    ]
    rows = []
    rng = np.random.default_rng(2026)

    for ds_name, p in datasets:
        if not p.is_file():
            continue
        u = load_npz(p)
        xl, yl, xu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["xt"], u["yt"], u["K"], u["C"]
        D = xl.shape[1]

        # Evaluation-ONLY W_N from held-out Test Novel classes (NEVER used in estimation!)
        m_n = yt >= K
        xt_n, yt_n = xt[m_n].astype(np.float64), yt[m_n]
        WN = np.zeros((D, D), dtype=np.float64)
        n_cls_n = 0
        for c in np.unique(yt_n):
            mc = yt_n == c
            if mc.sum() < 2:
                continue
            dc = xt_n[mc] - xt_n[mc].mean(axis=0, keepdims=True)
            WN += (dc.T @ dc) / float(mc.sum() - 1)
            n_cls_n += 1
        WN /= max(n_cls_n, 1)

        # Fit estimators strictly on train (L, L U U)
        _, T_LU, _ = fit_cov_matrix(xl, yl, xu, "T_LU")
        _, T_L, _ = fit_cov_matrix(xl, yl, xu, "T_L")
        _, WK_cb, _ = fit_cov_matrix(xl, yl, xu, "oas_true")
        _, WK_uw, _ = fit_cov_matrix(xl, yl, xu, "unweighted_true")
        _, W_shuf, _ = fit_cov_matrix(xl, yl, xu, "oas_shuf", seed=0)
        W_diag = np.diag(np.diag(WK_cb))

        # Global T^{-1/2} whitening to remove shared global anisotropy!
        T_ih = inv_sqrt_sym(T_LU)
        WN_de = T_ih @ WN @ T_ih

        print(f"\n  --- {ds_name} (K={K}, C={C}, D={D}) ---", flush=True)
        for ename, S_hat in [
            ("WK_ClassBal_OAS", WK_cb),
            ("WK_Unweighted_OAS", WK_uw),
            ("W_Shuffled_OAS", W_shuf),
            ("T_L_Unlabeled", T_L),
            ("T_LU_Unlabeled", T_LU),
            ("Diag_WK", W_diag),
        ]:
            # (a) Raw coordinates: eigenbasis of S_hat
            evals_raw, evecs_raw = np.linalg.eigh(0.5 * (S_hat + S_hat.T))
            wn_var_raw = np.sum((WN @ evecs_raw) * evecs_raw, axis=0)
            rho_raw = float(spearmanr(evals_raw, wn_var_raw).statistic)
            # Log-var MSE after optimal scalar scale shift (matching trace)
            log_pred_r = np.log(np.maximum(evals_raw, 1e-12))
            log_true_r = np.log(np.maximum(wn_var_raw, 1e-12))
            mse_raw = float(np.mean((log_pred_r - log_pred_r.mean() - (log_true_r - log_true_r.mean())) ** 2))

            # (b) De-anisotropized (T_LU^{-1/2} whitened) coordinates!
            S_de = T_ih @ S_hat @ T_ih
            evals_de, evecs_de = np.linalg.eigh(0.5 * (S_de + S_de.T))
            wn_var_de = np.sum((WN_de @ evecs_de) * evecs_de, axis=0)
            rho_de = float(spearmanr(evals_de, wn_var_de).statistic)
            log_pred_d = np.log(np.maximum(evals_de, 1e-12))
            log_true_d = np.log(np.maximum(wn_var_de, 1e-12))
            mse_de = float(np.mean((log_pred_d - log_pred_d.mean() - (log_true_d - log_true_d.mean())) ** 2))

            # 100 matched-spectrum permutations in T-whitened space (only for WK_ClassBal_OAS)
            perm_mean, perm_std, p_val = float("nan"), float("nan"), float("nan")
            if ename == "WK_ClassBal_OAS":
                perm_rhos = []
                for _ in range(100):
                    p_idx = rng.permutation(D)
                    perm_rhos.append(float(spearmanr(evals_de[p_idx], wn_var_de).statistic))
                perm_mean = float(np.mean(perm_rhos))
                perm_std = float(np.std(perm_rhos))
                p_val = float((np.sum(np.array(perm_rhos) >= rho_de) + 1) / 101.0)

            rows.append({
                "dataset": ds_name, "estimator": ename,
                "rho_raw": rho_raw, "logvar_mse_raw": mse_raw,
                "rho_de_aniso_T": rho_de, "logvar_mse_de_T": mse_de,
                "perm100_mean": perm_mean, "perm100_std": perm_std, "perm100_pval": p_val,
            })
            p_str = f" | perm100={perm_mean:+.3f}+/-{perm_std:.3f} (p={p_val:.3f})" if not np.isnan(p_val) else ""
            print(f"    {ename:20s} | RAW rho={rho_raw:+.3f} (mse={mse_raw:.3f}) | DE-ANISO(T) rho={rho_de:+.3f} (mse={mse_de:.3f}){p_str}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "b2_wk_wn_transfer.csv", index=False)


# ==================== PART 4: B9 CLASSICAL METRIC BENCHMARK (RCA / XQDA) ====================
def run_b9_rca_xqda() -> None:
    print("\n================ [B9] NOVELTY BENCHMARK: RCA (2005) & XQDA (2015) vs SW-GCD ================", flush=True)
    datasets = [
        ("IN100-LT_ep0", EVIDENCE / "ijcai_step23_modal/dr_bacon_in100_s0_50ep_lr00/final_features.npz"),
        ("Aircraft_ep0", EVIDENCE / "ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz"),
        ("C100-IR50_plain", EVIDENCE / "modal_bacon_v2/bacon_v2_c100_ir50_s1_100ep_plain/final_features.npz"),
    ]
    rows = []
    for ds_name, p in datasets:
        if not p.is_file():
            continue
        u = load_npz(p)
        xl, yl, xu, yu, xt, yt, K, C = u["xl"], u["yl"], u["xu"], u["yu"], u["xt"], u["yt"], u["K"], u["C"]
        nfew = get_novel_few_classes(yu, K, C)
        D = xl.shape[1]

        # 1. Raw
        mu0 = np.zeros((1, D))
        # 2. RCA (Bar-Hillel et al., JMLR 2005): pooled residual covariance W^{-1/2} (tiny reg 1e-4)
        mu_rca, W_rca, _ = fit_cov_matrix(xl, yl, xu, "rca_orig")
        T_rca_orig = inv_sqrt_sym(W_rca)
        # 3. RCA + OAS
        mu_rcao, W_rcao, _ = fit_cov_matrix(xl, yl, xu, "unweighted_true")
        T_rca_oas = inv_sqrt_sym(W_rcao)
        # 4. XQDA (Liao et al., CVPR 2015) Known-Only: generalized eigenproblem (T_L, W_K) with sqrt(max(0, 1 - 1/gamma_K))
        mu_l = xl.astype(np.float64).mean(axis=0, keepdims=True)
        _, T_L, _ = fit_cov_matrix(xl, yl, xu, "T_L")
        _, WK_oas, _ = fit_cov_matrix(xl, yl, xu, "oas_true")
        WK_ih = inv_sqrt_sym(WK_oas)
        M_xqda = 0.5 * (WK_ih @ T_L @ WK_ih + (WK_ih @ T_L @ WK_ih).T)
        g_xqda, U_xqda = np.linalg.eigh(M_xqda)
        w_xqda = np.sqrt(np.maximum(0.0, 1.0 - 1.0 / np.maximum(g_xqda, 1e-12)))
        T_xqda = WK_ih @ (U_xqda * w_xqda[None, :]) @ U_xqda.T
        # 5. Total-ZCA (Unlabeled only)
        mu_lu, T_LU, _ = fit_cov_matrix(xl, yl, xu, "T_LU")
        T_zca = inv_sqrt_sym(T_LU)
        # 6. SW Within-Only (Class-balanced OAS W_K^{-1/2})
        T_sw_within = WK_ih
        # 7. SW Wiener (beta=0) & Dual-Pow (beta=0.2) using open-world T_LU
        flt_wie = SpectralOpenWorldFilter(mode="wiener", dual_beta=0.0, shrinkage="oas").fit(xl, yl, xu)
        flt_dp = SpectralOpenWorldFilter(mode="dual_pow", dual_beta=0.20, shrinkage="oas").fit(xl, yl, xu)

        methods = [
            ("Raw", mu0, np.eye(D)),
            ("Total_ZCA_Unlabeled", mu_lu, T_zca),
            ("RCA_JMLR2005_Orig", mu_rca, T_rca_orig),
            ("RCA_JMLR2005_OAS", mu_rcao, T_rca_oas),
            ("XQDA_CVPR2015_KnownOnly", mu_l, T_xqda),
            ("SW_WithinOnly_CB_OAS", mu_lu, T_sw_within),
            ("SW_Wiener_OpenWorld_b0", flt_wie.mu, flt_wie.T),
            ("SW_DualPow_OpenWorld_b02", flt_dp.mu, flt_dp.T),
        ]
        print(f"\n  --- {ds_name} ---", flush=True)
        for mname, mu_m, T_m in methods:
            zt = l2_norm(((xt.astype(np.float64) - mu_m) @ T_m).astype(np.float32))
            knn = mixed_and_novel_only_knn(zt, yt, K, nfew, k=5)
            yp = run_greedy_kmeans_gpu(zt, C, seed=0)
            cl = full_cluster_audit(yt, yp, K, C, nfew)
            rows.append({"dataset": ds_name, "method": mname, **knn, **cl})
            print(f"    {mname:26s} | pur5 Old/New/uF={knn['pur5_old_mixed']:5.1f}/{knn['pur5_new_mixed']:5.1f}/{knn['pur5_ufew_mixed']:5.1f} | KM All/Old/New/uF={cl['mac_all']:5.1f}/{cl['mac_old']:5.1f}/{cl['mac_new']:5.1f}/{cl['mac_ufew']:5.1f} | ARI_N={cl['ari_new']:4.1f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "b9_rca_xqda_benchmark.csv", index=False)


if __name__ == "__main__":
    run_p0_reconciliation()
    run_b3_shuffled_paradox()
    run_b2_wk_wn_transfer()
    run_b9_rca_xqda()
    print("\n[ALL P0 / B3 / B2 / B9 CPU SUITES COMPLETED!]", flush=True)
