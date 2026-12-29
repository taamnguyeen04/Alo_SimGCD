"""Spectral Open-World Wiener Filter (SOWF) and Prior-Art Spectral/Clustering Comparators.

Strictly label-leakage-free: `fit()` accepts ONLY (x_lab, y_lab, x_du).
Never touches novel labels, test features, or test labels during fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import torch


def l2_norm(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def _oas_shrinkage_alpha(S: np.ndarray, n_eff: float) -> float:
    """Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) closed-form shrinkage intensity."""
    D = S.shape[0]
    tr_s = float(np.trace(S))
    tr_s2 = float(np.sum(S * S))
    if tr_s <= 1e-12 or n_eff <= 1.0:
        return 1.0
    num = (1.0 - 2.0 / D) * tr_s2 + tr_s * tr_s
    den = (n_eff + 1.0 - 2.0 / D) * (tr_s2 - (tr_s * tr_s) / D)
    if den <= 1e-12:
        return 1.0
    return float(np.clip(num / den, 0.01, 0.99))


@dataclass
class SpectralTransform:
    mu: np.ndarray           # [1, D] float32
    T: np.ndarray            # [D, D] float32
    gamma: np.ndarray        # [D] float64 generalized SNR eigenvalues
    stats: Dict[str, float]

    def transform(self, x: np.ndarray) -> np.ndarray:
        xn = l2_norm(x)
        out = (xn - self.mu) @ self.T
        return l2_norm(out)


class SpectralOpenWorldFilter:
    """Open-World Generalized Wiener Filter separating shared nuisance (Sigma_W) from
    open-world semantic variance (Sigma_T = Sigma_W + Sigma_B^{known+novel}).
    """

    def __init__(
        self,
        mode: str = "eb_sat",
        shrinkage: str = "oas",
        lam_w: float = 0.05,
        gamma_floor: float = 1.0,
        kappa_spec: float = 12.0,
        dual_beta: float = 0.20,
        wiener_p: float = 0.5,
        eb_m: float = 5.0,
        class_balanced_w: bool = True,
    ) -> None:
        self.mode = mode
        self.shrinkage = shrinkage
        self.lam_w = float(lam_w)
        self.gamma_floor = float(gamma_floor)
        self.kappa_spec = float(kappa_spec)
        self.dual_beta = float(dual_beta)
        self.wiener_p = float(wiener_p)
        self.eb_m = float(eb_m)
        self.class_balanced_w = bool(class_balanced_w)

    def fit(self, x_lab: np.ndarray, y_lab: np.ndarray, x_du: np.ndarray) -> SpectralTransform:
        xl = l2_norm(x_lab).astype(np.float64)
        xu = l2_norm(x_du).astype(np.float64)
        yl = np.asarray(y_lab, dtype=np.int64)
        assert xl.ndim == 2 and xu.ndim == 2 and xl.shape[1] == xu.shape[1]
        assert len(xl) == len(yl) and len(xl) > 0 and len(xu) > 0
        D = xl.shape[1]

        # 1. Open-World Total Covariance Sigma_T on D_L U D_U
        xa = np.concatenate([xl, xu], axis=0)
        mu = xa.mean(axis=0, keepdims=True)
        diff_t = xa - mu
        st = (diff_t.T @ diff_t) / max(len(xa) - 1, 1)

        # 2. Class-Balanced Empirical-Bayes Within-Class Nuisance Covariance Sigma_W from D_L ONLY
        sw = np.zeros((D, D), dtype=np.float64)
        tot_w = 0.0
        n_eff_dof = 0.0
        if self.mode == 'shuffled_known':
            rng_shuf = np.random.default_rng(12345)
            yl = rng_shuf.permutation(yl)
        uniq_k = np.unique(yl)
        for k in uniq_k:
            m = (yl == k)
            nk = int(m.sum())
            if nk < 2:
                continue
            xk = xl[m]
            diff_k = xk - xk.mean(axis=0, keepdims=True)
            cov_k = (diff_k.T @ diff_k) / float(nk - 1)
            wk = (nk - 1.0) / ((nk - 1.0) + self.eb_m) if self.class_balanced_w else float(nk - 1)
            sw += wk * cov_k
            tot_w += wk
            n_eff_dof += float(nk - 1)

        if tot_w <= 1e-12:
            # Degenerate edge case: all labeled classes are 1-shot -> identity fallback!
            return SpectralTransform(
                mu=mu.astype(np.float32),
                T=np.eye(D, dtype=np.float32),
                gamma=np.ones(D, dtype=np.float64),
                stats={"fallback_identity": 1.0, "rho_w": 1.0},
            )

        sw /= tot_w
        tr_w = float(np.trace(sw)) / D
        tr_t = float(np.trace(st)) / D

        if self.shrinkage == "oas":
            rho_w = _oas_shrinkage_alpha(sw, n_eff=max(n_eff_dof, 2.0))
            sw_reg = (1.0 - rho_w) * sw + rho_w * max(tr_w, 1e-8) * np.eye(D, dtype=np.float64)
        elif self.shrinkage == "fixed":
            rho_w = self.lam_w / (1.0 + self.lam_w)
            sw_reg = sw + self.lam_w * max(tr_w, 1e-8) * np.eye(D, dtype=np.float64)
        else:
            raise ValueError(f"Unknown shrinkage: {self.shrinkage}")

        st_reg = st + 1e-6 * max(tr_t, 1e-8) * np.eye(D, dtype=np.float64)

        # Handle comparator modes cleanly
        if self.mode in ("raw", "l2sp_feat"):
            return SpectralTransform(
                mu=np.zeros((1, D), dtype=np.float32),
                T=np.eye(D, dtype=np.float32),
                gamma=np.ones(D, dtype=np.float64),
                stats={"rho_w": rho_w},
            )
        if self.mode == "zca_total":
            et, vt = np.linalg.eigh(st_reg)
            et = np.maximum(et, 0.0)
            T = (vt * ((et + self.lam_w * max(tr_t, 1e-8)) ** -0.5)[None, :]) @ vt.T
            return SpectralTransform(mu=mu.astype(np.float32), T=T.astype(np.float32), gamma=et, stats={"rho_w": rho_w})

        if self.mode == "fisher_lda":
            # Classical Known-only Fisher LDA comparator: Sigma_W^{-1/2} Sigma_B^{known} Sigma_W^{-1/2}
            ew, vw = np.linalg.eigh(sw_reg)
            ew = np.maximum(ew, 1e-12)
            sw_ih = (vw * (ew ** -0.5)[None, :]) @ vw.T
            mu_l = xl.mean(axis=0, keepdims=True)
            sb = np.zeros((D, D), dtype=np.float64)
            for k in uniq_k:
                m = (yl == k)
                ck = xl[m].mean(axis=0, keepdims=True) - mu_l
                sb += (ck.T @ ck) / max(len(uniq_k), 1)
            M_lda = sw_ih @ sb @ sw_ih
            M_lda = 0.5 * (M_lda + M_lda.T)
            el, ul = np.linalg.eigh(M_lda)
            # Keep top K-1 known discriminant directions
            keep = np.maximum(el, 0.0) > 1e-6 * max(float(el.max()), 1e-12)
            gain = np.where(keep, 1.0, 0.0)
            T = sw_ih @ (ul * gain[None, :]) @ ul.T
            return SpectralTransform(mu=mu_l.astype(np.float32), T=T.astype(np.float32), gamma=el, stats={"n_lda_dims": float(keep.sum())})

        # Generalized SNR eigensystem: M = S_W^{-1/2} S_T S_W^{-1/2}
        ew, vw = np.linalg.eigh(sw_reg)
        ew = np.maximum(ew, 1e-12)
        sw_inv_half = (vw * (ew ** -0.5)[None, :]) @ vw.T

        M = sw_inv_half @ st_reg @ sw_inv_half
        M = 0.5 * (M + M.T)
        gamma, U = np.linalg.eigh(M)
        gamma = np.maximum(gamma, 1e-12)

        excess = np.maximum(0.0, gamma - self.gamma_floor)
        pos_excess = excess[excess > 1e-6]
        s_bar = float(np.median(pos_excess)) if len(pos_excess) > 0 else 1.0

        if self.mode == "w_nuis":
            gain = np.ones_like(gamma)
        elif self.mode == "wiener":
            gain = np.maximum(0.0, 1.0 - self.gamma_floor / gamma) ** self.wiener_p
        elif self.mode == "eb_sat":
            # Empirical-Bayes Harmonic Spectral Saturation anchored to median semantic SNR s_bar!
            scale = self.kappa_spec * max(s_bar, 1e-6)
            s_tilde = (scale * excess) / (excess + scale + 1e-12)
            gain = np.sqrt(s_tilde / gamma)
        elif self.mode in ("dual_pow", "shuffled_known", "random_basis"):
            gain = (gamma ** (-self.dual_beta)) * np.sqrt(np.maximum(0.0, 1.0 - self.gamma_floor / gamma))
        else:
            raise ValueError(f"Unknown SOWF mode: {self.mode}")

        # Safety guard: if all gamma <= gamma_floor (degenerate), fall back to gentle w_nuis
        if float(np.max(gain)) <= 1e-8:
            gain = np.ones_like(gamma)

        T = sw_inv_half @ (U * gain[None, :]) @ U.T
        if self.mode == 'random_basis':
            _, svals, _ = np.linalg.svd(T, full_matrices=False)
            rng_rb = np.random.default_rng(54321)
            Q_rand, _ = np.linalg.qr(rng_rb.standard_normal((D, D)))
            T = (Q_rand * svals[None, :]) @ Q_rand.T
        stats = {
            "rho_w": float(rho_w),
            "tr_T_over_W": float(tr_t / max(tr_w, 1e-12)),
            "n_gt1": float((gamma > 1.0).sum()),
            "gamma_med": float(np.median(gamma)),
            "gamma_max": float(gamma.max()),
            "s_bar": float(s_bar),
        }
        return SpectralTransform(mu=mu.astype(np.float32), T=T.astype(np.float32), gamma=gamma, stats=stats)


def calibrated_openworld_uot(
    x_u: np.ndarray,
    x_l: np.ndarray,
    y_l: np.ndarray,
    num_classes: int,
    num_known: int,
    *,
    eps: float = 0.05,
    tau_kn: float = 0.25,
    tau_nov: float = 0.05,
    eb_m: float = 5.0,
    n_em: int = 8,
    n_sinkhorn: int = 40,
    seed: int = 0,
    use_mirror_prior: bool = False,
    rho_mirror: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Self-Calibrating Open-World Unbalanced OT (Cal-UOT) — robust to non-uniform rho_c!

    Instead of blindly forcing n_U(k) = n_L(k) (which broke under head_heavy rho_c in T3),
    Cal-UOT uses LOO cross-fitted Known prototype margins on D_L to estimate each sample's
    Known posterior probability directly in SOWF space, initializing q_kn from observed
    high-confidence support (softly regularized, NOT hard-locked to rho=0.5).
    """
    from sowf_a6000.eval_suite import run_greedy_kmeans_gpu

    xu = l2_norm(x_u)
    xl = l2_norm(x_l)
    yl = np.asarray(y_l, dtype=np.int64)
    N, D = xu.shape
    K = int(num_known)
    C = int(num_classes)
    n_nov = C - K

    # 1. Known centroids & LOO Empirical-Bayes cosine radii on D_L
    lab_sums = np.zeros((K, D), dtype=np.float64)
    cnt_l = np.zeros(K, dtype=np.int64)
    np.add.at(lab_sums, yl, xl)
    np.add.at(cnt_l, yl, 1)
    cents_k = l2_norm(lab_sums.astype(np.float32))

    # Compute LOO own-class cosine on D_L to calibrate Known membership threshold!
    loo_cos = np.zeros(len(yl), dtype=np.float32)
    for i in range(len(yl)):
        k = yl[i]
        if cnt_l[k] > 1:
            c_loo = lab_sums[k] - xl[i]
            loo_cos[i] = float(np.dot(xl[i], c_loo / max(np.linalg.norm(c_loo), 1e-12)))
        else:
            loo_cos[i] = np.nan
    global_r = float(np.nanmean(loo_cos)) if not np.all(np.isnan(loo_cos)) else 0.5
    global_std = float(np.nanstd(loo_cos)) if not np.all(np.isnan(loo_cos)) else 0.1
    # Class-specific EB smoothed radius
    r_k = np.full(K, global_r, dtype=np.float32)
    for k in range(K):
        m = (yl == k)
        if m.sum() >= 2:
            rk_raw = float(np.nanmean(loo_cos[m]))
            w = (m.sum() - 1.0) / (m.sum() - 1.0 + eb_m)
            r_k[k] = w * rk_raw + (1.0 - w) * global_r

    # Calibrated Known score for D_U: relative to EB class radius
    sim_uk = xu @ cents_k.T
    best_k = sim_uk.argmax(axis=1)
    best_cos = sim_uk[np.arange(N), best_k]
    z_kn = (best_cos - (r_k[best_k] - 1.0 * global_std)) / max(global_std, 0.05)
    p_is_known = 1.0 / (1.0 + np.exp(-np.clip(z_kn, -15.0, 15.0)))

    # Self-estimated Known mass (or Mirror prior if explicitly requested)
    if use_mirror_prior:
        kn_mass = float(np.clip(cnt_l.sum() * ((1.0 - rho_mirror) / rho_mirror) / N, 0.05, 0.95))
        q_kn = kn_mass * ((cnt_l + 0.5) / (cnt_l + 0.5).sum())
    else:
        # Data-driven self-calibrated Known column mass from posterior probabilities (zero rho assumption!)
        est_kn_counts = np.zeros(K, dtype=np.float64)
        np.add.at(est_kn_counts, best_k, p_is_known)
        kn_mass = float(np.clip(est_kn_counts.sum() / N, 0.05, 0.90))
        q_kn = (est_kn_counts + 0.5) / (est_kn_counts.sum() + 0.5 * K) * kn_mass

    # Initialize Novel prototypes on lowest-p_is_known residual samples
    nov_mass = max(1.0 - kn_mass, 0.05)
    n_res = max(n_nov * 2, int(N * max(0.35, 1.0 - 0.85 * kn_mass)))
    res_idx = np.argsort(p_is_known)[:n_res]
    nov_lbl = run_greedy_kmeans_gpu(xu[res_idx], n_nov, seed=seed)
    cents = np.zeros((C, D), dtype=np.float32)
    cents[:K] = cents_k
    for j in range(n_nov):
        m = (nov_lbl == j)
        if m.any():
            cents[K + j] = l2_norm(xu[res_idx[m]].mean(axis=0, keepdims=True))[0]
        else:
            cents[K + j] = xu[res_idx[j % len(res_idx)]]

    q_nov = np.full(n_nov, nov_mass / n_nov, dtype=np.float64)
    q_target = np.concatenate([q_kn, q_nov])
    r_kn = cnt_l / (cnt_l + eb_m)
    tau_col = np.concatenate([tau_kn * np.maximum(r_kn, 0.15), np.full(n_nov, tau_nov)])
    col_exp = tau_col / (tau_col + eps)

    X_t = torch.from_numpy(xu).cuda()
    C_t = torch.from_numpy(cents).cuda()
    log_a = torch.full((N,), -np.log(N), dtype=torch.float64, device="cuda")
    exp_b = torch.from_numpy(col_exp).cuda()
    lab_sums_t = torch.from_numpy(lab_sums.astype(np.float32)).cuda()

    for _ in range(n_em):
        sim = (X_t @ C_t.T).double()
        log_K = sim / eps
        log_b = torch.from_numpy(np.log(np.maximum(q_target, 1e-12))).cuda()
        u = torch.zeros(N, dtype=torch.float64, device="cuda")
        v = torch.zeros(C, dtype=torch.float64, device="cuda")
        for _s in range(n_sinkhorn):
            u = log_a - torch.logsumexp(log_K + v[None, :], dim=1)
            v = exp_b * (log_b - torch.logsumexp(log_K + u[:, None], dim=0))
        P = torch.exp(log_K + u[:, None] + v[None, :])
        P_row = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)

        col_mass = P.sum(dim=0).cpu().numpy()
        # Update BOTH Known (when not mirror-locked) and Novel marginals smoothly in EM!
        if not use_mirror_prior:
            kn_emp = (col_mass[:K] + 0.5 / N)
            kn_emp = kn_emp / max(kn_emp.sum(), 1e-12) * float(np.clip(col_mass[:K].sum(), 0.05, 0.90))
            q_target[:K] = 0.5 * q_target[:K] + 0.5 * kn_emp
        nov_emp = (col_mass[K:] + 0.5 / N)
        nov_emp = nov_emp / max(nov_emp.sum(), 1e-12) * max(1.0 - float(q_target[:K].sum()), 0.05)
        q_target[K:] = 0.5 * q_target[K:] + 0.5 * nov_emp

        P_f = P_row.float()
        new_sums = P_f.T @ X_t
        new_sums[:K] += lab_sums_t
        C_t = torch.nn.functional.normalize(new_sums, dim=-1)

    return P_row.argmax(dim=1).cpu().numpy().astype(np.int64), C_t.cpu().numpy()
