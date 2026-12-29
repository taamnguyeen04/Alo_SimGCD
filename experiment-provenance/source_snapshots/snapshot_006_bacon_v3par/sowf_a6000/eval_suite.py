"""Self-contained GPU clustering + locked 3-seed evaluator for A6000 Kill-Test & 200-ep benchmarks."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from sowf_a6000 import ebward_plugin as ebp
from sowf_a6000.metrics import (
    effective_rank,
    evaluate_predictions,
    knn_eval,
    l2_normalize,
    oracle_nearest_centroid_eval,
)
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, _oas_shrinkage_alpha, l2_norm


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def run_greedy_kmeans_gpu(x: np.ndarray, k: int, seed: int = 0, max_iter: int = 100) -> np.ndarray:
    """Fast GPU spherical k-means++ (L2-normalized cosine) matching our local harness."""
    dev = _device()
    xt = torch.as_tensor(l2_norm(x), dtype=torch.float32, device=dev)
    N, D = xt.shape
    k = min(int(k), N)
    rng = np.random.default_rng(seed)

    # Greedy k-means++ init (2 + log(k) trials per center)
    n_trials = max(2, int(2 + np.log(max(k, 2))))
    centers = torch.empty((k, D), dtype=torch.float32, device=dev)
    first = int(rng.integers(0, N))
    centers[0] = xt[first]
    min_d2 = (2.0 - 2.0 * (xt @ centers[0])).clamp_min(0.0)
    for c in range(1, k):
        probs = min_d2.cpu().numpy().astype(np.float64)
        s = probs.sum()
        if s <= 1e-12:
            pick = int(rng.integers(0, N))
        else:
            probs /= s
            cands = rng.choice(N, size=n_trials, replace=True, p=probs)
            cand_x = xt[torch.as_tensor(cands, dtype=torch.long, device=dev)]
            d2_c = (2.0 - 2.0 * (xt @ cand_x.T)).clamp_min(0.0)  # [N, T]
            new_min = torch.minimum(min_d2.unsqueeze(1), d2_c)
            best_t = int(torch.argmin(new_min.sum(dim=0)).item())
            pick = int(cands[best_t])
        centers[c] = xt[pick]
        d2_new = (2.0 - 2.0 * (xt @ centers[c])).clamp_min(0.0)
        min_d2 = torch.minimum(min_d2, d2_new)

    labels = torch.zeros(N, dtype=torch.long, device=dev)
    for _ in range(max_iter):
        # Chunked argmax for large N (Herbarium-19 ~34k)
        new_labels = torch.empty(N, dtype=torch.long, device=dev)
        for s0 in range(0, N, 8192):
            e0 = min(N, s0 + 8192)
            new_labels[s0:e0] = torch.argmax(xt[s0:e0] @ centers.T, dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        new_c = torch.zeros((k, D), dtype=torch.float32, device=dev)
        new_c.index_add_(0, labels, xt)
        cnt = torch.bincount(labels, minlength=k).float().unsqueeze(1)
        empty = cnt.squeeze(1) < 0.5
        if empty.any():
            ridx = torch.as_tensor(rng.integers(0, N, size=int(empty.sum().item())), dtype=torch.long, device=dev)
            new_c[empty] = xt[ridx]
        centers = torch.nn.functional.normalize(new_c, dim=-1)
    return labels.cpu().numpy().astype(np.int64)


@torch.no_grad()
def run_sskm_gpu(
    x_eval: np.ndarray,
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    num_classes: int,
    num_known: int,
    seed: int = 0,
    max_iter: int = 100,
) -> np.ndarray:
    """Semi-Supervised K-Means on GPU (anchors Known 0..K-1 to D_L, discovers Novel K..C-1)."""
    dev = _device()
    xe = torch.as_tensor(l2_norm(x_eval), dtype=torch.float32, device=dev)
    xl = torch.as_tensor(l2_norm(x_lab), dtype=torch.float32, device=dev)
    yl = torch.as_tensor(y_lab, dtype=torch.long, device=dev)
    Ne, D = xe.shape
    C, K = int(num_classes), int(num_known)
    rng = np.random.default_rng(seed)

    centers = torch.zeros((C, D), dtype=torch.float32, device=dev)
    for k in range(K):
        m = (yl == k)
        if m.any():
            centers[k] = torch.nn.functional.normalize(xl[m].mean(dim=0, keepdim=True), dim=-1)[0]
        else:
            centers[k] = xe[int(rng.integers(0, Ne))]

    # Init novel centers via k-means++ farthest from known centers
    min_d2 = (2.0 - 2.0 * (xe @ centers[:K].T).max(dim=1).values).clamp_min(0.0)
    for c in range(K, C):
        probs = min_d2.cpu().numpy().astype(np.float64)
        s = probs.sum()
        pick = int(rng.choice(Ne, p=probs / s)) if s > 1e-12 else int(rng.integers(0, Ne))
        centers[c] = xe[pick]
        min_d2 = torch.minimum(min_d2, (2.0 - 2.0 * (xe @ centers[c])).clamp_min(0.0))

    labels_e = torch.zeros(Ne, dtype=torch.long, device=dev)
    for _ in range(max_iter):
        new_e = torch.empty(Ne, dtype=torch.long, device=dev)
        for s0 in range(0, Ne, 8192):
            e0 = min(Ne, s0 + 8192)
            new_e[s0:e0] = torch.argmax(xe[s0:e0] @ centers.T, dim=1)
        if torch.equal(new_e, labels_e):
            break
        labels_e = new_e
        new_c = torch.zeros((C, D), dtype=torch.float32, device=dev)
        new_c.index_add_(0, yl, xl)
        new_c.index_add_(0, labels_e, xe)
        cnt = torch.bincount(yl, minlength=C) + torch.bincount(labels_e, minlength=C)
        empty = cnt < 1
        if empty.any():
            ridx = torch.as_tensor(rng.integers(0, Ne, size=int(empty.sum().item())), dtype=torch.long, device=dev)
            new_c[empty] = xe[ridx]
        centers = torch.nn.functional.normalize(new_c, dim=-1)
    return labels_e.cpu().numpy().astype(np.int64)


def fit_hyb50_space(
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    x_du: np.ndarray,
    x_test: np.ndarray,
    eb_m: float = 5.0,
    xl_cov: Optional[np.ndarray] = None,
    yl_cov: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed lambda=0.50 2-Pass Equal-Density Shared-Pool Hybrid PLDA (strictly zero leakage)."""
    dev = _device()
    xl, xu, xt = l2_norm(x_lab), l2_norm(x_du), l2_norm(x_test)
    xlc = l2_norm(xl_cov) if xl_cov is not None else xl
    ylc = np.asarray(yl_cov, dtype=np.int64) if yl_cov is not None else np.asarray(y_lab, dtype=np.int64)
    x_all = np.concatenate([xl, xu], axis=0)
    xa64 = x_all.astype(np.float64)
    mu = xa64.mean(axis=0, keepdims=True)
    st = ((xa64 - mu).T @ (xa64 - mu)) / max(len(xa64) - 1, 1)
    st = 0.5 * (st + st.T)

    # Class-balanced EB Sigma_W on D_L (or held-out D_L^val when provided)
    D = xl.shape[1]
    sw_l = np.zeros((D, D), dtype=np.float64)
    tot_w, n_eff_l = 0.0, 0.0
    for k in np.unique(ylc):
        m = (ylc == k)
        nk = int(m.sum())
        if nk < 2:
            continue
        xk = xlc[m].astype(np.float64)
        dk = xk - xk.mean(axis=0, keepdims=True)
        wk = (nk - 1.0) / ((nk - 1.0) + eb_m)
        sw_l += wk * ((dk.T @ dk) / float(nk - 1))
        tot_w += wk
        n_eff_l += float(nk - 1)
    if tot_w <= 1e-12:
        return xl, xu, xt
    sw_l = 0.5 * (sw_l / tot_w + (sw_l / tot_w).T)

    # Pass-1 PLDA_L
    tr0 = SpectralOpenWorldFilter(mode="wiener", shrinkage="oas", gamma_floor=1.0, wiener_p=0.5, eb_m=eb_m).fit(xlc, ylc, xu)
    z_all = np.concatenate([tr0.transform(xlc), tr0.transform(xu)], axis=0)
    xa_pool64 = np.concatenate([xlc, xu], axis=0).astype(np.float64)
    n_l, n = len(xlc), len(z_all)
    k_eff = min(5, max(1, n - 1))

    zt = torch.as_tensor(z_all, dtype=torch.float32, device=dev)
    val_list, idx_list = [], []
    for s0 in range(0, n, 4096):
        e0 = min(n, s0 + 4096)
        sc = zt[s0:e0] @ zt.T
        sc[torch.arange(e0 - s0, device=dev), torch.arange(s0, e0, device=dev)] = -1e9
        vc, ic = torch.topk(sc, k=k_eff, dim=1)
        val_list.append(vc); idx_list.append(ic)
    val_np = torch.cat(val_list, dim=0).cpu().numpy()
    idx_np = torch.cat(idx_list, dim=0).cpu().numpy()
    nbr_sets = [set(r.tolist()) for r in idx_np]

    s_thresh = float(np.median(val_np[:, -1]))
    deg = np.ones(n, dtype=np.float64)
    for s0 in range(0, n, 4096):
        e0 = min(n, s0 + 4096)
        deg[s0:e0] = ((zt[s0:e0] @ zt.T) >= s_thresh).sum(dim=1).clamp_min(1).cpu().numpy()
    node_w = 1.0 / np.power(deg, 0.75)

    ll_s, ll_d, ll_sim, uu_s, uu_d, uu_sim = [], [], [], [], [], []
    for i in range(n):
        for pos in range(k_eff):
            j = int(idx_np[i, pos])
            if j <= i or (i not in nbr_sets[j]):
                continue
            sc = float(val_np[i, pos])
            if i < n_l and j < n_l:
                ll_s.append(i); ll_d.append(j); ll_sim.append(sc)
            elif i >= n_l and j >= n_l:
                uu_s.append(i); uu_d.append(j); uu_sim.append(sc)

    def _cov(ss, dd, sims):
        if len(ss) == 0:
            return sw_l.copy(), n_eff_l
        ss = np.asarray(ss, dtype=np.int64)
        dd = np.asarray(dd, dtype=np.int64)
        sims = np.asarray(sims, dtype=np.float64)
        if len(ss) > 200:
            keep = np.argsort(sims)[::-1][: max(200, int(len(ss) * 0.70))]
            ss, dd = ss[keep], dd[keep]
        w = 0.5 * (node_w[ss] + node_w[dd])
        wn = w / max(float(w.sum()), 1e-12)
        diff = xa_pool64[ss] - xa_pool64[dd]
        cov = 0.5 * ((diff * wn[:, None]).T @ diff)
        ne = float((w.sum() ** 2) / max(float((w ** 2).sum()), 1e-12))
        return 0.5 * (cov + cov.T), ne

    cov_ll, _ = _cov(ll_s, ll_d, ll_sim)
    cov_uu, n_eff_uu = _cov(uu_s, uu_d, uu_sim)
    tau_loc = float(np.clip(float(np.trace(cov_ll)) / max(float(np.trace(sw_l)), 1e-12), 0.15, 2.0))
    sw_h = 0.5 * sw_l + 0.5 * (cov_uu / tau_loc)
    ne_h = 0.5 * n_eff_l + 0.5 * min(float(len(xu)), n_eff_uu)

    tr_w = float(np.trace(sw_h)) / D
    rho = _oas_shrinkage_alpha(sw_h, n_eff=max(ne_h, 2.0))
    sw_reg = (1.0 - rho) * sw_h + rho * max(tr_w, 1e-8) * np.eye(D, dtype=np.float64)
    ew, vw = np.linalg.eigh(sw_reg)
    ew = np.clip(ew, 1e-7, None)
    w_ih = (vw * (1.0 / np.sqrt(ew))[None, :]) @ vw.T
    m_mat = 0.5 * (w_ih @ st @ w_ih + (w_ih @ st @ w_ih).T)
    gam, u = np.linalg.eigh(m_mat)
    gam = np.clip(gam, 1e-8, None)
    g = np.sqrt(np.clip(1.0 - 1.0 / gam, 0.0, 1.0))
    t_mat = (w_ih @ (u * g[None, :]) @ u.T).astype(np.float32)
    mu32 = mu.astype(np.float32)
    return l2_norm((xl - mu32) @ t_mat), l2_norm((xu - mu32) @ t_mat), l2_norm((xt - mu32) @ t_mat)


def d_sib_ufew(x: np.ndarray, y: np.ndarray, C: int, K: int, counts: np.ndarray) -> float:
    """Mean cosine distance from bottom-1/3 Novel (uFew) centroids to their nearest Known centroid."""
    xn = l2_norm(x)
    kn_c = []
    for k in range(K):
        m = (y == k)
        if m.any():
            v = xn[m].mean(axis=0)
            kn_c.append(v / max(float(np.linalg.norm(v)), 1e-12))
    if not kn_c:
        return float("nan")
    kn_mat = np.stack(kn_c, axis=0)
    nov_ids = np.arange(K, C)
    order = nov_ids[np.argsort(-counts[nov_ids], kind="stable")]
    ufew_ids = order[(2 * len(order)) // 3 :]
    dists = []
    for u in ufew_ids:
        m = (y == u)
        if m.any():
            v = xn[m].mean(axis=0)
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            dists.append(float(1.0 - np.max(kn_mat @ v)))
    return float(np.mean(dists)) if dists else float("nan")


def eval_locked_3seed(
    xl: np.ndarray,
    yl: np.ndarray,
    xu: np.ndarray,
    yu: np.ndarray,
    xt: np.ndarray,
    yt: np.ndarray,
    C: int,
    K: int,
    logits_du: Optional[np.ndarray] = None,
    logits_test: Optional[np.ndarray] = None,
    seeds: Tuple[int, ...] = (0, 1, 2),
    include_hyb50: bool = True,
    xl_cov: Optional[np.ndarray] = None,
    yl_cov: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Unified locked 3-seed evaluator (Held-Out Test primary + D_U secondary)."""
    xl, xu, xt = l2_norm(xl), l2_norm(xu), l2_norm(xt)
    xlc = l2_norm(xl_cov) if xl_cov is not None else xl
    ylc = np.asarray(yl_cov, dtype=np.int64) if yl_cov is not None else np.asarray(yl, dtype=np.int64)
    counts = np.bincount(np.concatenate([yl, yu]), minlength=C)

    out: Dict[str, float] = {}
    if logits_test is not None and logits_du is not None:
        ht = evaluate_predictions(yt, logits_test.argmax(axis=1), C, K, counts)
        hu = evaluate_predictions(yu, logits_du.argmax(axis=1), C, K, counts)
        out["head_te_mac"] = round(ht["macro_all"], 2)
        out["head_te_old"] = round(ht["macro_old"], 2)
        out["head_te_new"] = round(ht["macro_new"], 2)
        out["head_du_mic"] = round(hu["micro_all"], 2)
        out["head_du_mac"] = round(hu["macro_all"], 2)

    out["raw_te_orc"] = round(oracle_nearest_centroid_eval(xt, yt, C, K, counts)["orc_nc_macro_all"], 2)
    out["raw_te_10nn"] = round(knn_eval(xt, yt, C, K, k=10, class_counts=counts)["knn10_macro_all"], 2)
    out["raw_te_er"] = round(effective_rank(xt), 1)
    out["raw_te_dsib"] = round(d_sib_ufew(xt, yt, C, K, counts), 4)

    tr_p = SpectralOpenWorldFilter(mode="wiener", shrinkage="oas", gamma_floor=1.0, wiener_p=0.5).fit(xlc, ylc, xu)
    spaces = {
        "raw": (xl, xu, xt),
        "plda": (tr_p.transform(xl), tr_p.transform(xu), tr_p.transform(xt)),
    }
    if include_hyb50:
        spaces["hyb50"] = fit_hyb50_space(xl, yl, xu, xt, xl_cov=xlc, yl_cov=ylc)

    for tag, (xls, xus, xts) in spaces.items():
        te_km, te_cw, te_ew = [], [], []
        du_km, du_cw, du_ew = [], [], []
        kf_te = min(len(xts), 2 * C)
        kf_du = min(len(xus), 2 * C)
        for s in seeds:
            te_km.append(evaluate_predictions(yt, run_greedy_kmeans_gpu(xts, C, seed=s), C, K, counts))
            f_te = run_greedy_kmeans_gpu(xts, kf_te, seed=s)
            te_cw.append(evaluate_predictions(yt, ebp.eb_ward_merge(xts, C, xl=xls, yl=yl, fine_labels=f_te, mode="cap_ward")["pred"], C, K, counts))
            te_ew.append(evaluate_predictions(yt, ebp.eb_ward_merge(xts, C, xl=xls, yl=yl, fine_labels=f_te, mode="eb_ward", kappa=1.5)["pred"], C, K, counts))

            du_km.append(evaluate_predictions(yu, run_greedy_kmeans_gpu(xus, C, seed=s), C, K, counts))
            f_du = run_greedy_kmeans_gpu(xus, kf_du, seed=s)
            du_cw.append(evaluate_predictions(yu, ebp.eb_ward_merge(xus, C, xl=xls, yl=yl, fine_labels=f_du, mode="cap_ward")["pred"], C, K, counts))
            du_ew.append(evaluate_predictions(yu, ebp.eb_ward_merge(xus, C, xl=xls, yl=yl, fine_labels=f_du, mode="eb_ward", kappa=1.5)["pred"], C, K, counts))

        out[f"{tag}_te_km"] = round(float(np.mean([m["macro_all"] for m in te_km])), 2)
        out[f"{tag}_te_km_std"] = round(float(np.std([m["macro_all"] for m in te_km])), 2)
        out[f"{tag}_te_km_new"] = round(float(np.mean([m["macro_new"] for m in te_km])), 2)
        out[f"{tag}_te_km_ufew"] = round(float(np.mean([m.get("u_few", float("nan")) for m in te_km])), 2)
        out[f"{tag}_te_cw"] = round(float(np.mean([m["macro_all"] for m in te_cw])), 2)
        out[f"{tag}_te_cw_std"] = round(float(np.std([m["macro_all"] for m in te_cw])), 2)
        out[f"{tag}_te_cw_new"] = round(float(np.mean([m["macro_new"] for m in te_cw])), 2)
        out[f"{tag}_te_cw_ufew"] = round(float(np.mean([m.get("u_few", float("nan")) for m in te_cw])), 2)
        out[f"{tag}_te_ew"] = round(float(np.mean([m["macro_all"] for m in te_ew])), 2)
        out[f"{tag}_du_km_mac"] = round(float(np.mean([m["macro_all"] for m in du_km])), 2)
        out[f"{tag}_du_cw_mac"] = round(float(np.mean([m["macro_all"] for m in du_cw])), 2)
        out[f"{tag}_du_cw_mic"] = round(float(np.mean([m["micro_all"] for m in du_cw])), 2)
        out[f"{tag}_du_ew_mac"] = round(float(np.mean([m["macro_all"] for m in du_ew])), 2)
        out[f"{tag}_du_ew_mic"] = round(float(np.mean([m["micro_all"] for m in du_ew])), 2)

    return out
