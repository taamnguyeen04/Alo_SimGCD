"""Independent, unit-tested GCD evaluation & representation geometry harness."""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def hungarian_match(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    """Standard GCD Hungarian matching maximizing total correct assignments.

    Returns:
        mapped_pred: array of shape [N] with predicted cluster IDs mapped into true-label namespace
                     (unmatched clusters map to -1).
        pred_to_true: dict mapping original cluster ID -> matched true class ID.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    assert y_true.shape == y_pred.shape and y_true.ndim == 1
    assert (y_true >= 0).all()

    uniq_pred, pred_inv = np.unique(y_pred, return_inverse=True)
    uniq_true, true_inv = np.unique(y_true, return_inverse=True)
    D = max(len(uniq_pred), len(uniq_true))
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (pred_inv, true_inv), 1)
    row_ind, col_ind = linear_sum_assignment(w.max() - w)

    pred_to_true: Dict[int, int] = {}
    for r, c in zip(row_ind, col_ind):
        if r < len(uniq_pred) and c < len(uniq_true):
            pred_to_true[int(uniq_pred[r])] = int(uniq_true[c])
    mapped = np.array([pred_to_true.get(int(p), -1) for p in y_pred], dtype=np.int64)
    return mapped, pred_to_true


def make_mmf_tiers(class_counts: np.ndarray, num_known: int) -> Dict[str, np.ndarray]:
    """Split Known [0..K-1] and Novel [K..C-1] into Head/Med/Few (top 1/3, mid 1/3, bot 1/3 by train count)."""
    counts = np.asarray(class_counts, dtype=np.int64)
    C = len(counts)
    tiers = {}
    for prefix, sl in (("k", np.arange(0, num_known)), ("u", np.arange(num_known, C))):
        order = sl[np.argsort(-counts[sl], kind="stable")]
        n = len(order)
        t1 = n // 3
        t2 = (2 * n) // 3
        tiers[f"{prefix}_head"] = order[:t1]
        tiers[f"{prefix}_med"] = order[t1:t2]
        tiers[f"{prefix}_few"] = order[t2:]
    return tiers


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    num_known: int,
    class_counts: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute complete Micro, Macro, MMF-tier, Extinction, Swallow, and Expulsion metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    mapped, _ = hungarian_match(y_true, y_pred)

    known_mask = y_true < num_known
    novel_mask = ~known_mask
    correct = (mapped == y_true)

    micro_all = 100.0 * float(correct.mean())
    micro_old = 100.0 * float(correct[known_mask].mean()) if known_mask.any() else float("nan")
    micro_new = 100.0 * float(correct[novel_mask].mean()) if novel_mask.any() else float("nan")

    # Per-class recall
    pca = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        m = (y_true == c)
        if m.any():
            pca[c] = 100.0 * float(correct[m].mean())

    macro_all = float(np.nanmean(pca))
    macro_old = float(np.nanmean(pca[:num_known]))
    macro_new = float(np.nanmean(pca[num_known:]))

    # Directional confusion between Known and Novel namespaces (after Hungarian match)
    swallow_nov_to_kn = (
        100.0 * float(((mapped >= 0) & (mapped < num_known))[novel_mask].mean())
        if novel_mask.any() else float("nan")
    )
    expel_kn_to_nov = (
        100.0 * float((mapped >= num_known)[known_mask].mean())
        if known_mask.any() else float("nan")
    )

    present = ~np.isnan(pca)
    extinct_20 = 100.0 * float((pca[present] < 20.0).mean())
    extinct_05 = 100.0 * float((pca[present] < 5.0).mean())
    extinct_new_20 = 100.0 * float((pca[num_known:][~np.isnan(pca[num_known:])] < 20.0).mean())

    out = {
        "micro_all": micro_all,
        "micro_old": micro_old,
        "micro_new": micro_new,
        "macro_all": macro_all,
        "macro_old": macro_old,
        "macro_new": macro_new,
        "swallow_nov2kn": swallow_nov_to_kn,
        "expel_kn2nov": expel_kn_to_nov,
        "extinct20_pct": extinct_20,
        "extinct05_pct": extinct_05,
        "extinct20_new_pct": extinct_new_20,
        "n_used_clusters": int(len(np.unique(y_pred))),
    }
    if class_counts is not None:
        tiers = make_mmf_tiers(class_counts, num_known)
        for k, idxs in tiers.items():
            out[k] = float(np.nanmean(pca[idxs])) if len(idxs) > 0 else float("nan")
    return out


def effective_rank(x: np.ndarray) -> float:
    """Roy-Vetterli effective rank of feature matrix X (centered & L2-normalized)."""
    xn = l2_normalize(x)
    xc = xn - xn.mean(axis=0, keepdims=True)
    # Use covariance eigenvalues for speed when N >> D
    cov = (xc.T @ xc).astype(np.float64) / max(len(xc), 1)
    eig = np.linalg.eigvalsh(cov)
    eig = np.maximum(eig, 0.0)
    s = np.sqrt(eig)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def knn_eval(
    x: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    num_known: int,
    k: int = 10,
    class_counts: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Leave-one-out k-NN majority vote accuracy (Micro & Macro & MMF)."""
    xn = l2_normalize(x)
    y = np.asarray(y, dtype=np.int64)
    N = len(y)
    # Chunked cosine matmul for memory safety
    preds = np.empty(N, dtype=np.int64)
    bs = 1024
    for s in range(0, N, bs):
        e = min(N, s + bs)
        sim = xn[s:e] @ xn.T
        for i in range(e - s):
            sim[i, s + i] = -2.0
        topk = np.argpartition(-sim, kth=k, axis=1)[:, :k]
        nb_y = y[topk]
        for i in range(e - s):
            vals, cnts = np.unique(nb_y[i], return_counts=True)
            preds[s + i] = vals[np.argmax(cnts)]
    # Direct accuracy (not Hungarian — labels are in true space)
    corr = (preds == y)
    kn = y < num_known
    nv = ~kn
    pca = np.array([100.0 * corr[y == c].mean() if (y == c).any() else np.nan for c in range(num_classes)])
    out = {
        f"knn{k}_micro_all": 100.0 * float(corr.mean()),
        f"knn{k}_micro_old": 100.0 * float(corr[kn].mean()),
        f"knn{k}_micro_new": 100.0 * float(corr[nv].mean()),
        f"knn{k}_macro_all": float(np.nanmean(pca)),
        f"knn{k}_macro_old": float(np.nanmean(pca[:num_known])),
        f"knn{k}_macro_new": float(np.nanmean(pca[num_known:])),
    }
    if class_counts is not None:
        tiers = make_mmf_tiers(class_counts, num_known)
        for tk, idxs in tiers.items():
            out[f"knn{k}_{tk}"] = float(np.nanmean(pca[idxs]))
    return out


def oracle_nearest_centroid_eval(
    x: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    num_known: int,
    class_counts: Optional[np.ndarray] = None,
    x_ref: Optional[np.ndarray] = None,
    y_ref: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Oracle nearest class-centroid (cosine prototype) upper bound + geometric diagnostics.

    If x_ref/y_ref is None, uses LOO centroid (removing sample i from its own class sum)
    so single-sample classes aren't trivially 100% self-matched.
    """
    xn = l2_normalize(x)
    y = np.asarray(y, dtype=np.int64)
    if x_ref is not None and y_ref is not None:
        xr = l2_normalize(x_ref)
        yr = np.asarray(y_ref, dtype=np.int64)
        cents = np.zeros((num_classes, xn.shape[1]), dtype=np.float32)
        valid = np.zeros(num_classes, dtype=bool)
        for c in range(num_classes):
            m = (yr == c)
            if m.any():
                cents[c] = xr[m].mean(axis=0)
                valid[c] = True
        cents = l2_normalize(cents)
        sims = xn @ cents.T
        sims[:, ~valid] = -2.0
        preds = np.argmax(sims, axis=1)
    else:
        # Leave-one-out class sum on x itself
        sums = np.zeros((num_classes, xn.shape[1]), dtype=np.float64)
        cnts = np.zeros(num_classes, dtype=np.int64)
        np.add.at(sums, y, xn)
        np.add.at(cnts, y, 1)
        cents = l2_normalize(sums.astype(np.float32))
        sims = xn @ cents.T
        # Exact LOO for own class c = y[i]
        for i in range(len(y)):
            c = y[i]
            if cnts[c] > 1:
                loo_c = sums[c] - xn[i]
                nrm = np.linalg.norm(loo_c)
                if nrm > 1e-12:
                    sims[i, c] = float(np.dot(xn[i], loo_c / nrm))
            else:
                sims[i, c] = -2.0
        preds = np.argmax(sims, axis=1)

    corr = (preds == y)
    kn = y < num_known
    nv = ~kn
    pca = np.array([100.0 * corr[y == c].mean() if (y == c).any() else np.nan for c in range(num_classes)])
    swallow = 100.0 * float((preds[nv] < num_known).mean()) if nv.any() else float("nan")
    expel = 100.0 * float((preds[kn] >= num_known).mean()) if kn.any() else float("nan")

    # Intra-class cohesion (cosine to class centroid)
    coh = np.full(num_classes, np.nan)
    for c in range(num_classes):
        m = (y == c)
        if m.sum() >= 2:
            mc = l2_normalize(xn[m].mean(axis=0, keepdims=True))[0]
            coh[c] = float((xn[m] @ mc).mean())

    out = {
        "orc_nc_micro_all": 100.0 * float(corr.mean()),
        "orc_nc_micro_old": 100.0 * float(corr[kn].mean()),
        "orc_nc_micro_new": 100.0 * float(corr[nv].mean()),
        "orc_nc_macro_all": float(np.nanmean(pca)),
        "orc_nc_macro_old": float(np.nanmean(pca[:num_known])),
        "orc_nc_macro_new": float(np.nanmean(pca[num_known:])),
        "orc_nc_swallow": swallow,
        "orc_nc_expel": expel,
        "cohesion_old": float(np.nanmean(coh[:num_known])),
        "cohesion_new": float(np.nanmean(coh[num_known:])),
    }
    if class_counts is not None:
        tiers = make_mmf_tiers(class_counts, num_known)
        for tk, idxs in tiers.items():
            out[f"orc_nc_{tk}"] = float(np.nanmean(pca[idxs]))
    return out


def known_novel_ood_auroc(
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    num_known: int,
) -> Dict[str, float]:
    """Measure how separable Unlabeled Known vs Unlabeled Novel are using ONLY D_L Known prototypes."""
    xe = l2_normalize(x_eval)
    xl = l2_normalize(x_lab)
    yl = np.asarray(y_lab, dtype=np.int64)
    ye = np.asarray(y_eval, dtype=np.int64)
    is_known = (ye < num_known).astype(np.int32)

    # Known class prototypes from D_L
    cents = np.zeros((num_known, xe.shape[1]), dtype=np.float32)
    valid = np.zeros(num_known, dtype=bool)
    radii = np.zeros(num_known, dtype=np.float32)
    counts_l = np.zeros(num_known, dtype=np.int64)
    for k in range(num_known):
        m = (yl == k)
        counts_l[k] = int(m.sum())
        if m.any():
            c = l2_normalize(xl[m].mean(axis=0, keepdims=True))[0]
            cents[k] = c
            valid[k] = True
            radii[k] = float((xl[m] @ c).mean()) if m.sum() >= 2 else np.nan
    global_r = float(np.nanmean(radii[valid]))
    # Empirical-Bayes (IMDb) smoothed class radius
    m_prior = 5.0
    r_eb = np.where(
        np.isnan(radii),
        global_r,
        (counts_l / (counts_l + m_prior)) * np.nan_to_num(radii, nan=global_r)
        + (m_prior / (counts_l + m_prior)) * global_r,
    )

    sim_c = xe @ cents.T
    sim_c[:, ~valid] = -2.0
    max_cos = sim_c.max(axis=1)
    best_k = sim_c.argmax(axis=1)
    # Margin against smoothed class mean cosine
    rel_cos = max_cos - r_eb[best_k]
    # 1-NN to D_L
    sim_l = xe @ xl.T
    nn1_l = sim_l.max(axis=1)

    return {
        "ood_auroc_maxcos": 100.0 * float(roc_auc_score(is_known, max_cos)),
        "ood_auroc_relcos_eb": 100.0 * float(roc_auc_score(is_known, rel_cos)),
        "ood_auroc_1nn_dl": 100.0 * float(roc_auc_score(is_known, nn1_l)),
        "known_maxcos_mean": float(max_cos[is_known == 1].mean()),
        "novel_maxcos_mean": float(max_cos[is_known == 0].mean()),
    }
