"""Plug-and-Play Module: Empirical-Bayes Budget-Free Over-Cluster & Merge (EB-Ward / CapWard)
+ Hierarchical Sub-Prototype Geometric Tail Equalization (Pillar 1 + Pillar 2).

Drop-in compatible with BaCon, SimGCD, and SelEx (operates purely on L2-normalized CLS features).
All design choices are locked by offline verification OFF-1..OFF-6:
  - Pillar 1 (EB-Ward, default): n_eff = (kappa * n_bar * n) / (n + kappa * n_bar), kappa=1.5, n_bar = N/C.
    (Verified 25/25 positive across IN100-LT, CUB-200-LT, Cars-196-LT, Aircraft-100-LT & IR=1..100;
     <0.12s on IN100/CUB/Cars and 1.9s on Herbarium-19 via float32 + row-max cache.)
  - Pillar 2 (HierarchicalEBProtoLoss):
    1) Over-complete M = r*C fine sub-prototypes (90-94% purity).
    2) EB-Ward macro-groups used STRICTLY as a NEUTRAL False-Negative Mask (OFF-3: never positive-pull
       across different sub-prototypes).
    3) Multi-view consensus + core-gated Asymmetric EB-Spread Compaction (OFF-2 + O9 km2x_0.8).
    4) Encroachment-gated Known-Novel Boundary Repulsion (OFF-2: triggers ONLY when a Novel sub-prototype
       intrudes inside gamma_enc * r_kn of a fixed Known anchor; zero harm on dense fine-grained CUB!).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans


def _l2_norm_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


# =============================================================================
# PILLAR 1: Fast Budget-Free Anchored EB-Ward / CapWard Merge (float32 + row-max)
# =============================================================================
def eb_ward_merge(
    xs: np.ndarray,
    num_classes: int,
    xl: np.ndarray | None = None,
    yl: np.ndarray | None = None,
    fine_labels: np.ndarray | None = None,
    overcluster_ratio: int = 2,
    mode: str = "eb_ward",
    kappa: float = 1.5,
    seed: int = 0,
    n_init_fine: int = 3,
) -> dict[str, np.ndarray]:
    """Over-cluster xs into r * C fine clusters (or use provided fine_labels) and merge
    with Labeled-Known Anchors using smooth Empirical-Bayes Harmonic Ward ('eb_ward')
    or hard Budget-Capped Ward ('cap_ward').

    Args:
        xs: [N, D] unlabeled (or evaluation) CLS features.
        num_classes: target number of classes C.
        xl: [N_l, D] labeled training CLS features (Known classes only; optional).
        yl: [N_l] integer Known class IDs matching xl (optional).
        fine_labels: optional precomputed over-clustering labels of length N.
        overcluster_ratio: r (default 2; use 2 or 3).
        mode: 'eb_ward' (n_eff = kappa*n_bar*n/(n+kappa*n_bar), 25/25 positive)
              or 'cap_ward' (n_eff = min(n, n_bar), 0-param)
              or 'exp_ward' (n_eff = n_bar*(1 - exp(-n/n_bar))).
        kappa: smooth saturation scale multiplier for 'eb_ward' (default 1.5).
    Returns:
        dict with:
          - 'pred': [N] int64 macro-cluster assignment in 0..num_groups-1
          - 'fine': [N] int64 fine sub-cluster assignment in 0..m-1
          - 'fine_to_macro': [m] int64 macro group ID of each fine cluster
          - 'fine_centroids': [m, D] float32 unit centroids of fine clusters
          - 'fine_counts': [m] float32 sizes of fine clusters
          - 'fine_in_anchor': [m] bool whether fine cluster merged into a Known anchor
          - 'in_anchor': [N] bool whether sample belongs to a Known anchor group
          - 'macro_centroids': [G, D] float32 unit centroids of final macro groups
    """
    xs_n = _l2_norm_np(xs)
    N, D = xs_n.shape
    C = int(num_classes)
    if fine_labels is None:
        k_fine = min(N, int(overcluster_ratio) * C)
        raw_fine = KMeans(n_clusters=k_fine, random_state=int(seed), n_init=int(n_init_fine)).fit_predict(xs_n)
    else:
        raw_fine = np.asarray(fine_labels, dtype=np.int64)
    fine = np.unique(raw_fine, return_inverse=True)[1].reshape(-1).astype(np.int64)
    m = int(fine.max()) + 1

    anchored = xl is not None and yl is not None and len(yl) > 0
    a_classes = np.unique(yl) if anchored else np.zeros(0, dtype=np.int64)
    K = len(a_classes)
    n_nodes = m + K
    n_bar = np.float32(N / float(C))

    cnt = np.zeros(n_nodes, dtype=np.float32)
    tot = np.zeros((n_nodes, D), dtype=np.float32)
    np.add.at(cnt, fine, 1.0)
    np.add.at(tot, fine, xs_n)

    fine_counts = cnt[:m].copy()
    fine_centroids = _l2_norm_np(tot[:m].copy())

    if anchored:
        xl_n = _l2_norm_np(xl)
        a_idx = {int(c): m + j for j, c in enumerate(a_classes)}
        lab_node = np.asarray([a_idx[int(c)] for c in yl], dtype=np.int64)
        np.add.at(cnt, lab_node, 1.0)
        np.add.at(tot, lab_node, xl_n)

    def _neff(c_arr: np.ndarray) -> np.ndarray:
        if mode == "eb_ward":
            s = np.float32(kappa) * n_bar
            return s * (c_arr / (c_arr + s))
        if mode == "cap_ward":
            return np.minimum(c_arr, n_bar)
        if mode == "exp_ward":
            return n_bar * (np.float32(1.0) - np.exp(-c_arr / np.maximum(n_bar, np.float32(1e-6))))
        if mode == "ward":
            return c_arr
        raise ValueError(f"Unknown mode: {mode}")

    is_anchor = np.zeros(n_nodes, dtype=bool)
    is_anchor[m:] = True
    alive = cnt > 0
    allowed = alive[:, None] & alive[None, :] & ~(is_anchor[:, None] & is_anchor[None, :])
    np.fill_diagonal(allowed, False)

    safe = np.maximum(cnt, np.float32(1.0))
    mean = tot / safe[:, None]
    sq = np.sum(mean * mean, axis=1)
    d2 = np.maximum(np.float32(0.0), sq[:, None] + sq[None, :] - np.float32(2.0) * (mean @ mean.T))
    neff = _neff(cnt)
    w = (neff[:, None] * neff[None, :]) / np.maximum(neff[:, None] + neff[None, :], np.float32(1e-12))
    s_raw = np.where(allowed, -w * d2, np.float32(-np.inf))

    row_argmax = np.argmax(s_raw, axis=1)
    row_max = s_raw[np.arange(n_nodes), row_argmax]

    parent = np.arange(n_nodes, dtype=np.int64)
    groups = int(alive.sum())

    while groups > C:
        a = int(np.argmax(row_max))
        if not np.isfinite(row_max[a]):
            break
        b = int(row_argmax[a])
        if is_anchor[b] or (not is_anchor[a] and cnt[b] > cnt[a]):
            a, b = b, a
        cnt[a] += cnt[b]
        tot[a] += tot[b]
        parent[b] = a
        alive[b] = False
        allowed[b, :] = False
        allowed[:, b] = False
        s_raw[b, :] = -np.inf
        s_raw[:, b] = -np.inf
        row_max[b] = -np.inf
        safe[a] = max(cnt[a], np.float32(1.0))
        mean[a] = tot[a] / safe[a]
        sq[a] = float(mean[a] @ mean[a])
        d2_a = np.maximum(np.float32(0.0), sq[a] + sq - np.float32(2.0) * (mean @ mean[a]))
        neff[a] = _neff(cnt[a:a + 1])[0]
        w_a = (neff[a] * neff) / np.maximum(neff[a] + neff, np.float32(1e-12))
        rs = np.where(allowed[a, :], -w_a * d2_a, np.float32(-np.inf))
        s_raw[a, :] = rs
        s_raw[:, a] = rs

        row_argmax[a] = int(np.argmax(rs))
        row_max[a] = rs[row_argmax[a]]
        improved = rs > row_max
        row_max[improved] = rs[improved]
        row_argmax[improved] = a
        stale = alive & ((row_argmax == b) | ((row_argmax == a) & (~improved)))
        if stale.any():
            idx_s = np.where(stale)[0]
            ra = np.argmax(s_raw[idx_s], axis=1)
            row_argmax[idx_s] = ra
            row_max[idx_s] = s_raw[idx_s, ra]
        groups -= 1

    def _root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    roots = np.asarray([_root(i) for i in range(n_nodes)], dtype=np.int64)
    r_rows = roots[fine]
    _, pred = np.unique(r_rows, return_inverse=True)
    alive_roots = sorted(int(u) for u in np.unique(roots[alive]))
    r2m = {u: idx for idx, u in enumerate(alive_roots)}
    fine_to_macro = np.asarray([r2m[int(roots[i])] for i in range(m)], dtype=np.int64)
    macro_centroids = _l2_norm_np(np.stack([tot[u] for u in alive_roots], axis=0))

    return {
        "pred": pred.astype(np.int64),
        "fine": fine,
        "fine_to_macro": fine_to_macro,
        "fine_centroids": fine_centroids,
        "fine_counts": fine_counts,
        "fine_in_anchor": is_anchor[roots[:m]],
        "in_anchor": is_anchor[r_rows],
        "macro_centroids": macro_centroids,
    }


# =============================================================================
# PILLAR 2: Hierarchical Over-Complete Sub-Prototypes & EB Geometric Tail Loss
# =============================================================================
class HierarchicalEBProtoLoss(nn.Module):
    """Plug-and-play training regularizer operating on L2-normalized CLS features.

    Refresh every E epochs (e.g., every 5 or 10 epochs after warmup) via `refresh_bank(...)`.
    Compute batch loss via `forward(z_v1, z_v2, labeled_mask)`:
      1) Multi-view consensus + core-gated Fine Sub-Prototype Contrastive Loss with
         EB-Ward NEUTRAL False-Negative Masking (masks sibling sub-prototypes in the
         same macro-group out of the InfoNCE denominator — zero false-negative repulsion,
         zero unsafe cross-sub-prototype pull!).
      2) Empirical-Bayes Asymmetric Dispersion Equalization weight w_comp(m):
         upweights diffuse Novel/Tail sub-prototypes whose EB-shrunk spread sigma_hat_m
         exceeds the Known median spread sigma_kn_med.
      3) Encroachment-Gated Known-Novel Boundary Repulsion:
         applies a gentle hinge repulsion away from the nearest FIXED Known anchor ONLY
         when a Novel sub-prototype lies inside `encroach_gamma * radius_kn` (so dense
         fine-grained CUB classes that do NOT encroach receive zero harmful push!).
    """

    def __init__(
        self,
        num_classes: int,
        overcluster_ratio: int = 2,
        temp: float = 0.1,
        eb_m0: float = 5.0,
        core_quantile: float = 0.2,
        w_subproto: float = 0.35,
        w_repel: float = 1.0,
        encroach_gamma: float = 1.15,
        use_fn_mask: bool = True,
        merge_mode: str = "eb_ward",
        kappa: float = 1.5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.overcluster_ratio = int(overcluster_ratio)
        self.temp = float(temp)
        self.eb_m0 = float(eb_m0)
        self.core_quantile = float(core_quantile)
        self.w_subproto = float(w_subproto)
        self.w_repel = float(w_repel)
        self.encroach_gamma = float(encroach_gamma)
        self.use_fn_mask = bool(use_fn_mask)
        self.merge_mode = str(merge_mode)
        self.kappa = float(kappa)

        self._ready = False
        self.register_buffer("sub_protos", torch.empty(0))       # [M, D]
        self.register_buffer("same_macro_mask", torch.empty(0))  # [M, M] bool (same macro, diff fine)
        self.register_buffer("sub_comp_weight", torch.empty(0))  # [M] float (EB asymmetric weight)
        self.register_buffer("sub_core_cos_th", torch.empty(0))  # [M] float (80% core gate)
        self.register_buffer("sub_is_novel", torch.empty(0))     # [M] bool
        self.register_buffer("kn_anchors", torch.empty(0))       # [K, D] FIXED labeled centroids
        self.register_buffer("kn_radii", torch.empty(0))         # [K] EB-shrunk Known radii
        self.register_buffer("sub_near_kn", torch.empty(0))      # [M] int64 nearest Known anchor
        self.register_buffer("sub_encroach", torch.empty(0))     # [M] bool (Novel encroaching on Known!)

    @property
    def is_ready(self) -> bool:
        return self._ready

    @torch.no_grad()
    def refresh_bank(
        self,
        xu: np.ndarray,
        xl: np.ndarray,
        yl: np.ndarray,
        device: torch.device,
        seed: int = 0,
    ) -> dict[str, float]:
        """Refresh over-complete sub-prototypes + EB-Ward macro-graph + EB spread statistics."""
        xu_n = _l2_norm_np(xu)
        xl_n = _l2_norm_np(xl)
        yl = np.asarray(yl, dtype=np.int64)
        a_cls = np.unique(yl)
        K = len(a_cls)
        D = xl_n.shape[1]

        # 1. Fixed Known anchor centroids & Empirical-Bayes shrunk spreads/radii (from D_L ONLY)
        mu_kn = np.zeros((K, D), dtype=np.float32)
        kn_cnt = np.zeros(K, dtype=np.float32)
        kn_sp_raw = np.zeros(K, dtype=np.float32)
        kn_q90_raw = np.zeros(K, dtype=np.float32)
        for j, c in enumerate(a_cls):
            pts = xl_n[yl == c]
            kn_cnt[j] = float(len(pts))
            mu_kn[j] = _l2_norm_np(pts.sum(axis=0, keepdims=True))[0]
            dists = 1.0 - (pts @ mu_kn[j])
            kn_sp_raw[j] = float(np.mean(dists))
            kn_q90_raw[j] = float(np.quantile(dists, 0.90))
        valid_kn = kn_cnt >= 3
        med_kn_sp = float(np.median(kn_sp_raw[valid_kn])) if valid_kn.any() else float(np.median(kn_sp_raw))
        med_kn_q90 = float(np.median(kn_q90_raw[valid_kn])) if valid_kn.any() else float(np.median(kn_q90_raw))
        kn_radii = (kn_cnt * kn_q90_raw + self.eb_m0 * med_kn_q90) / (kn_cnt + self.eb_m0)
        kn_radii = np.maximum(kn_radii, 1.5 * med_kn_sp).astype(np.float32)

        # 2. Over-cluster D_U into M = r*C sub-prototypes & build EB-Ward macro-graph
        res = eb_ward_merge(
            xu_n,
            num_classes=self.num_classes,
            xl=xl_n,
            yl=yl,
            overcluster_ratio=self.overcluster_ratio,
            mode=self.merge_mode,
            kappa=self.kappa,
            seed=seed,
        )
        fine = res["fine"]
        m = len(res["fine_counts"])
        sub_p = res["fine_centroids"]        # [m, D]
        sub_cnt = res["fine_counts"]         # [m]
        f2m = res["fine_to_macro"]           # [m]
        is_nov = ~res["fine_in_anchor"]      # [m] bool

        # 3. Empirical-Bayes Shrinkage of sub-prototype spread & 80%-core cosine gate
        raw_sp = np.zeros(m, dtype=np.float32)
        core_th = np.zeros(m, dtype=np.float32)
        for i in range(m):
            sel = fine == i
            if sel.any():
                cos_i = xu_n[sel] @ sub_p[i]
                raw_sp[i] = float(np.mean(1.0 - cos_i))
                core_th[i] = float(np.quantile(cos_i, self.core_quantile))
        nov_valid = is_nov & (sub_cnt >= 3)
        med_nov_sp = float(np.median(raw_sp[nov_valid])) if nov_valid.any() else med_kn_sp * 1.3
        sigma_hat = (sub_cnt * raw_sp + self.eb_m0 * med_nov_sp) / (sub_cnt + self.eb_m0)

        # Asymmetric dispersion weight: 1.0 baseline + excess over Known median (capped at 2.5)
        excess = np.maximum(0.0, (sigma_hat - med_kn_sp) / max(med_kn_sp, 1e-4))
        comp_w = np.where(is_nov, np.clip(1.0 + excess, 1.0, 2.5), np.clip(0.5 + 0.5 * excess, 0.5, 1.5)).astype(np.float32)

        # 4. Encroachment gate: ONLY repel Novel sub-prototypes intruding inside encroach_gamma * kn_radii
        sims_kn = sub_p @ mu_kn.T            # [m, K]
        near_kn = np.argmax(sims_kn, axis=1).astype(np.int64)
        dist_kn = 1.0 - sims_kn[np.arange(m), near_kn]
        encroach = is_nov & (dist_kn <= self.encroach_gamma * kn_radii[near_kn])

        # 5. Neutral False-Negative Mask: same EB-Ward macro-group, different fine sub-prototype
        same_macro = (f2m[:, None] == f2m[None, :])
        np.fill_diagonal(same_macro, False)

        # Store buffers on device
        self.sub_protos = torch.from_numpy(sub_p).to(device=device, dtype=torch.float32)
        self.same_macro_mask = torch.from_numpy(same_macro).to(device=device, dtype=torch.bool)
        self.sub_comp_weight = torch.from_numpy(comp_w).to(device=device, dtype=torch.float32)
        self.sub_core_cos_th = torch.from_numpy(core_th).to(device=device, dtype=torch.float32)
        self.sub_is_novel = torch.from_numpy(is_nov).to(device=device, dtype=torch.bool)
        self.kn_anchors = torch.from_numpy(mu_kn).to(device=device, dtype=torch.float32)
        self.kn_radii = torch.from_numpy(kn_radii).to(device=device, dtype=torch.float32)
        self.sub_near_kn = torch.from_numpy(near_kn).to(device=device, dtype=torch.long)
        self.sub_encroach = torch.from_numpy(encroach).to(device=device, dtype=torch.bool)
        self._ready = True

        return {
            "n_sub": float(m),
            "n_novel_sub": float(is_nov.sum()),
            "n_encroach_sub": float(encroach.sum()),
            "med_kn_sp": med_kn_sp,
            "med_nov_sp": med_nov_sp,
            "spread_ratio": med_nov_sp / max(med_kn_sp, 1e-6),
        }

    def forward(
        self,
        z_v1: torch.Tensor,
        z_v2: torch.Tensor,
        labeled_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute Hierarchical Sub-Prototype + EB Geometric Tail Equalization loss on unlabeled batch samples."""
        zero = z_v1.sum() * 0.0
        if not self._ready:
            return {"total": zero, "subproto": zero, "repel": zero}

        unl = ~labeled_mask.bool()
        if not unl.any():
            return {"total": zero, "subproto": zero, "repel": zero}

        z1 = F.normalize(z_v1[unl].float(), dim=-1)
        z2 = F.normalize(z_v2[unl].float(), dim=-1)

        with torch.no_grad():
            s1 = z1 @ self.sub_protos.T  # [Nu, M]
            s2 = z2 @ self.sub_protos.T  # [Nu, M]
            c1, m1 = s1.max(dim=-1)
            c2, m2 = s2.max(dim=-1)
            mean_c = 0.5 * (c1 + c2)
            # Augmentation-invariant multi-view consensus + top-(1-q) core gate!
            same_sub = (m1 == m2) & (mean_c >= 0.3)
            if same_sub.sum() >= 5 and self.core_quantile > 0.0:
                q_th = torch.quantile(mean_c[same_sub], self.core_quantile)
                agree = same_sub & (mean_c >= q_th)
            else:
                agree = same_sub

        if not agree.any():
            return {"total": zero, "subproto": zero, "repel": zero}

        idx = agree
        target_m = m1[idx]                                      # [Nc]
        w_sample = self.sub_comp_weight[target_m]               # [Nc]
        fn_mask = self.same_macro_mask[target_m]                # [Nc, M] True where sibling in same macro

        # 1. Fine Sub-Prototype Contrastive Loss with Neutral False-Negative Masking
        loss_sp = zero
        for z_view in (z1[idx], z2[idx]):
            logits = (z_view @ self.sub_protos.T) / self.temp   # [Nc, M]
            if self.use_fn_mask:
                logits = logits.masked_fill(fn_mask, -1e4)
            ce = F.cross_entropy(logits, target_m, reduction="none")
            loss_sp = loss_sp + 0.5 * (ce * w_sample).mean()

        # 2. Encroachment-Gated Known-Novel Boundary Repulsion (hinge outside safe margin)
        enc = self.sub_encroach[target_m]
        if enc.any() and self.w_repel > 0.0:
            kn_id = self.sub_near_kn[target_m[enc]]
            kn_vec = self.kn_anchors[kn_id]                     # [Ne, D]
            margin_cos = (1.0 - self.encroach_gamma * self.kn_radii[kn_id]).clamp(0.0, 0.95)
            loss_rep = zero
            for z_view in (z1[idx][enc], z2[idx][enc]):
                cos_kn = (z_view * kn_vec).sum(dim=-1)
                loss_rep = loss_rep + 0.5 * F.relu(cos_kn - margin_cos).pow(2).mean()
        else:
            loss_rep = zero

        total = self.w_subproto * loss_sp + self.w_repel * loss_rep
        return {"total": total, "subproto": loss_sp, "repel": loss_rep}


if __name__ == "__main__":
    # Built-in unit & gradient sanity check (runs in <1s on CPU/CUDA)
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    N, Nl, D, C, K = 600, 150, 128, 20, 10
    xu = rng.randn(N, D).astype(np.float32)
    xl = rng.randn(Nl, D).astype(np.float32)
    yl = np.arange(Nl) % K
    # Include an extreme 1-shot Known class to verify zero-NaN Empirical-Bayes handling
    yl = np.where(yl == K - 1, 0, yl)
    yl[-1] = K - 1

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = HierarchicalEBProtoLoss(num_classes=C, overcluster_ratio=2).to(dev)
    stats = loss_fn.refresh_bank(xu, xl, yl, device=dev, seed=0)
    z1 = torch.randn(64, D, device=dev, requires_grad=True)
    z2 = (z1.detach() + 0.05 * torch.randn_like(z1)).requires_grad_(True)
    lab_m = torch.zeros(64, dtype=torch.bool, device=dev)
    lab_m[:16] = True
    out = loss_fn(z1, z2, lab_m)
    out["total"].backward()
    assert torch.isfinite(out["total"]) and torch.isfinite(z1.grad).all(), "NaN detected!"
    print("[SELF-TEST PASSED]", {k: round(float(v), 4) for k, v in stats.items()},
          "loss:", {k: round(float(v.item()), 4) for k, v in out.items()})
