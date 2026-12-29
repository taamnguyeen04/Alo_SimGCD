"""ProtoTail v8e/v8f: one evidence score for prototypes, tail, OOD and pseudo labels (plug-in for SW-GCD trainers).

s_k(x) = log p(x | the n_k members of prototype k)  under a shared two-covariance (PLDA) model.
  n_k large  -> head prototype: sharp mean
  n_k small  -> tail prototype: mean shrunk to 0 and wider variance (Tail-Aware)
  n_k = 0    -> "open slot": evidence that x belongs to no existing prototype (OOD, no extra module)
The within-class variance is calibrated, because the one fitted on D_L is far too small for unseen images. It is the larger of
  (a) the variance of Known classes held out from the metric (labels of D_L only), good before training, and
  (b) the variance inside the pseudo groups of D_U (no labels), needed after training, when D_L has been fitted by the backbone.

Zero leakage: refresh() only accepts (x_lab, y_lab, x_du) and the classifier-head logits of D_U. It never sees D_U labels or Test.

v8e adds two options; with both off the results are exactly those of v8c/v8d.
  pull="agree": a Known prototype keeps the mass q_k only where the classifier head (the other branch) also says k:
                q_k <- q_k * h_k(x), h = softmax(head logits / 0.1), the rest goes to the open slot. Both branches must agree.
  multi=True:   every pseudo group keeps its fine k-means sub-prototypes (plus the D_L class mean for Known groups).
                An image is pulled to the nearest sub-prototype of its group (log-mean-exp), so a small mode inside a group
                (for example a rare Novel class swallowed by a Known group) is not squashed onto the group mean.

v8f adds space="raw" (no PLDA anywhere; the default space="plda" is exactly v8e):
  the basis is the PCA of D_L + D_U (no labels, no whitening by a within-class covariance), the within-class noise is ONE
  number (isotropic, as in k-means), calibrated the same way (larger of the D_L class variance and the D_U pseudo-group
  variance), and the prior over prototype means has the PCA variance of each direction. So s_k(x) is the k-means likelihood
  with a conjugate prior on the centres: a small prototype gets a shrunk mean and a wider predictive variance (Tail-Aware),
  n = 0 is still the open slot. Pseudo groups are clustered in the raw L2-normalised features (the space of the RAW scorers).

novel_slots (v8f step 8b, default 1.0 = unchanged): during training the Pseudo branch keeps K + novel_slots*(C-K) prototypes
  instead of C, so the Cap-Ward merge stops earlier on the Novel side (the fine k-means count stays 2C). A rare Novel class that
  owns a fine cluster keeps its own prototype instead of being merged into a larger group and pulled onto it (starvation).
  Only the training targets change; the scorers still cluster into C groups.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.spectral_filter import _oas_shrinkage_alpha


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class PLDA:
    """Shared within-class covariance from D_L, total covariance from D_L + D_U. Whitened, sorted eigen-directions."""

    def __init__(self, xl: np.ndarray, yl: np.ndarray, xa: np.ndarray) -> None:
        d = xl.shape[1]
        u, i = np.unique(yl, return_inverse=True)
        n = np.bincount(i).astype(np.float64)
        m = np.zeros((len(u), d))
        np.add.at(m, i, xl)
        m /= n[:, None]
        r = xl - m[i]
        dof = max(len(xl) - len(u), 2)
        sw = (r.T @ r) / dof
        rho = _oas_shrinkage_alpha(sw, n_eff=float(dof))
        sw = (1.0 - rho) * sw + rho * np.trace(sw) / d * np.eye(d)
        e, v = np.linalg.eigh(sw)
        h = (v / np.sqrt(np.maximum(e, 1e-12))) @ v.T
        self.mu = xa.mean(0)
        st = np.cov(xa.T)
        mat = h @ (st + 1e-6 * np.trace(st) / d * np.eye(d)) @ h
        g, q = np.linalg.eigh(0.5 * (mat + mat.T))
        o = np.argsort(-g)
        self.g = np.maximum(g[o], 1e-12)
        self.w = h @ q[:, o]
        self.rho = rho

    def coords(self, x: np.ndarray, r: int) -> np.ndarray:
        return (x - self.mu) @ self.w[:, :r]

    def wiener(self, x: np.ndarray) -> np.ndarray:
        return _l2(((x - self.mu) @ self.w) * np.sqrt(np.maximum(0.0, 1.0 - 1.0 / self.g)))


class RawSpace:
    """v8f: unsupervised PCA basis of D_L + D_U (no labels, no within-class whitening). Same interface as PLDA."""

    def __init__(self, xa: np.ndarray) -> None:
        self.mu = xa.mean(0)
        g, q = np.linalg.eigh(np.cov(xa.T))
        o = np.argsort(-g)
        self.g, self.w, self.rho = np.maximum(g[o], 1e-12), q[:, o], 0.0

    def coords(self, x: np.ndarray, r: int) -> np.ndarray:
        return (x - self.mu) @ self.w[:, :r]


def heldout_variance(xl: np.ndarray, yl: np.ndarray, xa: np.ndarray, r: int, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Within-class variance of Known classes the metric has NOT seen, per whitened direction."""
    rng = np.random.default_rng(seed)
    cl = np.unique(yl)
    fold = rng.permutation(len(cl)) % folds
    num, den = np.zeros(r), 0.0
    for h in range(folds):
        te = np.isin(yl, cl[fold == h])
        f = PLDA(xl[~te], yl[~te], xa)
        z, y = f.coords(xl[te], r), yl[te]
        for c in np.unique(y):
            q = z[y == c]
            if len(q) >= 2:
                num += ((q - q.mean(0)) ** 2).sum(0)
                den += len(q) - 1
    v = num / max(den, 1.0)
    return np.maximum(np.convolve(np.pad(v, 4, mode="edge"), np.ones(9) / 9, "valid"), 0.5)


def group_variance(z: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Variance of D_U images inside their pseudo groups, per whitened direction."""
    n = np.bincount(p).astype(np.float64)
    m = np.zeros((len(n), z.shape[1]))
    np.add.at(m, p, z)
    m /= np.maximum(n, 1.0)[:, None]
    return ((z - m[p]) ** 2).sum(0) / max(len(z) - int((n > 0).sum()), 1)


def evidence(x: np.ndarray, s: np.ndarray, n: np.ndarray, lam: np.ndarray, own: np.ndarray | None = None) -> np.ndarray:
    """log N(x; n*lam/(1+n*lam)*mean, 1 + lam/(1+n*lam)) for every row of x and every prototype (sum s, size n).

    own: [N, G] 0/1 membership. A member is removed from its own prototype first (leave-one-out)."""
    def score(ss: np.ndarray, nn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = 1.0 / (1.0 + nn[:, None] * lam)
        return lam * b * ss, 1.0 + lam * b

    mu, va = score(s, n)
    iv = 1.0 / va
    out = -0.5 * ((x ** 2) @ iv.T - 2.0 * x @ (mu * iv).T + (mu ** 2 * iv).sum(1)[None] + np.log(va).sum(1)[None])
    if own is not None:
        i, k = np.nonzero(own)
        m1, v1 = score(s[k] - x[i], n[k] - 1.0)
        out[i, k] = -0.5 * (((x[i] - m1) ** 2) / v1 + np.log(v1)).sum(1)
    return out


def pseudo_groups(wu: np.ndarray, c: int, wl: np.ndarray, yl: np.ndarray, seed: int, ratio: int = 2, return_fine: bool = False,
                  groups: int | None = None):
    """Pseudo Known/Novel: over-cluster D_U, merge with the D_L anchors (Cap-Ward). Known ids 0..K-1, Novel K..C-1.
    return_fine=True also returns the fine k-means labels (the same call, nothing else changes).
    groups: number of groups after the merge (default c); the fine k-means count is ratio*c either way."""
    k = int(yl.max()) + 1
    fine = run_greedy_kmeans_gpu(wu, min(len(wu) // 2, ratio * c), seed=seed)
    res = eb_ward_merge(wu, c if groups is None else int(groups), xl=wl, yl=yl, fine_labels=fine, mode="cap_ward")
    p, anc = res["pred"], res["in_anchor"]
    mk = _l2(np.stack([wl[yl == j].mean(0) for j in range(k)]))
    ids = np.unique(p[anc])
    mp: Dict[int, int] = {}
    if len(ids):
        cen = _l2(np.stack([wu[p == g].mean(0) for g in ids]))
        a, b = linear_sum_assignment(-(cen @ mk.T))
        mp = {int(ids[i]): int(j) for i, j in zip(a, b)}
    nxt = k
    for g in np.unique(p):
        if int(g) not in mp:
            mp[int(g)] = nxt
            nxt += 1
    out = np.array([mp[int(g)] for g in p], dtype=np.int64)
    return (out, np.asarray(fine, dtype=np.int64)) if return_fine else out


class ProtoEvidence:
    """Prototype bank shared by the Prototype branch and the Pseudo Known/Novel branch.

    refresh(): features -> pseudo groups -> prototypes (n_k, s_k) -> evidence -> soft teacher q over prototypes + open slot.
    loss():    pulls each D_U image to prototypes in proportion to q. Mass on the open slot pulls nowhere.
    pull="novel": mass on Known prototypes pulls nowhere either (they still repel), because it holds many Novel images.
    pull="ood": mass on Known prototypes is multiplied by w(x) in (0, 1], the rest moves to the open slot. w(x) = share of D_L
    images whose margin (own Known prototype minus empty prototype, leave-one-out) is not larger than the margin of x.
    pull="ood_u": the same weight, but measured against the D_U images that the Pseudo branch puts in Known groups (no labels).
    D_L margins are inflated once the backbone has fitted D_L, which drove the "ood" weight down to about 0.09 in real training.
    pull="agree": mass on Known prototype k is multiplied by h_k(x), the classifier head's probability of k (v8e).
    multi=True: sub-prototypes inside each group (v8e), see the module docstring."""

    def __init__(self, num_known: int, num_classes: int, dims: int = 128, tau: float = 0.1, ema: float = 0.9,
                 calibrate: bool = True, open_slot: bool = True, pull: str = "all", multi: bool = False, head_tau: float = 0.1,
                 space: str = "plda", novel_slots: float = 1.0, device: torch.device | str = "cpu") -> None:
        self.k, self.c, self.r = int(num_known), int(num_classes), int(dims)
        assert novel_slots >= 1.0
        self.novel_slots = float(novel_slots)
        self.g = self.k + int(round(self.novel_slots * (self.c - self.k)))  # prototypes during training (= C when novel_slots is 1)
        self.tau, self.ema = float(tau), float(ema)
        self.calibrate, self.open_slot = bool(calibrate), bool(open_slot)
        assert pull in ("all", "novel", "ood", "ood_u", "agree")
        self.pull, self.multi, self.head_tau = pull, bool(multi), float(head_tau)
        assert space in ("plda", "raw")
        self.space = space
        self.device = torch.device(device)
        self.q = self.member = self.centres = None
        self.sub_group = self.sub_count = self.sub_valid = None

    @torch.no_grad()
    def refresh(self, x_lab: np.ndarray, y_lab: np.ndarray, x_du: np.ndarray, seed: int = 0, logits_du: np.ndarray | None = None) -> Dict[str, float]:
        xl, xu = _l2(np.asarray(x_lab, np.float64)), _l2(np.asarray(x_du, np.float64))
        yl = np.asarray(y_lab, np.int64)
        assert int(yl.max()) + 1 <= self.k, "y_lab must hold Known classes 0..K-1 only"
        xa = np.vstack([xl, xu])
        r = min(self.r, xl.shape[1])
        if self.space == "plda":
            f = PLDA(xl, yl, xa)
            p, fine = pseudo_groups(f.wiener(xu), self.c, f.wiener(xl), yl, seed, return_fine=True, groups=self.g)
            held, inner = heldout_variance(xl, yl, xa, r), group_variance(f.coords(xu, r), p)
            v = np.maximum(held, inner) if self.calibrate else np.ones(r)
        else:
            f = RawSpace(xa)
            p, fine = pseudo_groups(xu, self.c, xl, yl, seed, return_fine=True, groups=self.g)
            held = np.full(r, group_variance(f.coords(xl, r), yl).mean())
            inner = np.full(r, group_variance(f.coords(xu, r), p).mean())
            v = np.maximum(held, inner) if self.calibrate else held
        lam = np.maximum((f.g[:r] - v) / v, 1e-3)
        a, b = f.coords(xu, r) / np.sqrt(v), f.coords(xl, r) / np.sqrt(v)
        own = np.zeros((len(xu), self.g))
        own[np.arange(len(xu)), p] = 1.0
        s = own.T @ a
        np.add.at(s, yl, b)
        n = own.sum(0) + np.bincount(yl, minlength=self.g)
        ev = evidence(a, s, n, lam, own)
        ev[:, n < 1] = -1e9
        z0 = evidence(a, np.zeros((1, r)), np.zeros(1), lam)
        temp = 1.0 if self.calibrate else self._temperature(b, yl, lam)
        z = np.hstack([ev, z0]) / temp if self.open_slot else ev / temp
        z -= z.max(1, keepdims=True)
        q = np.exp(z)
        q /= q.sum(1, keepdims=True)
        opened = q[:, -1] if self.open_slot else np.zeros(len(q))
        q = q[:, : self.g]
        w = np.ones(len(q))
        if self.pull in ("ood", "ood_u"):
            margin = ev[:, : self.k].max(1) - z0[:, 0]
            if self.pull == "ood":
                mine = np.zeros((len(b), self.g))
                mine[np.arange(len(b)), yl] = 1.0
                ref = evidence(b, s, n, lam, mine)[np.arange(len(b)), yl] - evidence(b, np.zeros((1, r)), np.zeros(1), lam)[:, 0]
            else:
                ref = margin[p < self.k]
            w = np.minimum((1.0 + np.searchsorted(np.sort(ref), margin, side="right")) / (1.0 + len(ref)), 1.0)
            opened = opened + q[:, : self.k].sum(1) * (1.0 - w)
            q[:, : self.k] *= w[:, None]
        elif self.pull == "agree":
            assert logits_du is not None and np.shape(logits_du) == (len(xu), self.c), "pull=agree needs the head logits of D_U, shape [N_U, C]"
            h = np.asarray(logits_du, np.float64) / self.head_tau
            h = np.exp(h - h.max(1, keepdims=True))
            h /= h.sum(1, keepdims=True)
            before = q[:, : self.k].sum(1)
            q[:, : self.k] *= h[:, : self.k]
            opened = opened + before - q[:, : self.k].sum(1)
            w = q[:, : self.k].sum(1) / np.maximum(before, 1e-12)
        to = lambda t, d: torch.as_tensor(t, dtype=d, device=self.device)
        if self.multi:
            # sub-prototypes: one per (fine cluster, group) pair of D_U, then one per Known class (its D_L images)
            uniq, sub_u = np.unique(fine * self.g + p, return_inverse=True)
            self.lab_offset = len(uniq)
            grp = np.concatenate([uniq % self.g, np.arange(self.k)])
            cen = np.zeros((len(grp), xl.shape[1]))
            np.add.at(cen, sub_u, xu)
            np.add.at(cen, self.lab_offset + yl, xl)
            valid = np.bincount(np.concatenate([sub_u, self.lab_offset + yl]), minlength=len(grp)) > 0
            member = sub_u
            self.sub_group = to(np.eye(self.g)[grp] * valid[:, None], torch.float32)
            self.sub_count = self.sub_group.sum(0)
            self.sub_valid = to(valid, torch.float32)
        else:
            cen = np.zeros((self.g, xl.shape[1]))
            np.add.at(cen, yl, xl)
            np.add.at(cen, p, xu)
            member = p
        self.q, self.member = to(q * (np.arange(self.g) >= self.k) if self.pull == "novel" else q, torch.float32), to(member, torch.long)
        self.centres = F.normalize(to(cen, torch.float32), dim=-1)
        self.label_len = len(xl)
        return {
            "space": self.space, "groups": self.g, "lam_med": round(float(np.median(lam)), 3), "rho_w": round(f.rho, 3), "var_heldout": float(f"{held.mean():.3g}"), "var_group": float(f"{inner.mean():.3g}"), "temp": round(float(temp), 2),
            "open_mass": round(float(opened.mean()), 4), "known_mass": round(float(q[:, : self.k].sum(1).mean()), 4),
            "outside_known": round(float((ev[:, : self.k].max(1) < z0[:, 0]).mean()), 4),
            "ood_weight": round(float(w.mean()), 4), "moved": round(float((z[:, : self.g].argmax(1) != p).mean()), 4), "live_novel": int(np.unique(p[p >= self.k]).size),
            "min_size": int(n[n >= 1].min()),
            **({"subs": int(len(cen)), "subs_per_group": round(float(len(cen)) / max(int((n >= 1).sum()), 1), 2)} if self.multi else {}),
        }

    def _temperature(self, b: np.ndarray, yl: np.ndarray, lam: np.ndarray) -> float:
        own = np.zeros((len(b), self.k))
        own[np.arange(len(b)), yl] = 1.0
        n = own.sum(0)
        ev = evidence(b, own.T @ b, n, lam, own)
        ev[:, n < 1] = -1e9
        ok = n[yl] > 1
        best = (np.inf, 1.0)
        for t in 2.0 ** np.arange(0, 8, 0.5):
            z = ev[ok] / t
            z -= z.max(1, keepdims=True)
            nll = -(z[np.arange(ok.sum()), yl[ok]] - np.log(np.exp(z).sum(1))).mean()
            if nll < best[0]:
                best = (nll, float(t))
        return best[1]

    def loss(self, z: torch.Tensor, item: torch.Tensor, is_lab: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """z: [2B, D] CLS features of two views. item: [B] index in the merged train set (D_L first, then D_U).
        labels are read only where is_lab is True."""
        zn = F.normalize(z.float(), dim=-1)
        u = ~is_lab
        rows = item[u] - self.label_len
        with torch.no_grad():
            ids = torch.empty(len(item), dtype=torch.long, device=self.device)
            ids[is_lab] = labels[is_lab].long() + (self.lab_offset if self.multi else 0)
            ids[u] = self.member[rows]
            ids2 = ids.repeat(2)
            tot = torch.zeros_like(self.centres).index_add_(0, ids2, zn.detach())
            hit = torch.zeros(len(self.centres), device=self.device).index_add_(0, ids2, torch.ones(len(ids2), device=self.device)) > 0
            self.centres[hit] = F.normalize(self.ema * self.centres[hit] + (1.0 - self.ema) * F.normalize(tot[hit], dim=-1), dim=-1)
        if not bool(u.any()):
            return z.new_tensor(0.0)
        q = self.q[rows].repeat(2, 1)
        logit = zn[u.repeat(2)] @ self.centres.T / self.tau
        if self.multi:
            # group logit = log-mean-exp over the group's sub-prototypes (a soft "nearest sub-prototype")
            top = logit.max(1, keepdim=True).values.detach()
            s = (torch.exp(logit - top) * self.sub_valid) @ self.sub_group
            logit = torch.where(self.sub_count > 0, torch.log(s / self.sub_count.clamp(min=1.0) + 1e-30) + top, torch.full_like(s, -1e4))
        logp = F.log_softmax(logit, dim=-1)
        return -(q * logp).sum(1).mean()
