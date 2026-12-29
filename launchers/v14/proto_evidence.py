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

v9 (step 9; every default is off, and then the class is exactly the v8f one):
  pull="joint":  Known/Novel gate made by BOTH branches. Score 1 (Pseudo branch): cosine to the nearest Known prototype minus cosine to
                 the nearest Novel prototype, leave-one-out. Score 2 (classifier head, the other branch): log-odds of the Known mass.
                 Each score is turned into normal scores (ranks), they are added, and a two-part mixture with one shared variance gives
                 pi(x) = probability of Known. q_Known <- q_Known * pi, q_Novel <- q_Novel * (1 - pi), the rest goes to the open slot.
                 It needs no reference from D_L, whose margins are inflated once the backbone has fitted D_L.
  lab_w > 0:     D_L images are pulled to their own Known prototype too (cross-entropy over all prototypes, weight lab_w), so the Known
                 side of the space is held by true labels, not only by pseudo labels.
  x_lab_loss / x_du_loss in refresh(): the space in which the loss is taken (for example the projection of the contrastive head).
                 Groups and q still come from the CLS features; only the centres, and so the gradient, live in the other space.

v10 (step 10; defaults off, then exactly v9):
  pull="rank":   the gate of both branches without a mixture and only on the Known side. The two scores of pull="joint" are added, D_U is
                 ranked, and w(x) is close to 1 only for the top 0.7 * rho of the images (soft edge), rho = share of D_U that the Pseudo
                 branch puts in Known groups. q_Known <- q_Known * w, q_Novel is NOT touched. The mean of w is fixed by rho, so it cannot
                 drift upwards during training (in step 9 the mixture gate went from 0.19 to 0.58 on Aircraft, true share 0.33).
  with_centres(): the same teacher with centres in another space, for a loss taken in two places (--pe_on both).

v11 (step 11; default off, then exactly v10):
  free=M: an image held at a Novel prototype is not pushed away from the M Novel prototypes nearest to that prototype (they leave the
          denominator). Reason: the training keeps 2(C-K) Novel prototypes, so a class often owns several, and the softmax then pushes parts of
          one class apart. Step 10 features show it: with true class centres, Test N->K is 4 to 11 points higher than in BaCon, while the 10-NN
          accuracy does not drop. Which prototypes share a class is not known (no label-free test was good enough), so the nearest ones are only
          left alone, never pulled together. Known prototypes always stay in the denominator.

v14 (step 14; default off, then exactly v11):
  group="mng":  the pseudo groups come from mng_group.py (mutual neighbours, no cluster size in the rule) instead of k-means + Cap-Ward, and they are the
                same groups as in the final scoring. There are exactly C groups (novel_slots 1, free 0), so one class is no longer pushed apart on purpose.
                The number of prototypes follows the size of a group: round(2C * n_g / N), at least one. Everything else in the loss is unchanged.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, ndtri

from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
from sowf_a6000.mng_group import MICRO, mng_groups, split_groups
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


def normal_scores(v: np.ndarray) -> np.ndarray:
    return ndtri((np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / len(v))


def two_part_posterior(v: np.ndarray, iters: int = 500) -> np.ndarray:
    """P(upper part | v) under a mixture of two Gaussians with ONE shared variance (so it is monotone in v). Deterministic EM."""
    m = np.quantile(v, [0.25, 0.75]).astype(np.float64)
    s2, w = float(v.var()) + 1e-12, np.array([0.5, 0.5])
    p = np.full(len(v), 0.5)
    for _ in range(iters):
        z = np.log(w[1] / w[0]) - 0.5 * ((v - m[1]) ** 2 - (v - m[0]) ** 2) / s2
        new = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        w = np.clip(np.array([1.0 - new.mean(), new.mean()]), 0.02, 0.98)
        m = np.array([((1.0 - new) * v).sum() / max((1.0 - new).sum(), 1e-9), (new * v).sum() / max(new.sum(), 1e-9)])
        s2 = float(((1.0 - new) * (v - m[0]) ** 2 + new * (v - m[1]) ** 2).mean()) + 1e-12
        done = np.abs(new - p).max() < 1e-6
        p = new
        if done:
            break
    return p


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


def pseudo_groups_mng(xu: np.ndarray, c: int, xl: np.ndarray, yl: np.ndarray, seed: int):
    """v14: groups by mutual neighbours. Returns the group of every D_U image (Known 0..K-1, Novel K..C-1), the number of its prototype inside the group,
    and a few facts for the log. It reads D_L with labels and D_U without."""
    k, dev = int(yl.max()) + 1, "cuda" if torch.cuda.is_available() else "cpu"
    micro = run_greedy_kmeans_gpu(xu, min(len(xu), MICRO * c), seed=seed)
    r = mng_groups(xl, yl, xu, k, c, micro, balanced=False, device=dev)
    fine = split_groups(xu, r["pred"], 2 * c, run_greedy_kmeans_gpu, seed)
    n = np.bincount(r["pred"], minlength=c)
    return r["pred"], fine, {"mng_k": r["k"], "mng_m": r["m"], "novel_groups": r["novel_groups"], "largest": int(n.max()), "known_share": round(float((r["pred"] < k).mean()), 4)}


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
                 space: str = "plda", novel_slots: float = 1.0, lab_w: float = 0.0, free: int = 0, group: str = "ward", device: torch.device | str = "cpu") -> None:
        self.k, self.c, self.r = int(num_known), int(num_classes), int(dims)
        assert novel_slots >= 1.0
        self.novel_slots = float(novel_slots)
        self.g = self.k + int(round(self.novel_slots * (self.c - self.k)))  # prototypes during training (= C when novel_slots is 1)
        self.tau, self.ema = float(tau), float(ema)
        self.calibrate, self.open_slot = bool(calibrate), bool(open_slot)
        assert pull in ("all", "novel", "ood", "ood_u", "agree", "joint", "rank")
        self.lab_w, self.free, self.skip = float(lab_w), int(free), None
        self.pull, self.multi, self.head_tau = pull, bool(multi), float(head_tau)
        assert space in ("plda", "raw")
        self.space = space
        assert group in ("ward", "mng")
        assert group == "ward" or (space == "raw" and self.novel_slots == 1.0 and self.free == 0), "group=mng: space raw, novel_slots 1, free 0"
        self.group = group
        self.device = torch.device(device)
        self.q = self.member = self.centres = None
        self.sub_group = self.sub_count = self.sub_valid = None

    @torch.no_grad()
    def refresh(self, x_lab: np.ndarray, y_lab: np.ndarray, x_du: np.ndarray, seed: int = 0, logits_du: np.ndarray | None = None,
                x_lab_loss: np.ndarray | None = None, x_du_loss: np.ndarray | None = None) -> Dict[str, float]:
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
            if self.group == "mng":
                p, fine, facts = pseudo_groups_mng(xu, self.c, xl, yl, seed)
            else:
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
        elif self.pull == "joint":
            assert logits_du is not None and np.shape(logits_du) == (len(xu), self.c), "pull=joint needs the head logits of D_U, shape [N_U, C]"
            w = self._joint_gate(xl, yl, xu, p, np.asarray(logits_du, np.float64))
            before = q.sum(1)
            q[:, : self.k] *= w[:, None]
            q[:, self.k:] *= (1.0 - w)[:, None]
            opened = opened + before - q.sum(1)
        elif self.pull == "rank":
            assert logits_du is not None and np.shape(logits_du) == (len(xu), self.c), "pull=rank needs the head logits of D_U, shape [N_U, C]"
            v = self._joint_score(xl, yl, xu, p, np.asarray(logits_du, np.float64))
            rk = (np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / len(v)
            w = 1.0 / (1.0 + np.exp(-(rk - (1.0 - 0.7 * float((p < self.k).mean()))) / 0.05))
            opened = opened + q[:, : self.k].sum(1) * (1.0 - w)
            q[:, : self.k] *= w[:, None]
        el = xl if x_lab_loss is None else _l2(np.asarray(x_lab_loss, np.float64))  # features the loss is taken on
        eu = xu if x_du_loss is None else _l2(np.asarray(x_du_loss, np.float64))
        assert len(el) == len(xl) and len(eu) == len(xu)
        to = lambda t, d: torch.as_tensor(t, dtype=d, device=self.device)
        if self.multi:
            # sub-prototypes: one per (fine cluster, group) pair of D_U, then one per Known class (its D_L images)
            uniq, sub_u = np.unique(fine * self.g + p, return_inverse=True)
            self.lab_offset = len(uniq)
            grp = np.concatenate([uniq % self.g, np.arange(self.k)])
            cen = np.zeros((len(grp), el.shape[1]))
            np.add.at(cen, sub_u, eu)
            np.add.at(cen, self.lab_offset + yl, el)
            valid = np.bincount(np.concatenate([sub_u, self.lab_offset + yl]), minlength=len(grp)) > 0
            member = sub_u
            self.sub_group = to(np.eye(self.g)[grp] * valid[:, None], torch.float32)
            self.sub_count = self.sub_group.sum(0)
            self.sub_valid = to(valid, torch.float32)
        else:
            cen = np.zeros((self.g, el.shape[1]))
            np.add.at(cen, yl, el)
            np.add.at(cen, p, eu)
            member = p
        self.q, self.member = to(q * (np.arange(self.g) >= self.k) if self.pull == "novel" else q, torch.float32), to(member, torch.long)
        self.centres = F.normalize(to(cen, torch.float32), dim=-1)
        self.label_len = len(xl)
        if self.free > 0:
            c_u = np.zeros((self.g, xu.shape[1]))
            np.add.at(c_u, p, xu)
            c_u = _l2(c_u)
            ids = np.array([j for j in np.unique(p) if j >= self.k])
            sim = c_u[ids] @ c_u[ids].T
            np.fill_diagonal(sim, -np.inf)
            near = np.argsort(-sim, axis=1, kind="stable")[:, : min(self.free, len(ids) - 1)]
            skip = np.zeros((self.g, self.g), bool)
            skip[ids[:, None], ids[near]] = True
            self.skip = to(skip, torch.bool)
        return {
            "space": self.space, "groups": self.g, "lam_med": round(float(np.median(lam)), 3), "rho_w": round(f.rho, 3), "var_heldout": float(f"{held.mean():.3g}"), "var_group": float(f"{inner.mean():.3g}"), "temp": round(float(temp), 2),
            "open_mass": round(float(opened.mean()), 4), "known_mass": round(float(q[:, : self.k].sum(1).mean()), 4),
            "outside_known": round(float((ev[:, : self.k].max(1) < z0[:, 0]).mean()), 4),
            "ood_weight": round(float(w.mean()), 4), "moved": round(float((z[:, : self.g].argmax(1) != p).mean()), 4), "live_novel": int(np.unique(p[p >= self.k]).size),
            "min_size": int(n[n >= 1].min()),
            **({"free": self.free, "free_sim": round(float(np.take_along_axis(sim, near, 1).mean()), 3)} if self.free > 0 else {}),
            **({"group": "mng", **facts} if self.group == "mng" else {}),
            **({"subs": int(len(cen)), "subs_per_group": round(float(len(cen)) / max(int((n >= 1).sum()), 1), 2)} if self.multi else {}),
        }

    def with_centres(self, x_lab_loss: np.ndarray, x_du_loss: np.ndarray, y_lab: np.ndarray) -> "ProtoEvidence":
        """v10: a copy that shares the teacher (q, members, groups) but keeps its own centres in another feature space."""
        assert self.multi and self.q is not None and len(x_lab_loss) == self.label_len
        m = copy.copy(self)
        cen = np.zeros((len(self.sub_group), x_du_loss.shape[1]))
        np.add.at(cen, self.member.cpu().numpy(), _l2(np.asarray(x_du_loss, np.float64)))
        np.add.at(cen, self.lab_offset + np.asarray(y_lab, np.int64), _l2(np.asarray(x_lab_loss, np.float64)))
        m.centres = F.normalize(torch.as_tensor(cen, dtype=torch.float32, device=self.device), dim=-1)
        return m

    def _joint_gate(self, xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, p: np.ndarray, logits: np.ndarray) -> np.ndarray:
        """pi(x) = P(Known) from both branches; no labels of D_U, no reference from D_L margins."""
        return two_part_posterior(self._joint_score(xl, yl, xu, p, logits))

    def _joint_score(self, xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, p: np.ndarray, logits: np.ndarray) -> np.ndarray:
        """How Known an image looks to both branches: normal scores of the cosine margin (Pseudo) plus those of the head's log-odds."""
        s = np.zeros((self.g, xu.shape[1]))
        np.add.at(s, p, xu)
        np.add.at(s, yl, xl)
        n = np.bincount(p, minlength=self.g) + np.bincount(yl, minlength=self.g)
        c = xu @ _l2(s).T
        i = np.arange(len(xu))
        c[i, p] = np.where(n[p] > 1, (xu * _l2(s[p] - xu)).sum(1), -1.0)  # leave-one-out
        c[:, n < 1] = -1.0
        branch1 = c[:, : self.k].max(1) - c[:, self.k:].max(1)
        h = logits / self.head_tau
        branch2 = logsumexp(h[:, : self.k], axis=1) - logsumexp(h[:, self.k:], axis=1)
        return normal_scores(branch1) + normal_scores(branch2)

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
        out = z.new_tensor(0.0)
        if bool(u.any()):
            q = self.q[rows].repeat(2, 1)
            if self.free > 0:
                skip = self.skip[q.argmax(1)]  # all False when the best prototype is Known
                out = -(q.masked_fill(skip, 0.0) * self._logp(zn[u.repeat(2)], skip).masked_fill(skip, 0.0)).sum(1).mean()
            else:
                out = -(q * self._logp(zn[u.repeat(2)])).sum(1).mean()
        if self.lab_w > 0.0 and bool(is_lab.any()):
            out = out + self.lab_w * F.nll_loss(self._logp(zn[is_lab.repeat(2)]), labels[is_lab].long().repeat(2))
        return out

    def _logp(self, zn: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        """log-probability of every prototype group for L2-normalised rows zn."""
        logit = zn @ self.centres.T / self.tau
        if self.multi:
            # group logit = log-mean-exp over the group's sub-prototypes (a soft "nearest sub-prototype")
            top = logit.max(1, keepdim=True).values.detach()
            s = (torch.exp(logit - top) * self.sub_valid) @ self.sub_group
            logit = torch.where(self.sub_count > 0, torch.log(s / self.sub_count.clamp(min=1.0) + 1e-30) + top, torch.full_like(s, -1e4))
        if skip is not None:
            logit = logit.masked_fill(skip, -1e4)
        return F.log_softmax(logit, dim=-1)
