"""MNG (working name): size-free grouping with several prototypes per class, step 14 (v14). numpy + scipy + torch, CPU or GPU.

It splits the images of one split (D_U, or Test) into C groups, K of them tied to the Known classes. It replaces k-means and Cap-Ward, whose
rules contain the size of a cluster (k-means likes equal sizes, Cap-Ward has the cap N/C), which cuts giant classes and swallows tail classes.

  1. Multi-Prototype: k-means with 5C centres on the split gives small, pure micro prototypes. The labelled images of a Known class are one more, its anchor.
  2. Links: two images (D_L and the split together) are linked when each one is among the k nearest images of the other. The weight of the link is the
     share of neighbours they have in common (Jaccard). The links between two micro prototypes are added up.
  3. Tail-Aware: the pair with the largest  link(a, b) / min(links of a, links of b)  is joined, again and again. No class size is in this rule, so a class
     of 1000 images joins its many micro prototypes and a class of 10 images keeps its own.
  4. Pseudo Known/Novel = OOD inside the same step: a micro prototype becomes Known only when its neighbours point to that class more than anywhere else,
     and only while the class has room: at most 1.5 x (expected images) + 5. Two anchors are never joined. All the rest is Novel.
  5. The cut is the last moment with C - K free groups of at least m images. Then every image goes to the nearest group centre (cosine).

Reads: features and labels of D_L, features of the split, K, C. It never sees a label of D_U or Test.
Expected images of a Known class: on D_U its number of labelled images (the protocol labels half of the Known images); on the balanced Test N/C.
Settings: k = max(4, 2.5 sqrt(N/C)), m = max(3, k/4), 5C micro prototypes, room 1.5x + 5. Chosen on 7 runs, checked on 13 others, results are flat around
them. Do not tune them.
"""
from __future__ import annotations

import heapq

import numpy as np
import torch
from scipy.sparse import csr_matrix, identity

K_FACTOR, MICRO, M_DIV, M_MIN, ROOM = 2.5, 5, 4, 3, (1.5, 5.0)


def _l2(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@torch.no_grad()
def _nearest(x, k, device, block=4096):
    """Index of the k nearest rows of every row (cosine, the row itself left out)."""
    t = torch.as_tensor(x, dtype=torch.float32, device=device)
    out = np.empty((len(x), k), np.int64)
    for s in range(0, len(x), block):
        g = t[s:s + block] @ t.T
        r = torch.arange(len(g), device=g.device)
        g[r, s + r] = -9.0
        out[s:s + len(g)] = g.topk(k, dim=1).indices.cpu().numpy()
    return out


def _micro_links(idx, lab, m):
    """Links between the m micro prototypes: mutual nearest neighbours weighted by the share of common neighbours."""
    n, k = idx.shape
    a = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    mutual = a.multiply(a.T).tocsr()
    b = a + identity(n, format="csr")
    common = (b @ b.T).multiply(mutual).tocsr()
    common.data = common.data / (2.0 * (k + 1) - common.data)
    q = csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, m))
    return (q.T @ common @ q).tocsr()


def _merge(w, size, total, k_known, n_free, m_min, n_lab, room):
    """Joins micro prototypes; 0..k_known-1 are the anchors. Returns the group (a micro id) of every micro prototype and the ids of the groups kept."""
    m = len(size)
    size0, total0 = size.astype(np.float64), total
    size, total = size0.copy(), total0.copy()
    near = [dict() for _ in range(m)]
    for a in range(m):
        for q in range(w.indptr[a], w.indptr[a + 1]):
            b = int(w.indices[q])
            if b != a and w.data[q] > 0:
                near[a][b] = float(w.data[q])
    vol = np.asarray(w.sum(1)).ravel().astype(np.float64)
    version, alive = np.zeros(m, np.int64), np.ones(m, bool)
    free = int((size[k_known:] >= m_min).sum())
    strength = lambda a, b, v: v / max(min(vol[a], vol[b]), 1e-9)
    heap = [(-strength(a, b, v), a, b, 0, 0) for a in range(m) for b, v in near[a].items() if a < b and not b < k_known]
    heapq.heapify(heap)
    steps, count = [], [free]

    def join(a, b):
        nonlocal free
        if b < k_known or (a >= k_known and len(near[a]) < len(near[b])):
            a, b = b, a  # a stays: the anchor, or the one with more links
        free -= sum(z >= k_known and size[z] >= m_min for z in (a, b))
        size[a] += size[b]
        total[a] += total[b]
        vol[a] += vol[b]
        alive[b] = False
        for z, v in near[b].items():
            if z != a:
                near[a][z] = near[a].get(z, 0.0) + v
                del near[z][b]
                near[z][a] = near[a][z]
        near[a].pop(b, None)
        near[b] = {}
        version[a] += 1
        version[b] += 1
        free += a >= k_known and size[a] >= m_min
        for z, v in near[a].items():
            if not (a < k_known and z < k_known):
                i, j = min(a, z), max(a, z)
                heapq.heappush(heap, (-strength(a, z, v), i, j, version[i], version[j]))

    while heap:  # the whole tree first, the cut comes later
        _, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
            continue
        if room is not None and a < k_known and size[a] + size[b] - n_lab[a] > room[a]:
            continue
        steps.append((a, b))
        join(a, b)
        count.append(free)
    while free > n_free:  # no links left: join the closest centres
        ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
        c = _l2(total[ids])
        g = c @ c.T
        np.fill_diagonal(g, -9)
        g[np.ix_(ids < k_known, ids < k_known)] = -9
        i, j = np.unravel_index(g.argmax(), g.shape)
        a, b = sorted((int(ids[i]), int(ids[j])))
        steps.append((a, b))
        join(a, b)
        count.append(free)
    count = np.array(count)
    enough = np.where(count >= n_free)[0]
    stop = int(enough[-1]) if len(enough) else int(np.where(count == count.max())[0][-1])

    size, total, parent, alive = size0.copy(), total0.copy(), np.arange(m), np.ones(m, bool)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in steps[:stop]:
        a, b = root(a), root(b)
        if a == b:
            continue
        if b < k_known:
            a, b = b, a
        size[a] += size[b]
        total[a] += total[b]
        parent[b], alive[b] = a, False
    group = np.array([root(a) for a in range(m)])
    keep = np.where(alive & ((np.arange(m) < k_known) | (size >= m_min)))[0]
    return group, keep, total


def mng_groups(xl, yl, x, num_known, num_classes, micro, balanced=False, size_check=True, device="cpu"):
    """xl, yl: features and labels (0..K-1) of D_L; x: features of the split; micro: k-means labels of x with 5C centres.
    balanced: True for the balanced Test (expected size N/C), False for D_U (expected size = labelled images of the class).
    Returns pred (group of the nearest centre: 0..K-1 = Known class, K.. = Novel group) and a few facts."""
    k_known, c = int(num_known), int(num_classes)
    xl, x, yl = _l2(np.asarray(xl, np.float32)), _l2(np.asarray(x, np.float32)), np.asarray(yl, np.int64)
    n = len(x)
    k = max(4, int(round(K_FACTOR * np.sqrt(n / c))))
    m_min = max(M_MIN, int(round(k / M_DIV)))
    micro = np.unique(micro, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + micro])
    m = k_known + int(micro.max()) + 1
    xa = np.vstack([xl, x])
    w = _micro_links(_nearest(xa, k, device), lab, m)
    size, total = np.bincount(lab, minlength=m), np.zeros((m, x.shape[1]))
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    expected = np.full(k_known, n / c) if balanced else n_lab
    group, keep, total = _merge(w, size, total, k_known, c - k_known, m_min, n_lab, ROOM[0] * expected + ROOM[1] if size_check else None)
    centres = _l2(total[keep])
    pred = (x @ centres.T).argmax(1).astype(np.int64)
    return {"pred": pred, "centres": centres, "k": k, "m": m_min, "micro": m - k_known, "groups": len(keep), "novel_groups": int((keep >= k_known).sum()),
            "micro_per_group": np.bincount(np.searchsorted(keep, group[np.isin(group, keep)]), minlength=len(keep))}


def split_groups(x, group, total, kmeans, seed=0):
    """Prototypes for the loss: a group of n_g images gets round(total * n_g / N) of them, at least one. Tail groups have one, giant groups many.
    kmeans(x, k, seed=...) -> labels. Returns the number of the prototype inside its group for every image."""
    out = np.zeros(len(x), np.int64)
    for g in np.unique(group):
        i = np.where(group == g)[0]
        s = int(round(total * len(i) / len(x)))
        if s >= 2:
            out[i] = kmeans(x[i], s, seed=seed)
    return out
