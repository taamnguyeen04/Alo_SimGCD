"""Tam's idea (26/12/2026): decide Known or Novel for every image FIRST, then let each side go through its own branch. Against the locked MNG on the same features.
No training. mng_group.py is only called, never changed. Labels of D_U and Test are used for scoring, and for the 'oracle' split (the ceiling of the idea), nowhere else.

Split scores (higher = more like Known), from D_L and the split's features only:
  centre  cosine to the nearest mean of a labelled class
  1nn     cosine to the nearest labelled image
  margin  semi-supervised k-means with C centres on the split: best Known centre minus best Novel centre
  proto   best Known class in the part prototype bank of ProtoTail itself (only when the features file holds proto_*)
Cuts:
  count   as many images go to the Known side as the protocol expects: D_U = number of labelled images, Test = N K / C. This is the assumption MNG uses too
  q90     centre, 1nn: 90% of the labelled images (each left out of its own class) stay on the Known side. margin: 0
  oracle  the true answer
Branches after the split:
  Known side  semi-supervised k-means with K centres, the labelled images keep their class (prototype Known + pseudo Known)
  Novel side  the grouping of MNG without anchors: 5 (C - K) micro prototypes, links over the smaller side, C - K groups (prototype Novel + tail-aware). '/km' = plain k-means instead

RULE, fixed before any number. Measure = mean of Test All and D_U All.
  LOSES   even the best real split, picked with hindsight for each set, is below MNG on that set.
  WINS    one and the same real split is above MNG on both sets, in at least 4 of 6 runs, and New is not lower: worth training two branches.
  else    unclear. The oracle row says how much the idea could give with a perfect OOD score.
  python hard_split_test.py --work <worktree_v8> --v14 <folder with mng_group.py> --out <csv> name=features.npz ...
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np


def auroc(s, known):
    r = np.empty(len(s))
    r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    a, b = known.sum(), (~known).sum()
    return 100 * (r[known].sum() - a * (a + 1) / 2) / (a * b)


def job(a):
    name, path, split, seed, work, v14 = a
    sys.path[:0] = [work, v14]
    import torch
    torch.set_num_threads(1)
    from mng_group import MICRO, mng_groups
    from report_v8 import score
    from sowf_a6000 import eval_suite as ev, metrics as m
    t0 = time.time()
    with np.load(path) as z:
        t = "x_test" if split == "Test" else "x_du"
        xl, yl, x, y = ev.l2_norm(z["x_lab"]).astype(np.float32), z["y_lab"].astype(np.int64), ev.l2_norm(z[t]).astype(np.float32), z["y_" + t[2:]].astype(np.int64)
        yu = z["y_du"].astype(np.int64)
        own_s = (z["proto_" + t[2:]], z["proto_lab"]) if "proto_lab" in z.files else None
        k = int(z["num_known"]) if "num_known" in z.files else int(yl.max()) + 1
        c = int(z["num_classes"]) if "num_classes" in z.files else int(max(yl.max(), yu.max())) + 1
    counts, known, n = np.bincount(np.concatenate([yl, yu]), minlength=c), y < k, len(x)
    unit = lambda q: q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)

    def sums(xx, p, kk):
        q = np.zeros((kk, xx.shape[1]))
        np.add.at(q, p, xx)
        return q
    # scores; the labelled images are scored without themselves, for the 90% cut
    tot, nl = sums(xl, yl, k), np.bincount(yl, minlength=k)
    cen = unit(tot).astype(np.float32)
    gl, own = xl @ cen.T, np.arange(len(xl))
    gl[own, yl] = np.where(nl[yl] > 1, (xl * unit(tot[yl] - xl)).sum(1), -1)
    ll = xl @ xl.T
    np.fill_diagonal(ll, -9)
    near = np.concatenate([(x[i:i + 4096] @ xl.T).max(1) for i in range(0, n, 4096)])
    ss = ev.run_sskm_gpu(x, xl, yl, c, k, seed=seed).astype(np.int64)
    cs = sums(np.vstack([xl, x]), np.concatenate([yl, ss]), c)
    g = x @ unit(cs).T.astype(np.float32)
    used = np.bincount(ss, minlength=c)[k:] > 0
    s = {"centre": (x @ cen.T).max(1), "1nn": near, "margin": g[:, :k].max(1) - g[:, k:][:, used].max(1)}
    cut = {"centre": np.quantile(gl.max(1), 0.1), "1nn": np.quantile(ll.max(1), 0.1), "margin": 0.0}
    if own_s is not None:
        s["proto"], cut["proto"] = own_s[0], np.quantile(own_s[1], 0.1)
    want = int(round(n * k / c)) if split == "Test" else len(yl)
    sides = {"oracle": known}
    for q, v in s.items():
        top = np.zeros(n, bool)
        top[np.argsort(-v, kind="stable")[:want]] = True
        sides[q + "+count"], sides[q + "+q90"] = top, v >= cut[q]
    rows = []

    def put(way, p, side=None):
        r = {"run": name, "split": split, "seed": seed, "way": way, **score(m, y, np.asarray(p, np.int64), k, c, counts)}
        if side is not None:
            r.update({"Known kept": 100 * side[known].mean(), "Novel leaked": 100 * side[~known].mean()})
            if way.split("+")[0] in s:
                r["AUROC"] = auroc(s[way.split("+")[0]], known)
        rows.append(r)
    put("k-means", ev.run_greedy_kmeans_gpu(x, c, seed=seed))
    put("SSKM", ss)
    micro = ev.run_greedy_kmeans_gpu(x, min(n, MICRO * c), seed=seed)
    put("MNG", mng_groups(xl, yl, x, k, c, micro, balanced=split == "Test")["pred"])
    for way, side in sides.items():
        p, no = np.full(n, k, np.int64), ~side
        if side.any():
            p[side] = ev.run_sskm_gpu(x[side], xl, yl, k, k, seed=seed)
        if no.sum() > 5 * (c - k):
            mi = ev.run_greedy_kmeans_gpu(x[no], min(int(no.sum()), MICRO * (c - k)), seed=seed)
            q = p.copy()
            q[no] = k + mng_groups(xl[:0], yl[:0], x[no], 0, c - k, mi, size_check=False)["pred"]
            put(way, q, side)
            q = p.copy()
            q[no] = k + ev.run_greedy_kmeans_gpu(x[no], c - k, seed=seed)
            put(way + "/km", q, side)
    return rows, f"{name} {split} seed {seed}: {time.time() - t0:.0f} s"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", required=True)
    a.add_argument("--v14", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--splits", default="Test,D_U")
    a.add_argument("--seeds", default="0,1,2")
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("runs", nargs="+")
    a = a.parse_args()
    todo = [(*r.split("=", 1), sp, int(s), a.work, a.v14) for r in a.runs for sp in a.splits.split(",") for s in a.seeds.split(",")]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r, say in ex.map(job, todo):
            rows += r
            print(say, flush=True)
    keys = list(dict.fromkeys(q for r in rows for q in r))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{q: round(v, 3) if isinstance(v, float) else v for q, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()
