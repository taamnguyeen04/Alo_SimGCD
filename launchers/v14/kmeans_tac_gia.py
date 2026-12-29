"""Test k-means the way the authors of BaCon score (model/bacon.py): scikit-learn KMeans on L2-normalised backbone features, random_state 0, one Hungarian matching,
average over images. Their code keeps the epoch with the best Test accuracy; here that is only a diagnosis (epoch_curve.csv, one look every 10 epochs), never a result.
n_init is not set in their code, and its default changed from 10 to 1 in scikit-learn 1.4, so both are printed.
  python -X utf8 kmeans_tac_gia.py [--runs runs_r14/modal]          CPU, about 1 minute per run
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

PUBLISHED = {"in100": 83.7, "c100ir100": 67.2}  # BaCon-S, arxiv.org/pdf/2310.01376


def accuracy(y, p, k):
    n = int(max(y.max(), p.max())) + 1
    w = np.zeros((n, n), int)
    np.add.at(w, (p, y), 1)
    r, c = linear_sum_assignment(-w)
    m = np.full(n, -1)
    m[r] = c
    ok = m[p] == y
    return [100 * float(v.mean()) for v in (ok, ok[y < k], ok[y >= k])]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", default="runs_r14/modal")
    a.add_argument("--out", default="kmeans_tac_gia.csv")
    a = a.parse_args()
    rows = []
    for d in sorted(Path(a.runs).glob("v14_*_dino1*")):
        t = d.name.split("_")[1]
        if t not in PUBLISHED or not (d / "final_features.npz").is_file() or "smoke" in d.name:
            continue
        with np.load(d / "final_features.npz") as z:
            x, y, k, c = z["x_test"].astype(np.float32), z["y_test"].astype(int), int(z["num_known"]), int(z["num_classes"])
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        one, ten = [accuracy(y, KMeans(n_clusters=c, random_state=0, n_init=n).fit(x).labels_, k) for n in (1, 10)]
        row = {"run": d.name, "published": PUBLISHED[t], "last_n_init_1": one[0], "last_n_init_10": ten[0], "last_Old": ten[1], "last_New": ten[2]}
        if (d / "epoch_curve.csv").is_file():
            with open(d / "epoch_curve.csv", newline="", encoding="utf-8") as fh:
                cv = [(int(r["epoch"]), float(r["raw_te_km"])) for r in csv.DictReader(fh)]
            b = max(cv, key=lambda v: v[1])
            row.update(looks=len(cv), curve_last=cv[-1][1], curve_best=b[1], curve_best_epoch=b[0])
        rows.append(row)
        print(" | ".join(f"{q} {v:.1f}" if isinstance(v, float) else f"{q} {v}" for q, v in row.items()), flush=True)
    keys = list(dict.fromkeys(q for r in rows for q in r))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{q: round(v, 2) if isinstance(v, float) else v for q, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()
