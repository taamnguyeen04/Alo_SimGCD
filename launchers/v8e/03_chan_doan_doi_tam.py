"""Step 7b, CPU only, no training: WHERE are starved Novel classes lost, and where do their images go?
A Novel class is "starved" when it is the majority of no cluster (the column `starved` of report_r7). This script redoes the
RAW+CW clustering of the scorer (k-means 2C fine clusters, then Cap-Ward merge to C, k-means seed 0) on the saved features and,
for every Novel class, records:
  - its train count and tier (head / med / few of the Novel classes, as metrics.make_mmf_tiers),
  - owns_fine:  is it the majority of at least one of the 2C fine clusters?   (if yes but starved: lost in the MERGE step)
  - starved:    is it the majority of no final cluster?
  - merged_into: for a class lost in the merge, who owns the final cluster that swallowed its fine cluster (Known or Novel),
  - dest_known / dest_novel / dest_own: share of its images in clusters owned by a Known class / another Novel class / itself,
  - orc: accuracy of nearest TRUE class mean inside the split (oracle; says whether the features separate the class at all).
Labels are used only to measure. Nothing here changes a model or a score.
  python 03_chan_doan_doi_tam.py --work worktree_v8 --roots "<same roots as score_r7>" --out report_r7b [--sets air,cars,cub] [--arms base,ood,oodm,agree]
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np

HERE = Path(__file__).resolve().parent


def owners(p, y, c):
    tab = np.zeros((int(p.max()) + 1, c))
    np.add.at(tab, (p, y), 1)
    keep = tab.sum(1) > 0
    own = np.full(len(tab), -1)
    own[keep] = tab[keep].argmax(1)
    return own


def one_split(ev, ebp, mt, x, y, xl, yl, k, c, counts, seed):
    fine = ev.run_greedy_kmeans_gpu(x, min(len(x), 2 * c), seed=seed)
    pred = ebp.eb_ward_merge(x, c, xl=xl, yl=yl, fine_labels=fine, mode="cap_ward")["pred"]
    own_f, own_p = owners(fine, y, c), owners(pred, y, c)
    tiers = mt.make_mmf_tiers(counts, k)
    tier = {}
    for name, ids in tiers.items():
        if "few" in name or "med" in name or "head" in name:
            for j in np.asarray(ids).tolist():
                if j >= k:
                    tier[int(j)] = name.split("_")[-1]
    present = np.unique(y)
    mu = np.stack([x[y == j].mean(0) for j in present])
    near = present[np.argmax(x @ mu.T - 0.5 * (mu ** 2).sum(1)[None], axis=1)]
    final_owned, fine_owned = set(own_p[own_p >= 0].tolist()), set(own_f[own_f >= 0].tolist())
    rows = []
    for j in present[present >= k]:
        m = y == j
        o = own_p[pred[m]]
        r = {"class": int(j), "n_train": int(counts[j]), "tier": tier.get(int(j), "?"), "n_split": int(m.sum()),
             "starved": int(j not in final_owned), "owns_fine": int(j in fine_owned),
             "dest_own": float((o == j).mean()), "dest_known": float(((o >= 0) & (o < k)).mean()), "dest_novel": float(((o >= k) & (o != j)).mean()),
             "orc": float((near[m] == j).mean()), "merged_into": ""}
        if r["starved"] and r["owns_fine"]:
            fc = np.where(own_f == j)[0]
            ins = [own_p[np.bincount(pred[fine == f]).argmax()] for f in fc]
            r["merged_into"] = "known" if sum(1 for q in ins if 0 <= q < k) * 2 >= len(ins) else "novel"
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--roots", required=True)
    ap.add_argument("--out", default="report_r7b")
    ap.add_argument("--sets", default="air,cars,cub")
    ap.add_argument("--arms", default="base,ood,oodm,agree")
    ap.add_argument("--seed", type=int, default=0, help="k-means seed (the scorer averages seeds 0,1,2; one is enough here)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.work).resolve()))
    sys.path.insert(0, str(HERE))
    from score_r7 import find_runs, name
    from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev, metrics as mt
    sets, arms = a.sets.split(","), a.arms.split(",")
    plan = {(t, arm, s): name(t, arm, s) for t in sets for arm in arms for s in range(3 if t in ("cub", "c100") else 5)}
    found = find_runs([Path(r.strip()) for r in a.roots.split(";") if r.strip()], set(plan.values()))
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for (t, arm, s), run in sorted(plan.items()):
        if run not in found:
            print(f"[MISSING] {run}", flush=True)
            continue
        with np.load(found[run] / "final_features.npz") as z:
            d = {q: z[q] for q in z.files}
        k, c = int(d["num_known"]), int(d["num_classes"])
        xl, yl = ev.l2_norm(d["x_lab"]), d["y_lab"].astype(np.int64)
        counts = np.bincount(np.concatenate([yl, d["y_du"].astype(np.int64)]), minlength=c)
        for split, xn, yn in (("Test", "x_test", "y_test"), ("D_U", "x_du", "y_du")):
            for r in one_split(ev, ebp, mt, ev.l2_norm(d[xn]), d[yn].astype(np.int64), xl, yl, k, c, counts, a.seed):
                allrows.append({"set": t, "arm": arm, "seed": s, "split": split, **r})
        print(f"[OK] {run}", flush=True)
    with open(out / "per_class.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)

    md = ["# Step 7b: where starved Novel classes are lost (RAW+CW, k-means seed %d)" % a.seed,
          "starved % = Novel classes owning no final cluster. lost in merge = owned a fine cluster (2C) but no final one; "
          "no fine = owned not even a fine cluster. dest = where the images of starved classes go. orc = nearest true class mean.",
          "", "| set | split | arm | seeds | starved % | lost in merge % | no fine % | merged into Known % | starved in few tier % | "
          "starved dest Known % | starved dest other Novel % | orc starved | orc not starved |", "|" + "---|" * 13]
    for t in sets:
        for split in ("Test", "D_U"):
            for arm in arms:
                per = []
                for s in range(5):
                    R = [r for r in allrows if r["set"] == t and r["arm"] == arm and r["seed"] == s and r["split"] == split]
                    if not R:
                        continue
                    st = [r for r in R if r["starved"]]
                    ns = [r for r in R if not r["starved"]]
                    lm = [r for r in st if r["owns_fine"]]
                    f = lambda xs, key: float(np.mean([x[key] for x in xs])) if xs else float("nan")
                    per.append([100 * len(st) / len(R), 100 * len(lm) / len(R), 100 * (len(st) - len(lm)) / len(R),
                                100 * np.mean([r["merged_into"] == "known" for r in lm]) if lm else float("nan"),
                                100 * np.mean([r["tier"] == "few" for r in st]) if st else float("nan"),
                                100 * f(st, "dest_known"), 100 * f(st, "dest_novel"), 100 * f(st, "orc"), 100 * f(ns, "orc")])
                if per:
                    v = np.nanmean(np.array(per), 0)
                    md.append(f"| {t} | {split} | {arm} | {len(per)} | " + " | ".join(f"{x:.1f}" for x in v) + " |")
    text = "\n".join(md) + "\n"
    (out / "chan_doan_doi_tam.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
