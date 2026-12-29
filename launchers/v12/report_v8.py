"""Paired report: new runs against the SW-GCD baselines that already exist. CPU only, a few minutes. Labels are used for scoring only.
  python report_v8.py --work <v8c/worktree_v8> --base <.../evidence/modal_bacon_v2> [--new <folder with the new runs>]
                      [--pattern bacon_v2_air_s{s}_100ep_swgcd_a0] [--new_pattern v8_air_s{s}_100ep_pe06_ood] [--seeds 0,1,2] --out report_v8
Without --new it only scores the baselines (use it first, to check that this machine gives the numbers in the request file).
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

COLS = ["All", "Old", "New", "uFew", "kFew", "N->K", "N->N'", "K->N", "share N->K", "share N->N'", "share Known", "starved", "micro All"]
SHOW = ["All", "Old", "New", "uFew", "N->K", "N->N'", "starved"]


def score(m, y, p, k, c, counts):
    e = m.evaluate_predictions(y, p, c, k, counts)
    q, _ = m.hungarian_match(y, p)
    nv, bad = y >= k, q != y
    nk = nv & (q >= 0) & (q < k)
    nn = nv & bad & ~nk
    tot = max(int(bad.sum()), 1)
    tab = np.zeros((int(p.max()) + 1, c))
    np.add.at(tab, (p, y), 1)
    owner = set(tab[tab.sum(1) > 0].argmax(1).tolist())
    novel = [j for j in np.unique(y) if j >= k]
    return {
        "All": e["macro_all"], "Old": e["macro_old"], "New": e["macro_new"], "uFew": e["u_few"], "kFew": e["k_few"],
        "N->K": 100.0 * nk.sum() / nv.sum(), "N->N'": 100.0 * nn.sum() / nv.sum(), "K->N": e["expel_kn2nov"],
        "share N->K": 100.0 * nk.sum() / tot, "share N->N'": 100.0 * nn.sum() / tot, "share Known": 100.0 * (bad & ~nv).sum() / tot,
        "starved": 100.0 * np.mean([j not in owner for j in novel]), "micro All": e["micro_all"],
    }


def score_run(mods, path, km_seeds):
    with np.load(path) as z:
        return score_feats(mods, {n: z[n] for n in z.files}, km_seeds)


def score_feats(mods, d, km_seeds):
    ev, ebp, m = mods
    k, c = int(d["num_known"]), int(d["num_classes"])
    xl, xu, xt = (ev.l2_norm(d[n]) for n in ("x_lab", "x_du", "x_test"))
    yl, yu, yt = (d[n].astype(np.int64) for n in ("y_lab", "y_du", "y_test"))
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    f = ev.SpectralOpenWorldFilter(mode="wiener", shrinkage="oas", gamma_floor=1.0, wiener_p=0.5).fit(xl, yl, xu)
    out = []
    for split, x, y, lg in (("Test", xt, yt, d.get("logits_test")), ("D_U", xu, yu, d.get("logits_du"))):
        if lg is not None:
            out.append((split, "HEAD", score(m, y, lg.argmax(1).astype(np.int64), k, c, counts)))
        for name, a, b in (("RAW", x, xl), ("PLDA", f.transform(x), f.transform(xl))):
            r = {"KM": [], "CW": []}
            for s in km_seeds:
                r["KM"].append(score(m, y, ev.run_greedy_kmeans_gpu(a, c, seed=s), k, c, counts))
                fine = ev.run_greedy_kmeans_gpu(a, min(len(a), 2 * c), seed=s)
                r["CW"].append(score(m, y, ebp.eb_ward_merge(a, c, xl=b, yl=yl, fine_labels=fine, mode="cap_ward")["pred"], k, c, counts))
            for t, v in r.items():
                out.append((split, f"{name}+{t}", {q: float(np.mean([w[q] for w in v])) for q in COLS}))
    return out


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--new", default="")
    p.add_argument("--pattern", default="bacon_v2_air_s{s}_100ep_swgcd_a0")
    p.add_argument("--new_pattern", default="v8_air_s{s}_100ep_pe06_ood")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--km_seeds", default="0,1,2")
    p.add_argument("--out", default="report_v8")
    p.add_argument("--no_rule", action="store_true", help="for ablations: print the differences without the pilot verdict")
    a = p.parse_args()
    out = Path(a.out).resolve()
    base, new = Path(a.base).resolve(), Path(a.new).resolve() if a.new else None
    sys.path.insert(0, str(Path(a.work).resolve()))
    from sowf_a6000 import ebward_plugin, eval_suite, metrics
    mods = (eval_suite, ebward_plugin, metrics)
    seeds, km = [int(s) for s in a.seeds.split(",")], [int(s) for s in a.km_seeds.split(",")]

    res, rows = {}, []
    for arm, root, pat in (("base", base, a.pattern), ("new", new, a.new_pattern)):
        for s in seeds if root else []:
            f = root / pat.replace("{s}", str(s)) / "final_features.npz"
            if not f.is_file():
                print(f"[MISSING] {f}", flush=True)
                continue
            for split, scorer, v in score_run(mods, f, km):
                res[arm, s, split, scorer] = v
                rows.append({"arm": arm, "run": f.parent.name, "seed": s, "split": split, "scorer": scorer, **{q: round(v[q], 2) for q in COLS}})
            print(f"[OK] {arm} seed {s}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "all_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = ["# Report v8", "Macro accuracy (%). N->K and N->N' are % of Novel images; starved is % of Novel classes that are the majority of no cluster."]
    keys = [(sp, sc) for sp in ("Test", "D_U") for sc in ("HEAD", "RAW+KM", "RAW+CW", "PLDA+KM", "PLDA+CW")]
    for arm in ("base", "new"):
        t = []
        for sp, sc in keys:
            v = [res[arm, s, sp, sc] for s in seeds if (arm, s, sp, sc) in res]
            if v:
                t.append([sp, sc, len(v)] + [f"{np.mean([x[q] for x in v]):.2f}" for q in COLS])
        if t:
            md += [f"\n## {arm}, mean over seeds", table(t, ["split", "scorer", "seeds"] + COLS)]
    pairs = [s for s in seeds if ("base", s, "Test", "RAW+CW") in res and ("new", s, "Test", "RAW+CW") in res]
    if pairs:
        t = []
        for sp, sc in keys:
            r = [sp, sc]
            for q in SHOW:
                d = [res["new", s, sp, sc][q] - res["base", s, sp, sc][q] for s in pairs if ("new", s, sp, sc) in res and ("base", s, sp, sc) in res]
                r.append(f"{np.mean(d):+.2f} (" + ", ".join(f"{x:+.1f}" for x in d) + ")" if d else "-")
            t.append(r)
        md += [f"\n## new minus base, mean (each seed {pairs})", table(t, ["split", "scorer"] + SHOW)]
        g = lambda sp, q: float(np.mean([res["new", s, sp, "RAW+CW"][q] - res["base", s, sp, "RAW+CW"][q] for s in pairs]))
        pos = sum(res["new", s, "Test", "RAW+CW"]["All"] > res["base", s, "Test", "RAW+CW"]["All"] for s in pairs)
        te, du, nkt, nku = g("Test", "All"), g("D_U", "All"), g("Test", "N->K"), g("D_U", "N->K")
        go = len(pairs) >= 3 and te >= 1.0 and pos >= 2 and du >= 1.0 and nkt <= 1.0 and nku <= 1.0
        stop = te <= -0.5 or (nkt > 2.0 and nku > 2.0)
        aim = te >= 0.0 and nkt <= -2.0 and nku <= -2.0
        md += ["\n## Rule fixed before the run (RAW+CW)", f"Test All {te:+.2f} ({pos}/{len(pairs)} seeds up), D_U All {du:+.2f}, N->K Test {nkt:+.2f}, D_U {nku:+.2f}"]
        if not a.no_rule:
            md += ["Verdict: " + ("PASS" if go else "FAIL" if stop else "N->K TARGET MET, not a pass" if aim else "UNCLEAR, stop and report")]
    text = "\n".join(md) + "\n"
    (out / "report_v8.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
