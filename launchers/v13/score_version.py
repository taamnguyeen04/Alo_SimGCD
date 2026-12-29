"""Which version is the main one: pt9_w30l (locked) or pt11_free (the same with --pe_free 5)? CPU only; labels are used for scoring only.
  python -X utf8 score_version.py            run it in the folder v13, after kernels 15, 16 of step 12 and kernels 13, 14, 17, 18 (--model free, part a) of step 13

Why the question is open again: the early look on Modal (ImageNet-100-LT, seed 0, epoch 60) gave D_U All -5.6 for pt9_w30l and +0.4 for pt11_free.
Rule fixed 2026-12-25, before these runs. It uses only seeds nobody had seen when the question was raised. Every number is the mean of RAW+KM and RAW+CW.
  V1  Aircraft, Cars, CUB, seeds 3 and 4, pt11_free minus BaCon: Test All >= +1.0, D_U All >= +1.0, Test N->K <= 0, D_U N->K <= -3.0
  V2  the same seeds, pt11_free minus pt9_w30l: Test All >= -1.5
  V3  ImageNet-100-LT, seeds 1 and 2 (seed 0 was seen on Modal), epoch 60, pt11_free minus BaCon: Test New > -3.0, Test All > -1.5, D_U All > -3.0
  V4  the same three limits on the second host: ImageNet-100-LT, seeds 0, 1, 2, epoch 60, simgcd_free minus SimGCD (this pair has never been run)
All four hold: pt11_free is proposed as the main version, and Tam and the supervisor decide. Any one fails: pt9_w30l stays, for good. The paper reports both versions either way.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_r7 import METRICS, find_runs, load_cache, save_cache, table  # noqa: E402
from score_r13 import curves  # noqa: E402

import numpy as np  # noqa: E402

SETS, NEW, SC = ("air", "cars", "cub"), (3, 4), ("RAW+KM", "RAW+CW")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=str(HERE / "worktree_v8"))
    p.add_argument("--roots12", default=str(HERE.parent / "v12" / "runs_r12"), help="where kernels 15, 16 of step 12 were fetched")
    p.add_argument("--roots13", default=str(HERE / "runs_r13"))
    p.add_argument("--import_csv", default=str(HERE.parent / "v11" / "report_r11" / "scores_cache.csv"), help="step 11 scores: BaCon and pt9_w30l, seeds 3 and 4")
    p.add_argument("--out", default="report_version")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = load_cache(out / "scores_cache.csv")
    with open(a.import_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if all(r.get(q) not in (None, "") for q in METRICS):
                cache.setdefault((r["run"], r["split"], r["scorer"]), {q: float(r[q]) for q in METRICS})
    free = {(t, s): f"v11_{t}_s{s}_100ep_pt11_free" for t in SETS for s in NEW}
    found = find_runs([Path(a.roots12)], set(free.values()))
    todo = [r for r in sorted(found) if (r, "D_U", "RAW+CW") not in cache]
    if todo:
        sys.path.insert(0, str(Path(a.work).resolve()))
        from report_v8 import score_run
        from sowf_a6000 import ebward_plugin, eval_suite, metrics
        for i, r in enumerate(todo, 1):
            for split, scorer, v in score_run((eval_suite, ebward_plugin, metrics), found[r] / "final_features.npz", [0, 1, 2]):
                cache[r, split, scorer] = v
            save_cache(out / "scores_cache.csv", cache)
            print(f"[scored {i}/{len(todo)}] {r}", flush=True)

    def val(r, sp, q):
        v = [cache.get((r, sp, sc)) for sc in SC]
        return None if None in v else float(np.mean([x[q] for x in v]))

    Q = [("Test", "All"), ("Test", "New"), ("Test", "N->K"), ("Test", "starved"), ("D_U", "All"), ("D_U", "New"), ("D_U", "N->K"), ("D_U", "starved")]
    diff, rows, miss = {}, [], []
    for ref in ("bacon", "pt9_w30l"):
        per = []
        for (t, s), r in free.items():
            b = f"v10_{t}_s{s}_100ep_{ref}"
            d = [None if val(r, *q) is None or val(b, *q) is None else val(r, *q) - val(b, *q) for q in Q]
            if None in d:
                miss.append(f"{r} or {b}")
                continue
            per.append(d)
            rows.append([f"minus {ref}", t, s] + [f"{x:+.1f}" for x in d])
        if per:
            diff[ref] = dict(zip(Q, np.mean(per, 0)))
            rows.append([f"**minus {ref}**", "mean", len(per)] + [f"**{x:+.2f}**" for x in np.mean(per, 0)])
    cv, irows, im = curves([Path(a.roots13)]), [], {}
    col = {"Test New": ("raw_te_km_new", "raw_te_cw_new"), "Test All": ("raw_te_km", "raw_te_cw"), "D_U All": ("raw_du_km_mac", "raw_du_cw_mac")}
    for ours, host in (("pt11_free", "bacon"), ("simgcd_free", "simgcd")):
        for s in (0, 1, 2):
            x, b = (cv.get(f"v13_in100_s{s}_100ep_{arm}", {}).get(60) for arm in (ours, host))
            if not x or not b:
                miss.append(f"ImageNet-100-LT seed {s}, epoch 60 of " + " and ".join(n for n, v in ((ours, x), (host, b)) if not v))
                continue
            im[ours, s] = [float(np.mean([float(x[c]) - float(b[c]) for c in cs])) for cs in col.values()]
            irows.append([f"{ours} minus {host}", s] + [f"{v:+.2f}" for v in im[ours, s]])

    tests, B, W = [], diff.get("bacon"), diff.get("pt9_w30l")
    n3 = len(SETS) * len(NEW)
    done = {ref: sum(r[0] == f"minus {ref}" for r in rows) == n3 for ref in ("bacon", "pt9_w30l")}
    def rule(name, ok, text, full):
        tests.append([name, ("PASS" if ok else "FAIL") if full else "not known yet", text])
    if B:
        rule("V1", B["Test", "All"] >= 1 and B["D_U", "All"] >= 1 and B["Test", "N->K"] <= 0 and B["D_U", "N->K"] <= -3,
             f"Test All {B['Test', 'All']:+.2f} (>= +1), D_U All {B['D_U', 'All']:+.2f} (>= +1), Test N->K {B['Test', 'N->K']:+.2f} (<= 0), D_U N->K {B['D_U', 'N->K']:+.2f} (<= -3)", done["bacon"])
    if W:
        rule("V2", W["Test", "All"] >= -1.5, f"Test All {W['Test', 'All']:+.2f} (>= -1.5)", done["pt9_w30l"])
    for name, ours, seeds in (("V3", "pt11_free", (1, 2)), ("V4", "simgcd_free", (0, 1, 2))):
        have = [im[ours, s] for s in seeds if (ours, s) in im]
        if have:
            n, al, du = np.mean(have, 0)
            rule(name, bool(n > -3 and al > -1.5 and du > -3), f"seeds {', '.join(map(str, seeds))}: Test New {n:+.2f} (> -3), Test All {al:+.2f} (> -1.5), D_U All {du:+.2f} (> -3)", len(have) == len(seeds))
    st = [t[1] for t in tests]
    verdict = "pt9_w30l STAYS (a rule failed)" if "FAIL" in st else "PROPOSE pt11_free to Tam" if st == ["PASS"] * 4 else "NOT KNOWN YET, runs missing"
    md = ["# pt9_w30l or pt11_free", "Mean of RAW+KM and RAW+CW. N->K is % of Novel images; starved is % of Novel classes that are the majority of no cluster.",
          f"\n## Verdict: {verdict}", table(tests, ["rule", "result", "numbers"]), "\nMissing: " + ("; ".join(miss) or "nothing"),
          "\n## Aircraft, Cars, CUB, new seeds, pt11_free minus the other version", table(rows, ["difference", "set", "seed"] + [f"{x} {y}" for x, y in Q]),
          "\n## ImageNet-100-LT, epoch 60", table(irows, ["difference", "seed"] + list(col))]
    text = "\n".join(md) + "\n"
    (out / "report_version.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
