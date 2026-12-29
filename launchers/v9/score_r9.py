"""Step 9 (v9) scoring. CPU only; labels are used for scoring only. Can be run while kernels are still going: it scores what is there.
  python -X utf8 score_r9.py --work worktree_v8 --roots "D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v8f\\runs_r8;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v9\\runs_r9;D:\\gcd-hosts\\research_redesign\\evidence\\modal_bacon_v2"
                             --out report_r9 --import_csv "..\\v8f\\report_r8\\scores_cache.csv"
Arms: bacon = BaCon alone (step 8, T4); ns2_ep0 = pt_oodm_raw_ns2 of step 8 (loss from epoch 0); pt9_w30 = the same loss from epoch 30;
pt9_w30l = + D_L images held at their own Known prototype; pt9_w30lj = + Known/Novel gate made by both branches (MAIN ARM);
pt9_w30ljp = the main arm with the loss behind the projection head; pt9_w10lj / pt9_w50lj = main arm from epoch 10 / 50 (Modal L4).

Rule R9, fixed before the runs: pt9_w30lj minus bacon of the same seed, seeds 0-2, Test RAW+CW, pooled = mean of Aircraft, Cars, CUB:
  R9.1 pooled Test All >= +1.0   R9.2 no set below -0.5   R9.3 pooled Test N->K <= -2.0   R9.4 pooled D_U All >= 0
Everything else is a diagnosis on seed 0 and decides nothing alone.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_r7 import METRICS, PRUNE, env_of, find_runs, load_cache, save_cache, table  # noqa: E402

PRUNE.update({"_not_scored", "_smoke"})
import numpy as np  # noqa: E402

SETS, SEEDS, MAIN = ("air", "cars", "cub"), (0, 1, 2), "pt9_w30lj"
T4 = ("bacon", "ns2_ep0", "pt9_w30", "pt9_w30l", "pt9_w30lj", "pt9_w30ljp")
L4 = ("bacon_l4", "pt9_w10lj", "pt9_w50lj")
Q = [("Test", "All"), ("Test", "Old"), ("Test", "New"), ("Test", "N->K"), ("Test", "N->N'"), ("Test", "uFew"), ("Test", "starved"),
     ("D_U", "All"), ("D_U", "New"), ("D_U", "N->K"), ("D_U", "N->N'"), ("D_U", "uFew"), ("D_U", "starved")]


def run_name(t, arm, s):
    return {"bacon": f"v8f_{t}_s{s}_100ep_bacon", "ns2_ep0": f"v8f_{t}_s{s}_100ep_pt_oodm_raw_ns2", "bacon_l4": f"bacon_v2_{t}_s{s}_100ep_plain"}.get(arm, f"v9_{t}_s{s}_100ep_{arm}")


def milestones(d):
    f = d / "epoch_curve.csv"
    if not f.is_file():
        return {}
    with open(f, newline="", encoding="utf-8") as fh:
        return {int(float(r["epoch"])): {k: float(r[k]) for k in ("raw_te_orc", "raw_te_cw", "raw_te_cw_new", "raw_du_cw_mic") if r.get(k)} for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--out", default="report_r9")
    p.add_argument("--import_csv", default="")
    p.add_argument("--no_score", action="store_true")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))
    plan = {(t, arm, s): run_name(t, arm, s) for t in SETS for arm in T4 + L4 for s in SEEDS}
    found = find_runs([Path(r.strip()) for r in a.roots.split(";") if r.strip()], set(plan.values()))
    with open(out / "runs_found.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "arm", "seed", "run", "path", "env"])
        for (t, arm, s), r in sorted(plan.items()):
            w.writerow([t, arm, s, r, found.get(r, "MISSING"), env_of(found[r]) if r in found else ""])
    print(f"found {len(found)} of {len(plan)} run names (not all are planned), see runs_found.csv", flush=True)
    if a.no_score:
        return
    cache = load_cache(out / "scores_cache.csv")
    for f in [x for x in a.import_csv.split(";") if x.strip()]:
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if all(r.get(q) not in (None, "") for q in METRICS):
                    cache.setdefault((r["run"], r["split"], r["scorer"]), {q: float(r[q]) for q in METRICS})
    todo = [r for r in sorted(found) if (r, "Test", "RAW+CW") not in cache]
    print(f"{len(found) - len(todo)} runs already scored, {len(todo)} to score", flush=True)
    if todo:
        from report_v8 import score_run
        from sowf_a6000 import ebward_plugin, eval_suite, metrics
        for i, r in enumerate(todo, 1):
            for split, scorer, v in score_run((eval_suite, ebward_plugin, metrics), found[r] / "final_features.npz", [0, 1, 2]):
                cache[r, split, scorer] = v
            save_cache(out / "scores_cache.csv", cache)
            print(f"[scored {i}/{len(todo)}] {r}", flush=True)

    def val(t, arm, s, sp, sc="RAW+CW"):
        r = plan[t, arm, s]
        return cache.get((r, sp, sc)) if r in found else None

    def dl(t, x, y, sp, q, sc="RAW+CW", seeds=SEEDS):
        return [(s, val(t, x, s, sp, sc)[q] - val(t, y, s, sp, sc)[q]) for s in seeds if val(t, x, s, sp, sc) and val(t, y, s, sp, sc)]

    def pooled(x, y, sp, q, sc="RAW+CW", seeds=SEEDS):
        per = {t: [v for _, v in dl(t, x, y, sp, q, sc, seeds)] for t in SETS}
        if not all(per.values()):
            return None
        m = {t: float(np.mean(v)) for t, v in per.items()}
        se = float(np.sqrt(sum(np.var(v, ddof=1) / len(v) for v in per.values())) / len(SETS)) if all(len(v) > 1 for v in per.values()) else None
        return float(np.mean(list(m.values()))), se, min(m.values()), {t: len(v) for t, v in per.items()}

    fm = lambda v, d=2: "-" if v is None else f"{v:+.{d}f}"
    pm = lambda x: "-" if x is None else f"{x[0]:+.2f}" + (f" +- {x[1]:.2f}" if x[1] is not None else "")
    head = [f"{sp} {q}" for sp, q in Q]
    md = ["# Step 9 report (v9): prototype loss after 30 epochs of BaCon, no SW-GCD, no PLDA",
          "RAW+CW unless said otherwise. N->K and N->N' are % of Novel images; shares are % of all errors; starved = % of Novel classes that are the majority of no cluster."]

    # main rule
    lines, ver = [], "not decided"
    for sc in ("RAW+CW", "RAW+KM"):
        te, nk, du, nw = (pooled(MAIN, "bacon", sp, q, sc) for sp, q in (("Test", "All"), ("Test", "N->K"), ("D_U", "All"), ("Test", "New")))
        if te is None:
            lines.append([sc] + ["runs missing"] + [""] * 6)
            continue
        c = [te[0] >= 1.0, te[2] >= -0.5, nk[0] <= -2.0, du[0] >= 0.0]
        full = all(n == 3 for n in te[3].values())
        if sc == "RAW+CW":
            ver = ("PASS" if all(c) else "fail") + ("" if full else " SO FAR (seeds missing, not final)")
        lines.append([sc, pm(te), fm(te[2]), pm(nk), pm(du), pm(nw), " ".join("yes" if x else "NO" for x in c), "/".join(str(n) for n in te[3].values())])
    md += ["\n## Rule R9: pt9_w30lj minus BaCon, same seed (RAW+CW decides)",
           table(lines, ["scorer", "R9.1 Test All", "R9.2 worst set", "R9.3 Test N->K", "R9.4 D_U All", "Test New", "R9.1-4", "seeds air/cars/cub"]), f"\nR9: {ver}."]

    rows = []
    for arm in T4[1:]:
        for t in SETS:
            te = dl(t, arm, "bacon", "Test", "All")
            if te:
                rows.append([arm, t, ", ".join(f"s{s} {v:+.1f}" for s, v in te)] + [fm(float(np.mean([v for _, v in dl(t, arm, "bacon", sp, q)]))) for sp, q in Q])
        if pooled(arm, "bacon", "Test", "All"):
            rows.append([arm, "pooled", ""] + [pm(pooled(arm, "bacon", sp, q)) for sp, q in Q])
    md += ["\n## Every arm minus BaCon of the same seed", table(rows, ["arm", "set", "Test All per seed"] + head)]

    rows = []
    for x, y, lab in (("pt9_w30", "ns2_ep0", "start at epoch 30 instead of 0"), ("pt9_w30l", "pt9_w30", "+ D_L anchor"), ("pt9_w30lj", "pt9_w30l", "+ gate from both branches"),
                      ("pt9_w30ljp", "pt9_w30lj", "loss behind the projection head")):
        for t in SETS:
            if dl(t, x, y, "Test", "All"):
                rows.append([lab, t, "/".join(str(s) for s, _ in dl(t, x, y, "Test", "All"))] + [fm(float(np.mean([v for _, v in dl(t, x, y, sp, q)]))) for sp, q in Q])
        if pooled(x, y, "Test", "All"):
            rows.append([lab, "pooled", ""] + [pm(pooled(x, y, sp, q)) for sp, q in Q])
    md += ["\n## One change at a time (paired by seed; one seed = a hint, not proof)", table(rows, ["change", "set", "seeds"] + head)]

    # training curves: identical to BaCon before the loss starts, and no collapse after it
    rows = []
    for t in SETS:
        for s in SEEDS:
            for arm in T4:
                r = plan[t, arm, s]
                m = milestones(found[r]) if r in found else {}
                if not m:
                    continue
                b = milestones(found[plan[t, "bacon", s]]) if plan[t, "bacon", s] in found else {}
                g = lambda e, k: m.get(e, {}).get(k)
                d30 = g(30, "raw_te_orc") - b[30]["raw_te_orc"] if 30 in b and g(30, "raw_te_orc") is not None else None
                last = [m[e]["raw_te_orc"] for e in m if e > 30]
                drop = min(last) - g(30, "raw_te_orc") if last and g(30, "raw_te_orc") is not None else None
                flag = []
                if arm.startswith("pt9_w30") and d30 is not None and abs(d30) > 3:
                    flag.append("DIFFERS BEFORE EPOCH 30, check the run")
                if drop is not None and drop < -5:
                    flag.append("COLLAPSE")
                rows.append([t, s, arm] + [f"{g(e, 'raw_te_orc'):.1f} / {g(e, 'raw_te_cw'):.1f}" if g(e, "raw_te_orc") is not None else "-" for e in (30, 60, 100)] + [fm(d30, 1), fm(drop, 1), ", ".join(flag) or "ok"])
    md += ["\n## Training curves: Test oracle / Test All RAW+CW (3-seed scorer) at epochs 30, 60, 100",
           table(rows, ["set", "seed", "arm", "ep30", "ep60", "ep100", "oracle ep30 minus BaCon", "worst later oracle minus ep30", "check"])]

    rows = []
    for t in ("air", "cub"):
        for arm, ref, lab in (("pt9_w10lj", "bacon_l4", "start 10 (L4)"), ("pt9_w30lj", "bacon", "start 30 (T4)"), ("pt9_w50lj", "bacon_l4", "start 50 (L4)")):
            if dl(t, arm, ref, "Test", "All", seeds=(0,)):
                rows.append([t, lab] + [fm(dl(t, arm, ref, sp, q, seeds=(0,))[0][1]) for sp, q in Q])
    md += ["\n## Start epoch of the main arm, seed 0, each against BaCon on the same GPU kind", table(rows, ["set", "start"] + head) if rows else "runs missing"]

    rows = []
    for arm in T4 + L4:
        for t in SETS:
            for sp in ("Test", "D_U"):
                v = [val(t, arm, s, sp) for s in SEEDS if val(t, arm, s, sp)]
                if v:
                    rows.append([t, arm, sp, len(v)] + [f"{np.mean([x[q] for x in v]):.2f}" for q in ("All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "starved")])
    md += ["\n## Absolute values, mean over the seeds that exist", table(rows, ["set", "arm", "split", "seeds", "All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "starved"])]
    rows = [[arm, sc] + [fm(float(np.mean([v for _, v in dl(t, arm, "bacon", "Test", "All", sc)])) if dl(t, arm, "bacon", "Test", "All", sc) else None) for t in SETS]
            for arm in T4[1:] for sc in ("HEAD", "RAW+KM")]
    md += ["\n## Test All minus BaCon, other scorers", table(rows, ["arm", "scorer"] + list(SETS))]
    text = "\n".join(md) + "\n"
    (out / "report_r9.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
