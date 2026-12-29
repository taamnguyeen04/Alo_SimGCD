"""Step 10 (v10) scoring. CPU only; labels are used for scoring only. Can be run while kernels are still going: it scores what is there.
  python -X utf8 score_r10.py --work worktree_v8 --out report_r10
         --roots "D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v8f\\runs_r8;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v9\\runs_r9;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v10\\runs_r10"
         --import_csv "..\\v9\\report_r10\\scores_cache.csv"
Arms: bacon = BaCon alone (step 8, T4); pt9_w30l = prototype loss from epoch 30 + D_L anchor; pt9_w30lj = + mixture gate (step 9);
pt10_rank = pt9_w30l with the gate of both branches by rank, Known side only; pt10_both = pt9_w30l with half of the loss behind the projection.

Rule R10, fixed 2026-12-24 before the runs. Arm minus bacon of the same seed, seeds 0-2, RAW+CW, pooled = mean of Aircraft, Cars, CUB:
  R10.1 Test All >= +1.0   R10.2 no set below -0.5 (Test All)   R10.3 Test N->K <= -2.0   R10.4 D_U All >= 0        (same numbers as R9)
Lock: only arms with 3 seeds that hold R10.1, .2 and .4 can be locked. If some also hold R10.3, the best Test All among those; if none does, the best
Test All. Two arms within 0.5 Test All: the one with the lower Test N->K.
Confirmation (seeds 3 and 4, not used to choose): the locked arm minus bacon must keep Test All >= +1.0 and D_U All >= 0. The paper reports all five
seeds, and each claim below must also hold on the five seeds together.
Claims: "fewer Novel images called Known" only if R10.3 holds. "Known and Novel are told apart better" only if the two-way error, the mean of
Test N->K and Test K->N, is <= -2.0. The numbers are not changed after the runs. CIFAR-100 is a check, not part of the rule.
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

SETS, SEEDS, NEW_SEEDS = ("air", "cars", "cub"), (0, 1, 2), (3, 4)
T4 = ("bacon", "pt9_w30l", "pt9_w30lj", "pt10_rank", "pt10_both")
LOCKABLE = ("pt9_w30l", "pt10_rank", "pt10_both")
C100_ARMS = ("bacon", "pt9_w30l", "pt10_rank", "pt10_both")
Q = [("Test", "All"), ("Test", "Old"), ("Test", "New"), ("Test", "N->K"), ("Test", "K->N"), ("Test", "N->N'"), ("Test", "uFew"), ("Test", "starved"),
     ("D_U", "All"), ("D_U", "New"), ("D_U", "N->K"), ("D_U", "K->N"), ("D_U", "N->N'"), ("D_U", "uFew"), ("D_U", "starved")]


def run_name(t, arm, s):
    if t == "c100":
        return f"v10_c100_s{s}_100ep_{arm}"
    if s in NEW_SEEDS:
        return f"v10_{t}_s{s}_100ep_{arm}"
    return f"v8f_{t}_s{s}_100ep_bacon" if arm == "bacon" else f"{'v9' if arm.startswith('pt9') else 'v10'}_{t}_s{s}_100ep_{arm}"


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
    p.add_argument("--out", default="report_r10")
    p.add_argument("--import_csv", default="")
    p.add_argument("--no_score", action="store_true")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))
    plan = {(t, arm, s): run_name(t, arm, s) for t in SETS for arm in T4 for s in SEEDS}
    plan.update({(t, arm, s): run_name(t, arm, s) for t in SETS for arm in ("bacon",) + LOCKABLE for s in NEW_SEEDS})
    plan.update({("c100", arm, s): run_name("c100", arm, s) for arm in C100_ARMS for s in SEEDS})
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
    md = ["# Step 10 report (v10): gate by rank, loss in two places, CIFAR-100-LT; no SW-GCD, no PLDA",
          "RAW+CW unless said otherwise. N->K and N->N' are % of Novel images, K->N is % of Known images; shares are % of all errors; "
          "starved = % of Novel classes that are the majority of no cluster."]

    # main rule
    lines, ok3, ok4 = [], {}, {}
    for arm in LOCKABLE:
        for sc in ("RAW+CW", "RAW+KM"):
            te, nk, kn, du, nw, st = (pooled(arm, "bacon", sp, q, sc) for sp, q in (("Test", "All"), ("Test", "N->K"), ("Test", "K->N"), ("D_U", "All"), ("Test", "New"), ("Test", "starved")))
            if te is None:
                lines.append([arm, sc] + ["runs missing"] + [""] * 9)
                continue
            c = [te[0] >= 1.0, te[2] >= -0.5, nk[0] <= -2.0, du[0] >= 0.0]
            full = all(n == 3 for n in te[3].values())
            if sc == "RAW+CW" and full:
                if c[0] and c[1] and c[3]:
                    ok3[arm] = (te[0], nk[0], (nk[0] + kn[0]) / 2)
                    if c[2]:
                        ok4[arm] = ok3[arm]
            lines.append([arm, sc, pm(te), fm(te[2]), pm(nk), pm(du), pm(kn), fm((nk[0] + kn[0]) / 2), pm(nw), pm(st), " ".join("yes" if x else "NO" for x in c) + ("" if full else " (seeds missing)"),
                          "/".join(str(n) for n in te[3].values())])
    pool = ok4 or ok3
    done = [x for x in LOCKABLE if (lambda v: v is not None and all(n == 3 for n in v[3].values()))(pooled(x, "bacon", "Test", "All"))]
    if pool:
        top = max(v[0] for v in pool.values())
        lock = min((x for x in pool if pool[x][0] >= top - 0.5), key=lambda x: pool[x][1])
        ver = (f"lock {lock}: Test All {pool[lock][0]:+.2f}, N->K {pool[lock][1]:+.2f}, two-way error {pool[lock][2]:+.2f}. "
               f"Claim on N->K: {'yes' if pool[lock][1] <= -2.0 else 'NO'}. Claim on telling Known from Novel: {'yes' if pool[lock][2] <= -2.0 else 'NO'}.")
    else:
        ver = "no arm with 3 seeds can be locked."
    if len(done) < len(LOCKABLE):
        ver = "NOT FINAL, seeds missing for " + ", ".join(x for x in LOCKABLE if x not in done) + ". So far: " + ver
    md += ["\n## Rule R10: arm minus BaCon, same seed (RAW+CW decides)",
           table(lines, ["arm", "scorer", "R10.1 Test All", "R10.2 worst set", "R10.3 Test N->K", "R10.4 D_U All", "Test K->N", "two-way error", "Test New", "Test starved", "R10.1-4", "seeds air/cars/cub"]), f"\nR10: {ver}"]

    rows = []
    for arm in LOCKABLE:
        for lab, sd in (("3, 4 (confirmation)", NEW_SEEDS), ("0-4 (for the paper)", SEEDS + NEW_SEEDS)):
            for sc in ("RAW+CW", "RAW+KM"):
                if not all(dl(t, arm, "bacon", "Test", "All", sc, NEW_SEEDS) for t in SETS):
                    continue
                P = {(sp, q): pooled(arm, "bacon", sp, q, sc, sd) for sp, q in Q}
                te, nk, kn, du = P["Test", "All"], P["Test", "N->K"], P["Test", "K->N"], P["D_U", "All"]
                v = ("confirmed" if te[0] >= 1.0 and du[0] >= 0 else "NOT CONFIRMED") if sd == NEW_SEEDS else f"N->K claim {'yes' if nk[0] <= -2.0 else 'NO'}, two-way claim {'yes' if (nk[0] + kn[0]) / 2 <= -2.0 else 'NO'}"
                full = all(n == len(sd) for n in te[3].values())
                rows.append([arm, lab, sc, "/".join(str(n) for n in te[3].values()), v + ("" if full else " SO FAR (runs missing)"), fm((nk[0] + kn[0]) / 2)] + [pm(P[x]) for x in Q])
    if rows:
        md += ["\n## Confirmation: arm minus BaCon of the same seed, pooled over the three sets", table(rows, ["arm", "seeds", "scorer", "n air/cars/cub", "verdict", "two-way error"] + head)]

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
    for x, y, lab in (("pt9_w30lj", "pt9_w30l", "mixture gate instead of the D_L margin"), ("pt10_rank", "pt9_w30l", "gate by rank instead of the D_L margin"),
                      ("pt10_both", "pt9_w30l", "loss in two places instead of one")):
        for t in SETS:
            if dl(t, x, y, "Test", "All"):
                rows.append([lab, t, "/".join(str(s) for s, _ in dl(t, x, y, "Test", "All"))] + [fm(float(np.mean([v for _, v in dl(t, x, y, sp, q)]))) for sp, q in Q])
        if pooled(x, y, "Test", "All"):
            rows.append([lab, "pooled", ""] + [pm(pooled(x, y, sp, q)) for sp, q in Q])
    md += ["\n## One change at a time (paired by seed; +- is one standard error)", table(rows, ["change", "set", "seeds"] + head)]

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
                if arm != "bacon" and d30 is not None and abs(d30) > 3:
                    flag.append("DIFFERS BEFORE EPOCH 30, check the run")
                if drop is not None and drop < -5:
                    flag.append("COLLAPSE")
                rows.append([t, s, arm] + [f"{g(e, 'raw_te_orc'):.1f} / {g(e, 'raw_te_cw'):.1f}" if g(e, "raw_te_orc") is not None else "-" for e in (30, 60, 100)] + [fm(d30, 1), fm(drop, 1), ", ".join(flag) or "ok"])
    md += ["\n## Training curves: Test oracle / Test All RAW+CW (3-seed scorer) at epochs 30, 60, 100",
           table(rows, ["set", "seed", "arm", "ep30", "ep60", "ep100", "oracle ep30 minus BaCon", "worst later oracle minus ep30", "check"])]

    rows = []
    for arm in C100_ARMS[1:]:
        for sc in ("RAW+CW", "RAW+KM"):
            te = dl("c100", arm, "bacon", "Test", "All", sc)
            if te:
                rows.append([arm, sc, ", ".join(f"s{s} {v:+.1f}" for s, v in te)] + [fm(float(np.mean([v for _, v in dl("c100", arm, "bacon", sp, q, sc)]))) for sp, q in Q])
    md += ["\n## CIFAR-100-LT (80 Known, IR 50), minus BaCon of the same seed: a check, not part of the rule", table(rows, ["arm", "scorer", "Test All per seed"] + head) if rows else "runs missing"]

    rows = []
    for arm in T4:
        for t in SETS + ("c100",):
            for sp in ("Test", "D_U"):
                v = [val(t, arm, s, sp) for s in SEEDS if (t, arm, s) in plan and val(t, arm, s, sp)]
                if v:
                    rows.append([t, arm, sp, len(v)] + [f"{np.mean([x[q] for x in v]):.2f}" for q in ("All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved")])
    md += ["\n## Absolute values, mean over the seeds that exist", table(rows, ["set", "arm", "split", "seeds", "All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved"])]
    rows = [[arm, sc] + [fm(float(np.mean([v for _, v in dl(t, arm, "bacon", "Test", "All", sc)])) if dl(t, arm, "bacon", "Test", "All", sc) else None) for t in SETS]
            for arm in T4[1:] for sc in ("HEAD", "RAW+KM")]
    md += ["\n## Test All minus BaCon, other scorers", table(rows, ["arm", "scorer"] + list(SETS))]
    text = "\n".join(md) + "\n"
    (out / "report_r10.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
