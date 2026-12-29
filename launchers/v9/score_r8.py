"""Step 8 (v8f) scoring: ProtoTail WITHOUT SW-GCD, and the rule fixed before the runs. CPU only. Labels are used for scoring only.
  python score_r8.py --work ..\\v8e\\worktree_v8 --roots "D:\\gcd-hosts\\research_redesign\\evidence\\modal_bacon_v2;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2"
                     --out report_r8 --import_csv "..\\v8e\\report_r7\\scores_cache.csv"
Uses the scorer of step 7 (score_r7.py, report_v8.score_run: HEAD, RAW+KM, RAW+CW, PLDA+KM, PLDA+CW on Test and D_U); runs already
scored in step 7 are taken from its cache. Seeds 0-2 everywhere.

The advisor keeps PLDA and SW-GCD for another paper, so the candidate model has neither. Cap-Ward stays (Tam, 2026-12-23).
Arms (new runs on Kaggle T4, BaCon host, --srd_weight 0):
  bacon       = BaCon alone
  pt_oodm_raw     = BaCon + ProtoTail (OOD gate + sub-prototypes), NO PLDA (--pe_space raw)  <- rule R8
  pt_oodm_raw_ns2 = the same + Novel slots x2 (--pe_novel_slots 2): the fix for Novel errors (starvation)  <- rule R8b
  pt_allm_raw_ns2 = Novel slots x2 and sub-prototypes, open slot kept, but no OOD gate (pull all): is the gate still needed
  (pt_oodm = PLDA inside and pt_all_raw are scored too if such runs exist; they are not in the step-8 plan.)
Arms of earlier steps (Modal L4, SW-GCD host): sw = SW-GCD, sw_all / sw_ood / sw_oodm = prototype arms on SW-GCD (PLDA inside),
bacon_l4 = BaCon alone on Modal L4 (only to check that T4 and L4 agree).

Rule R8 (Test, RAW+CW, pt_oodm_raw minus bacon of the same seed; a set's number is the mean over seeds 0-2; pooled = mean of Aircraft,
Cars and CUB with equal weight):
  R8.1 pooled Test All >= +1.0      R8.2 no set has Test All below -0.5
  R8.3 pooled Test N->K <= -2.0     R8.4 pooled D_U All >= 0.0
PASS = all four: ProtoTail works on its own, without SW-GCD and without PLDA.
Rule R8b: the same four tests for pt_oodm_raw_ns2. Fix rule F (pt_oodm_raw_ns2 minus pt_oodm_raw, paired, pooled):
  F.1 Test New >= +1.0   F.2 Test All >= 0.0   F.3 D_U All >= 0.0   (Novel slots reduce Novel errors without costing the rest). The same four numbers are also printed with RAW+KM
(standard k-means + Hungarian) and must not contradict RAW+CW in sign.
Reading (printed, not automatic): R8 PASS = ProtoTail without SW-GCD and PLDA is the candidate main model of this paper.
R8 fail = the design must change before writing. SW_adds = pooled Test All of sw_oodm minus pt_oodm_raw (L4 vs T4; compare it with the
T4-L4 gap of BaCon alone) is printed for information only: SW-GCD and PLDA belong to the other paper.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_r7 import METRICS, PRUNE, curve, env_of, find_runs, load_cache, name as name7, save_cache, table  # noqa: E402

PRUNE.add("_not_scored")  # step 8: copies of runs that must not be scored (e.g. a partial Colab seed redone on Kaggle) go in a folder of this name

import numpy as np  # noqa: E402

SETS, SEEDS = ("air", "cars", "cub"), (0, 1, 2)
NEW = ("bacon", "pt_oodm_raw", "pt_oodm_raw_ns2", "pt_allm_raw_ns2", "pt_oodm", "pt_all_raw")
PT = ("pt_oodm_raw", "pt_oodm_raw_ns2", "pt_allm_raw_ns2")
OLD = {"sw": "base", "sw_all": "all", "sw_ood": "ood", "sw_oodm": "oodm"}


def name8(t, arm, s):
    if arm in NEW:
        return f"v8f_{t}_s{s}_100ep_{arm}"
    if arm in OLD:
        return name7(t, OLD[arm], s)
    if arm == "bacon_l4":
        return f"bacon_v2_{t}_s{s}_100ep_plain"
    raise KeyError(arm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--roots", required=True, help="folders to search, separated by ;")
    p.add_argument("--out", default="report_r8")
    p.add_argument("--import_csv", default="", help="scores_cache.csv / all_scores.csv of earlier reports, separated by ;")
    p.add_argument("--km_seeds", default="0,1,2")
    p.add_argument("--no_score", action="store_true", help="only list which runs are found and missing")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))

    arms = NEW + tuple(OLD) + ("bacon_l4",)
    plan = {(t, arm, s): name8(t, arm, s) for t in SETS for arm in arms for s in SEEDS}
    roots = [Path(r.strip()) for r in a.roots.split(";") if r.strip()]
    found = find_runs(roots, set(plan.values()))
    print(f"found {len(found)} of {len(set(plan.values()))} run names", flush=True)
    with open(out / "runs_found.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "arm", "seed", "run", "path", "env"])
        for (t, arm, s), r in sorted(plan.items()):
            w.writerow([t, arm, s, r, found.get(r, "MISSING"), env_of(found[r]) if r in found else ""])
    if a.no_score:
        return

    cache_path = out / "scores_cache.csv"
    cache = load_cache(cache_path)
    for f in [x for x in a.import_csv.split(";") if x.strip()]:
        n = 0
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                key = (r.get("run"), r.get("split"), r.get("scorer"))
                if None in key or any(r.get(q) in (None, "") for q in METRICS):
                    continue
                if key not in cache:
                    cache[key] = {q: float(r[q]) for q in METRICS}
                    n += 1
        print(f"[import] {n} rows from {f}", flush=True)
    km = [int(s) for s in a.km_seeds.split(",")]
    todo = [r for r in sorted(found) if (r, "Test", "RAW+CW") not in cache]
    print(f"{len(found) - len(todo)} runs already scored, {len(todo)} to score", flush=True)
    if todo:
        from report_v8 import score_run
        from sowf_a6000 import ebward_plugin, eval_suite, metrics
        mods = (eval_suite, ebward_plugin, metrics)
    for i, r in enumerate(todo, 1):
        for split, scorer, v in score_run(mods, found[r] / "final_features.npz", km):
            cache[r, split, scorer] = v
        save_cache(cache_path, cache)
        print(f"[scored {i}/{len(todo)}] {r}", flush=True)

    def val(t, arm, s, sp="Test", sc="RAW+CW"):
        r = plan[t, arm, s]
        return cache.get((r, sp, sc)) if r in found else None

    def deltas(t, arm, ref, sp, sc, q):
        d = []
        for s in SEEDS:
            x, b = val(t, arm, s, sp, sc), val(t, ref, s, sp, sc)
            if x is not None and b is not None:
                d.append((s, x[q] - b[q]))
        return d

    def pooled(arm, ref, sp, q, sc="RAW+CW"):
        """Mean over sets of the per-set mean delta, its standard error (paired by seed), the worst set, and seeds per set."""
        per = {t: [x for _, x in deltas(t, arm, ref, sp, sc, q)] for t in SETS}
        if not all(per.values()):
            return None
        m = {t: float(np.mean(v)) for t, v in per.items()}
        se = float(np.sqrt(sum((np.var(v, ddof=1) / len(v)) if len(v) > 1 else np.nan for v in per.values())) / len(SETS))
        return float(np.mean(list(m.values()))), se, min(m.values()), m, {t: len(v) for t, v in per.items()}

    def f2(x):
        return "-" if x is None or not np.isfinite(x) else f"{x:+.2f}"

    md = ["# Step 8 report (v8f): ProtoTail without SW-GCD",
          "RAW+CW unless said otherwise; seeds 0-2. New runs (bacon, pt_*): Kaggle T4 or Colab, one platform per seed. SW-GCD runs: Modal L4 (sw, sw_*).",
          "N->K and N->N' are % of Novel images; shares are % of all errors; starved = % of Novel classes that are the majority of no cluster."]
    rows = []
    for t in SETS:
        for arm in arms:
            for sp in ("Test", "D_U"):
                v = [x for x in (val(t, arm, s, sp) for s in SEEDS) if x is not None]
                if v:
                    rows.append([t, arm, sp, len(v)] + [f"{np.mean([x[q] for x in v]):.2f}" for q in
                                                        ("All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "starved")])
    md += ["\n## Mean over seeds (absolute)", table(rows, ["set", "arm", "split", "seeds", "All", "Old", "New", "uFew", "N->K", "N->N'",
                                                            "share N->K", "share N->N'", "starved"])]

    # platform of the new runs: all arms of one seed must share a GPU kind, or their differences carry the platform gap
    def gpu(r):
        e = env_of(found[r]) if r in found else ""
        return e.split("gpu=", 1)[1].strip() if "gpu=" in e else ("?" if r in found else "missing")
    rows, mixed = [], 0
    for t in SETS:
        for s_ in SEEDS:
            g = [gpu(plan[t, arm, s_]) for arm in ("bacon",) + PT]
            kinds = {x for x in g if x not in ("missing", "?")}
            mixed += len(kinds) > 1
            rows.append([t, s_] + g + ["MIXED" if len(kinds) > 1 else "same"])
    md += ["\n## Platform of the new runs (GPU in run.log)" + (f": {mixed} set/seed cells are MIXED, their paired differences include the platform gap"
                                                             if mixed else ""), table(rows, ["set", "seed", "bacon"] + list(PT) + ["check"])]

    keys = [("Test", "All"), ("D_U", "All"), ("Test", "New"), ("Test", "N->K"), ("D_U", "N->K"), ("Test", "N->N'"), ("Test", "uFew"),
            ("D_U", "uFew"), ("Test", "starved")]
    rows = []
    for arm in PT:
        for t in SETS:
            dd = {k: deltas(t, arm, "bacon", k[0], "RAW+CW", k[1]) for k in keys}
            te = dd[("Test", "All")]
            if not te:
                continue
            er = [curve(found[plan[t, arm, s]]).get("raw_te_er", np.nan) - curve(found[plan[t, "bacon", s]]).get("raw_te_er", np.nan) for s, _ in te]
            rows.append([arm, t, len(te), f"{np.mean([x for _, x in te]):+.2f} (" + ", ".join(f"s{s} {x:+.1f}" for s, x in te) + ")"]
                        + [f"{np.mean([x for _, x in dd[k]]):+.2f}" if dd[k] else "-" for k in keys[1:]]
                        + [f"{np.nanmean(er):+.0f}" if np.isfinite(np.nanmean(er)) else "-"])
    md += ["\n## ProtoTail arms minus BaCon of the same seed, per set (RAW+CW)",
           table(rows, ["arm", "set", "seeds", "Test All (each seed)"] + [f"{sp} {q}" for sp, q in keys[1:]] + ["ER"])]

    rows, verdict, verdict_b = [], None, None
    for sc in ("RAW+CW", "RAW+KM"):
        for arm in PT:
            te, nk, du, uf = (pooled(arm, "bacon", sp, q, sc) for sp, q in (("Test", "All"), ("Test", "N->K"), ("D_U", "All"), ("Test", "uFew")))
            if te is None or nk is None or du is None:
                rows.append([sc, arm, "runs missing"] + [""] * 7)
                continue
            c = [te[0] >= 1.0, te[2] >= -0.5, nk[0] <= -2.0, du[0] >= 0.0]
            main_row = arm in ("pt_oodm_raw", "pt_oodm_raw_ns2") and sc == "RAW+CW"
            if main_row and arm == "pt_oodm_raw":
                verdict = all(c)
            if main_row and arm == "pt_oodm_raw_ns2":
                verdict_b = all(c)
            rows.append([sc, arm, f"{te[0]:+.2f} +- {te[1]:.2f}", f"{te[2]:+.2f}", f"{nk[0]:+.2f}", f"{du[0]:+.2f}", f2(uf[0] if uf else None),
                         " ".join("yes" if x else "NO" for x in c), ("PASS" if all(c) else "fail") + ("" if main_row else " (info)"),
                         "/".join(str(te[4][t]) for t in SETS)])
    md += ["\n## Rules R8 and R8b (pooled over Aircraft, Cars, CUB; arm minus BaCon; RAW+CW decides: R8 = pt_oodm_raw, R8b = pt_oodm_raw_ns2)",
           table(rows, ["scorer", "arm", "R8.1 Test All (+- SE)", "R8.2 worst set", "R8.3 Test N->K", "R8.4 D_U All", "Test uFew", "R8.1-4", "verdict",
                        "seeds air/cars/cub"])]

    # 2x2: host (BaCon, SW-GCD) x ProtoTail (off, on)
    cells = {"BaCon": "bacon", "BaCon + ProtoTail (no PLDA)": "pt_oodm_raw", "BaCon + ProtoTail + Novel slots x2": "pt_oodm_raw_ns2", "SW-GCD": "sw",
             "SW-GCD + ProtoTail (PLDA inside)": "sw_oodm"}
    qs = [("Test", "All"), ("D_U", "All"), ("Test", "N->K"), ("Test", "N->N'"), ("Test", "uFew"), ("Test", "starved")]
    rows = []
    for lab, arm in cells.items():
        for t in SETS + ("pooled",):
            r = [lab, t]
            for sp, q in qs:
                if t == "pooled":
                    v = [np.mean([x[q] for x in (val(u, arm, s, sp) for s in SEEDS) if x is not None] or [np.nan]) for u in SETS]
                    r.append(f"{np.mean(v):.2f}" if np.all(np.isfinite(v)) else "-")
                else:
                    v = [x[q] for x in (val(t, arm, s, sp) for s in SEEDS) if x is not None]
                    r.append(f"{np.mean(v):.2f} ({len(v)})" if v else "-")
            rows.append(r)
    md += ["\n## 2 x 2: host x ProtoTail (absolute, mean over seeds; number of seeds in brackets)",
           table(rows, ["cell", "set"] + [f"{sp} {q}" for sp, q in qs])]
    gains = [("ProtoTail no PLDA on BaCon (paired, T4)", "pt_oodm_raw", "bacon"), ("Novel slots x2 (paired, T4)", "pt_oodm_raw_ns2", "pt_oodm_raw"),
             ("OOD gate given Novel slots (paired, T4)", "pt_oodm_raw_ns2", "pt_allm_raw_ns2"),
             ("ProtoTail on SW-GCD (paired, L4)", "sw_oodm", "sw"), ("SW-GCD without ProtoTail (L4 vs T4)", "sw", "bacon"),
             ("SW_adds = SW-GCD + ProtoTail vs ProtoTail no PLDA (L4 vs T4)", "sw_oodm", "pt_oodm_raw"), ("platform: BaCon L4 minus BaCon T4", "bacon_l4", "bacon")]
    rows, sw_adds = [], None
    for lab, x, y in gains:
        r = [lab]
        for sp, q in qs:
            pq = pooled(x, y, sp, q)
            if pq is None:
                per = [np.mean([d for _, d in deltas(t, x, y, sp, "RAW+CW", q)] or [np.nan]) for t in SETS]
                r.append("sets: " + "/".join(f2(v) for v in per))
            else:
                r.append(f"{pq[0]:+.2f} +- {pq[1]:.2f}")
                if x == "sw_oodm" and y == "pt_oodm_raw" and (sp, q) == ("Test", "All"):
                    sw_adds = pq[0]
        rows.append(r)
    md += ["\n## Gains, pooled (+- SE over seeds; 'sets:' = per-set means when a set has no pair)", table(rows, ["comparison"] + [f"{sp} {q}" for sp, q in qs])]

    # ablation chain on BaCon
    chain = [("bacon", "pt_oodm_raw", "+ ProtoTail (OOD gate, sub-prototypes), no PLDA"), ("pt_oodm_raw", "pt_oodm_raw_ns2", "+ Novel slots x2 (the fix)"),
             ("pt_allm_raw_ns2", "pt_oodm_raw_ns2", "OOD gate, given Novel slots"), ("bacon", "pt_all_raw", "(if run) prototype loss, no OOD"),
             ("pt_oodm_raw", "pt_oodm", "(if run) PLDA inside, reference only")]
    qs2 = [("Test", "All"), ("Test", "New"), ("Test", "N->K"), ("Test", "N->N'"), ("Test", "uFew"), ("D_U", "All"), ("Test", "starved")]
    rows = []
    for ref, arm, lab in chain:
        r = [lab]
        for sp, q in qs2:
            pq = pooled(arm, ref, sp, q)
            r.append(f"{pq[0]:+.2f} +- {pq[1]:.2f}" if pq else "-")
        rows.append(r)
    md += ["\n## Ablation chain on BaCon (each step minus the step before, paired by seed, pooled)", table(rows, ["step"] + [f"{sp} {q}" for sp, q in qs2])]

    # the fix for Novel errors, per set: Novel slots x2 minus the same model without them (paired by seed)
    qs3 = [("Test", "All"), ("Test", "New"), ("Test", "N->K"), ("Test", "N->N'"), ("Test", "share N->K"), ("Test", "share N->N'"), ("Test", "uFew"),
           ("Test", "starved"), ("D_U", "All"), ("D_U", "New"), ("D_U", "N->K"), ("D_U", "N->N'"), ("D_U", "starved")]
    rows = []
    for t in SETS:
        r = [t]
        for sp, q in qs3:
            dd = deltas(t, "pt_oodm_raw_ns2", "pt_oodm_raw", sp, "RAW+CW", q)
            r.append(f"{np.mean([x for _, x in dd]):+.2f} ({len(dd)})" if dd else "-")
        rows.append(r)
    r, fix = ["pooled"], {}
    for sp, q in qs3:
        pq = pooled("pt_oodm_raw_ns2", "pt_oodm_raw", sp, q)
        r.append(f"{pq[0]:+.2f} +- {pq[1]:.2f}" if pq else "-")
        fix[sp, q] = pq[0] if pq else None
    rows.append(r)
    md += ["\n## Fix for Novel errors: Novel slots x2 minus pt_oodm_raw (paired by seed; RAW+CW; seeds in brackets)",
           table(rows, ["set"] + [f"{sp} {q}" for sp, q in qs3])]
    fv = None
    if all(fix.get(k) is not None for k in (("Test", "New"), ("Test", "All"), ("D_U", "All"))):
        fv = fix["Test", "New"] >= 1.0 and fix["Test", "All"] >= 0.0 and fix["D_U", "All"] >= 0.0

    rows = []
    for arm in ("pt_oodm_raw", "pt_oodm_raw_ns2"):
        for sc in ("HEAD", "RAW+KM", "PLDA+CW"):
            rows.append([arm, sc] + [f2(np.mean([x for _, x in deltas(t, arm, "bacon", "Test", sc, "All")] or [np.nan])) for t in SETS])
    md += ["\n## Test All, arm minus BaCon, other scorers", table(rows, ["arm", "scorer"] + list(SETS))]

    if verdict is None:
        md.append("\nR8: not decided, runs missing.")
    else:
        md.append(f"\nR8: {'PASS' if verdict else 'fail'}. SW_adds (pooled Test All, SW-GCD + ProtoTail minus ProtoTail without PLDA) = {f2(sw_adds)}.")
        md.append("Reading: ProtoTail without SW-GCD and PLDA clears the bar on BaCon: candidate main model of this paper." if verdict else
                  "Reading: without SW-GCD and PLDA, ProtoTail does not clear the bar: the design must change before writing.")
        md.append("SW_adds is information only (SW-GCD and PLDA are kept for the other paper).")
    md.append("R8b (pt_oodm_raw_ns2 vs BaCon): " + ("not decided, runs missing." if verdict_b is None else ("PASS" if verdict_b else "fail") + "."))
    md.append("Fix rule F (Novel slots vs pt_oodm_raw: Test New >= +1, Test All >= 0, D_U All >= 0): "
              + ("not decided, runs missing." if fv is None else ("PASS: Novel slots reduce Novel errors, keep them." if fv else "fail: Novel slots do not fix Novel errors.")))
    text = "\n".join(md) + "\n"
    (out / "report_r8.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
