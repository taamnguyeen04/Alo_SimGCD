"""Step 12 (v12) scoring: the tables of the paper. CPU only; labels are used for scoring and diagnosis only. Can be run while kernels are still going.
  python -X utf8 score_r12.py --work worktree_v8 --out report_r12
         --roots "..\\v8f\\runs_r8;..\\v9\\runs_r9;..\\v10\\runs_r10;..\\v11\\runs_r11;runs_r12" --import_csv "..\\v11\\report_r11\\scores_cache.csv"

The model is LOCKED (pt9_w30l). Nothing in this report can change it. Rules fixed 2026-12-25 before the runs; they only decide what the paper may say.
"clear" = the paired mean over the fine-grained sets differs from 0 by more than 2 standard errors.
  P1 OOD gate, 5 seeds, with minus without: "the gate lowers N->K" only if Test N->K is clearly lower with RAW+CW AND RAW+KM, and Test All is not clearly
     lower with either. Otherwise the paper says that the gate has no clear effect.
  P2 SimGCD, 5 seeds: "works on SimGCD" only if Test All, RAW+KM, >= +1.0 pooled, no set below -0.5, and HEAD not below -0.5.
  P3 SimGCD, CIFAR-100-LT, 3 seeds: "holds on CIFAR-100-LT with SimGCD" only if Test All >= 0, Test New >= -1.0 and D_U All >= 0 with RAW+KM.
  P4 Parts of the model (sub-prototypes, Novel slots, D_L anchor, loss weight), 3 seeds, locked minus without: "the part helps" only if Test All is clearly
     higher with RAW+CW and not clearly lower with RAW+KM. "Less starvation" the same way on Test starved.
  P5 "Best on set X" only if the locked method on some host beats BaCon, SimGCD and SelEx there with the same scorer (mean over seeds).
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_r7 import METRICS, PRUNE, env_of, find_runs, load_cache, save_cache, table  # noqa: E402
from score_r11 import centre_oracle  # noqa: E402

PRUNE.update({"_not_scored", "_smoke"})
import numpy as np  # noqa: E402

SETS, S3, S5 = ("air", "cars", "cub"), (0, 1, 2), (0, 1, 2, 3, 4)
LOCK = "pt9_w30l"
PARTS = {"pt12_nomulti": "fine sub-prototypes", "pt11_ns1": "Novel slots x2", "pt9_w30": "D_L anchor", "pt11_w03": "loss weight 0.6 (against 0.3)"}
ARMS = ("bacon", LOCK, "simgcd", "simgcd_pt", "selex", "pt11_nogate", "pt11_free") + tuple(PARTS)
SC = ("RAW+KM", "RAW+CW", "HEAD")


def run_name(t, arm, s):
    if arm == "selex":
        return f"v12_{t}_s{s}_{20 if t == 'c100' else 50}ep_selex"
    if arm.startswith("simgcd"):
        v = "v11" if t == "cub" and s <= 2 else "v12"  # SimGCD with the authors' memax_weight; the step 11 runs had it only on CUB
    elif arm.startswith("pt12"):
        v = "v12"
    elif arm.startswith("pt11"):
        v = "v11"
    elif arm == "pt9_w30":
        v = "v9"
    else:
        v = "v10" if t == "c100" or s > 2 else ("v8f" if arm == "bacon" else "v9")
    return f"{v}_{t}_s{s}_100ep_{arm}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--roots", required=True)
    p.add_argument("--out", default="report_r12")
    p.add_argument("--import_csv", default="")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))
    n_seeds = {"bacon": 5, LOCK: 5, "simgcd": 5, "simgcd_pt": 5, "pt11_nogate": 5, "pt11_free": 5}
    plan = {(t, arm, s): run_name(t, arm, s) for t in SETS for arm in ARMS for s in range(n_seeds.get(arm, 3))}
    plan.update({("c100", arm, s): run_name("c100", arm, s) for arm in ("bacon", LOCK, "simgcd", "simgcd_pt", "selex", "pt11_free", "pt11_ns1") for s in S3})
    found = find_runs([Path(r.strip()) for r in a.roots.split(";") if r.strip()], set(plan.values()))
    with open(out / "runs_found.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "arm", "seed", "run", "path", "env"])
        for (t, arm, s), r in sorted(plan.items()):
            w.writerow([t, arm, s, r, found.get(r, "MISSING"), env_of(found[r]) if r in found else ""])
    miss = sorted(r for r in plan.values() if r not in found)
    print(f"found {len(found)} of {len(plan)} runs", flush=True)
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
    save_cache(out / "scores_cache.csv", cache)

    def val(t, arm, s, sp, sc):
        if arm == "selex" and sc == "HEAD":
            return None  # SelEx has no classifier head
        r = plan.get((t, arm, s))
        return cache.get((r, sp, sc)) if r in found else None

    def diff(x, y, sp, q, sc, seeds, sets=SETS):
        """Paired x - y. Returns mean, standard error (seeds within sets), lowest set mean, number of positive pairs, number of pairs, complete?"""
        per = {t: [val(t, x, s, sp, sc)[q] - val(t, y, s, sp, sc)[q] for s in seeds if val(t, x, s, sp, sc) and val(t, y, s, sp, sc)] for t in sets}
        if any(len(v) < 2 for v in per.values()):
            return None
        m = {t: float(np.mean(v)) for t, v in per.items()}
        se = float(np.sqrt(sum(np.var(v, ddof=1) / len(v) for v in per.values())) / len(sets))
        allv = [z for v in per.values() for z in v]
        return float(np.mean(list(m.values()))), se, min(m.values()), sum(z > 0 for z in allv), len(allv), all(len(v) == len(seeds) for v in per.values())

    pm = lambda d: "-" if d is None else f"{d[0]:+.2f} +- {d[1]:.2f} ({d[3]}/{d[4]})"
    end = lambda *d: "" if all(x is not None and x[5] for x in d) else " NOT FINAL, runs missing."
    clear = lambda d, sign: d is not None and sign * d[0] > 2 * d[1]
    Q = [("Test", "All"), ("Test", "Old"), ("Test", "New"), ("Test", "N->K"), ("Test", "K->N"), ("Test", "N->N'"), ("Test", "uFew"), ("Test", "starved"),
         ("D_U", "All"), ("D_U", "New"), ("D_U", "N->K"), ("D_U", "K->N"), ("D_U", "uFew"), ("D_U", "starved")]
    md = ["# Step 12 report (v12): tables of the paper. Locked model: pt9_w30l. No SW-GCD, no PLDA",
          "N->K and N->N' are % of Novel images, K->N is % of Known images; starved = % of Novel classes that are the majority of no cluster. "
          "Differences: paired by seed, mean +- standard error (positive pairs / pairs). Runs missing: " + (", ".join(miss) or "none")]

    say = []
    te, nk, tek, nkk = (diff(LOCK, "pt11_nogate", "Test", q, sc, S5) for sc in SC[1::-1] for q in ("All", "N->K"))
    ok = clear(nk, -1) and clear(nkk, -1) and not clear(te, -1) and not clear(tek, -1)
    say.append(["P1 OOD gate lowers N->K", "YES" if ok else "NO", f"Test N->K CW {pm(nk)}, KM {pm(nkk)}; Test All CW {pm(te)}, KM {pm(tek)}." + end(te, nk, tek, nkk)])
    k, h = diff("simgcd_pt", "simgcd", "Test", "All", "RAW+KM", S5), diff("simgcd_pt", "simgcd", "Test", "All", "HEAD", S5)
    ok = k is not None and h is not None and k[0] >= 1.0 and k[2] >= -0.5 and h[0] >= -0.5
    say.append(["P2 works on SimGCD", "YES" if ok else "NO", f"Test All KM {pm(k)}, HEAD {pm(h)}; D_U N->K CW {pm(diff('simgcd_pt', 'simgcd', 'D_U', 'N->K', 'RAW+CW', S5))}." + end(k, h)])
    c = [diff("simgcd_pt", "simgcd", sp, q, "RAW+KM", S3, ("c100",)) for sp, q in (("Test", "All"), ("Test", "New"), ("D_U", "All"))]
    ok = all(x is not None for x in c) and c[0][0] >= 0 and c[1][0] >= -1.0 and c[2][0] >= 0
    say.append(["P3 holds on CIFAR-100-LT with SimGCD", "YES" if ok else "NO", f"KM: Test All {pm(c[0])}, Test New {pm(c[1])}, D_U All {pm(c[2])}." + end(*c)])
    for arm, what in PARTS.items():
        x, y, st = (diff(LOCK, arm, "Test", q, sc, S3) for q, sc in (("All", "RAW+CW"), ("All", "RAW+KM"), ("starved", "RAW+CW")))
        say.append([f"P4 {what} help Test All", "YES" if clear(x, 1) and not clear(y, -1) else "NO", f"Test All CW {pm(x)}, KM {pm(y)}." + end(x, y)])
        say.append([f"P4 {what}: less starvation", "YES" if clear(st, -1) else "NO", f"Test starved CW {pm(st)}." + end(st)])
    for x in say:
        if "NOT FINAL" in x[2]:
            x[1] = "not known yet"
    md += ["\n## What the paper may say", table(say, ["claim", "allowed", "numbers"])]

    mean = lambda t, arm, sp, sc, q: [val(t, arm, s, sp, sc)[q] for s in S5 if val(t, arm, s, sp, sc)]
    names = {"bacon": "BaCon", LOCK: "BaCon + ours", "simgcd": "SimGCD", "simgcd_pt": "SimGCD + ours", "selex": "SelEx"}
    for sp in ("Test", "D_U"):
        for sc in SC:
            rows = []
            for arm in ("bacon", "simgcd", "selex", LOCK, "simgcd_pt"):
                row = [names[arm]]
                for t in SETS + ("c100",):
                    v = {q: mean(t, arm, sp, sc, q) for q in ("All", "Old", "New")}
                    row.append(" / ".join(f"{np.mean(v[q]):.1f}" for q in v) + f" (std {np.std(v['All'], ddof=1):.1f}, {len(v['All'])} seeds)" if len(v["All"]) > 1 else "-")
                rows.append(row)
            best = []
            for i, t in enumerate(SETS + ("c100",)):
                b = {arm: np.mean(mean(t, arm, sp, sc, "All")) for arm in names if mean(t, arm, sp, sc, "All")}
                base, our = {x: v for x, v in b.items() if x in ("bacon", "simgcd", "selex")}, {x: v for x, v in b.items() if x in (LOCK, "simgcd_pt")}
                best.append("-" if not base or not our else f"{t}: ours {max(our.values()):.1f} against {names[max(base, key=base.get)]} {max(base.values()):.1f} ({max(our.values()) - max(base.values()):+.1f})")
            md += [f"\n## Main table, {sp}, {sc}: All / Old / New", table(rows, ["method", "Aircraft", "Cars", "CUB", "CIFAR-100-LT"]), "\nP5 best of ours against the best baseline: " + "; ".join(best)]

    pairs = [("BaCon", LOCK, "bacon", S5), ("SimGCD", "simgcd_pt", "simgcd", S5)]
    rows = []
    for host, x, y, seeds in pairs:
        for sc in SC:
            if diff(x, y, "Test", "All", sc, seeds):
                rows.append([host, sc, "3 sets"] + [pm(diff(x, y, sp, q, sc, seeds)) for sp, q in Q])
            for t in SETS + ("c100",):
                if diff(x, y, "Test", "All", sc, seeds, (t,)):
                    rows.append([host, sc, t] + [pm(diff(x, y, sp, q, sc, seeds, (t,))) for sp, q in Q])
    md += ["\n## Ours minus the host", table(rows, ["host", "scorer", "sets"] + [f"{x} {y}" for x, y in Q])]

    rows = []
    for arm in ("pt11_nogate",) + tuple(PARTS):
        for sc in SC[:2]:
            rows.append([arm, sc] + [pm(diff(LOCK, arm, sp, q, sc, S5 if arm == "pt11_nogate" else S3)) for sp, q in Q])
    md += ["\n## Ablation on BaCon: locked model minus the model without the part", table(rows, ["arm", "scorer"] + [f"{x} {y}" for x, y in Q])]

    of, orc = out / "centre_oracle.csv", {}
    for f in (HERE.parent / "v11" / "report_r11" / "centre_oracle.csv", of):
        if f.is_file():
            with open(f, newline="", encoding="utf-8") as fh:
                orc.update({r["run"]: {q: float(r[q]) for q in ("New", "N->K", "N->N'")} for r in csv.DictReader(fh)})
    for (t, arm, s), r in sorted(plan.items()):
        if r in found and r not in orc:
            orc[r] = centre_oracle(found[r] / "final_features.npz")
    with open(of, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "New", "N->K", "N->N'"])
        w.writerows([r, *(f"{v[q]:.4f}" for q in ("New", "N->K", "N->N'"))] for r, v in sorted(orc.items()))
    rows = []
    for t in SETS + ("c100",):
        for arm in ("bacon", LOCK, "pt11_free", "simgcd", "simgcd_pt"):
            o = [orc[plan[t, arm, s]] for s in S5 if (t, arm, s) in plan and plan[t, arm, s] in found]
            if o:
                g = lambda sp, q, sc="RAW+KM": f"{np.mean(mean(t, arm, sp, sc, q)):.1f}"
                rows.append([t, arm, len(o), g("Test", "All"), g("Test", "New"), g("Test", "N->K"), g("Test", "starved"), g("Test", "starved", "RAW+CW"), g("D_U", "All"), g("D_U", "N->K"), f"{np.mean([x['N->K'] for x in o]):.1f}"])
    md += ["\n## Analysis table: the trade-off between N->K and starvation (pt11_free is a variant for analysis, not the method)",
           table(rows, ["set", "arm", "seeds", "Test All KM", "Test New KM", "Test N->K KM", "starved KM", "starved CW", "D_U All KM", "D_U N->K KM", "N->K to the true centres"])]

    rows = []
    for t in SETS + ("c100",):
        for arm in ARMS:
            for sc in SC:
                for sp in ("Test", "D_U"):
                    if mean(t, arm, sp, sc, "All"):
                        rows.append([t, arm, sc, sp, len(mean(t, arm, sp, sc, "All"))] + [f"{np.mean(mean(t, arm, sp, sc, q)):.2f}" for q in ("All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved")])
    md += ["\n## Absolute values, mean over the seeds that exist", table(rows, ["set", "arm", "scorer", "split", "seeds", "All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved"])]
    text = "\n".join(md) + "\n"
    (out / "report_r12.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
