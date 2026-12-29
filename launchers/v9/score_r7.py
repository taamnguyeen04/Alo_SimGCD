"""Step 7 (v8e) scoring and the decision rule fixed before the runs. CPU only. Labels are used for scoring only.
  python score_r7.py --work worktree_v8 --roots "D:\\gcd-hosts\\research_redesign\\evidence\\modal_bacon_v2;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2" --out report_r7
       [--import_csv "<old report folder>\\all_scores.csv;..."]   (reuse scores already computed in steps 4-6, same scorer and k-means seeds)
Finds every run folder by its exact name under the roots (a folder that holds final_features.npz), scores each run once with
report_v8.score_run (HEAD, RAW+KM, RAW+CW, PLDA+KM, PLDA+CW on Test and D_U), keeps the scores in <out>/scores_cache.csv,
then pairs every arm with SW-GCD of the same seed and prints the verdict of rule R7.

Rule R7 (Test, RAW+CW, arm minus SW-GCD of the same seed; a set's number is the mean over its paired seeds;
"pooled" = mean of the three sets Aircraft, Cars, CUB with equal weight):
  R7.1 pooled Test All >= +1.0
  R7.2 no set has Test All below -0.5
  R7.3 pooled Test N->K <= -2.0
  R7.4 pooled D_U All >= 0.0
An arm PASSES if all four hold. ood is judged by the same rule. The model to lock is the PASS arm with the highest pooled Test All;
if two PASS arms are within 0.3, the one with the higher pooled Test uFew. If no arm passes, lock ood.
CIFAR-100 is not part of the rule (it ends later, on Kaggle): it is a check. If the locked arm is below SW-GCD by more than 1.0 on
C100 Test All, tell Tam before locking.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = Path(__file__).resolve().parent
PRUNE = {"data_src", "data_parts", "worktree_v8", "images", "__pycache__", ".git", "build_kaggle_v8", "venv", ".venv", "CUB_200_2011", "cars", "aircraft"}
METRICS = ["All", "Old", "New", "uFew", "kFew", "N->K", "N->N'", "K->N", "share N->K", "share N->N'", "share Known", "starved", "micro All"]
SETS = ("air", "cars", "cub")


def name(t, arm, s):
    """Run folder name of set t, arm, seed s (seeds 0-2 of base, ood and all are the runs of steps 3-6)."""
    old = s <= 2
    if arm == "base":
        if t == "air" and old:
            return f"bacon_v2_air_s{s}_100ep_swgcd_a0"
        if t in ("cars", "cub") and old:
            return f"v8b_{t}_s{s}_100ep_base"
    if arm == "ood" and old and t != "c100":
        return f"v8_air_s{s}_100ep_pe06_ood" if t == "air" else f"v8b_{t}_s{s}_100ep_ood"
    if arm == "all":
        return f"v8_air_s{s}_100ep_pe06_all" if t == "air" else f"v8b_{t}_s{s}_100ep_all"
    return f"v8e_{t}_s{s}_100ep_{arm}"


def find_runs(roots, wanted):
    found, dup = {}, {}
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in PRUNE]
            b = os.path.basename(d)
            if "final_features.npz" in files:
                dirs[:] = []
                if b in wanted:
                    if b in found:
                        dup.setdefault(b, [found[b]]).append(Path(d))
                    else:
                        found[b] = Path(d)
    for b, ps in dup.items():
        ps = sorted(ps, key=str)
        found[b] = ps[0]
        same = len({(q / "final_features.npz").stat().st_size for q in ps}) == 1
        print(f"[DUPLICATE] {b}: using {ps[0]} (also {', '.join(str(q) for q in ps[1:])}; npz sizes {'equal' if same else 'DIFFER, check'})", flush=True)
    return found


def load_cache(path):
    c = {}
    if path.is_file():
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                c[r["run"], r["split"], r["scorer"]] = {q: float(r[q]) for q in METRICS}
    return c


def save_cache(path, c):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "split", "scorer"] + METRICS)
        for (run, sp, sc), v in sorted(c.items()):
            w.writerow([run, sp, sc] + [round(v[q], 4) for q in METRICS])


def curve(d):
    """Last row of epoch_curve.csv (feature quality at the end of training), if the run wrote one."""
    f = d / "epoch_curve.csv"
    if not f.is_file():
        return {}
    with open(f, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    out = {}
    for k in ("raw_te_er", "raw_te_orc", "raw_te_10nn", "raw_te_dsib"):
        try:
            out[k] = float(rows[-1][k])
        except (KeyError, ValueError, TypeError):
            pass
    return out


def env_of(d):
    f = d / "run.log"
    if f.is_file():
        with open(f, encoding="utf-8", errors="replace") as fh:
            for _, line in zip(range(5), fh):
                if line.startswith("[ENV]"):
                    return line.strip()[6:]
    return ""


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--roots", required=True, help="folders to search, separated by ;")
    p.add_argument("--out", default="report_r7")
    p.add_argument("--import_csv", default="", help="all_scores.csv files of earlier report_v8 runs, separated by ;")
    p.add_argument("--km_seeds", default="0,1,2")
    p.add_argument("--no_score", action="store_true", help="only list which runs are found and missing")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))
    sys.path.insert(0, str(HERE))

    main_arms, ref_arms, abl_arms = ("ood", "agree", "oodm", "agreem"), ("all",), ("ood_nocal", "ood_noopen", "all_w03")
    plan = {}
    for t in SETS:
        for s in range(3 if t == "cub" else 5):
            for arm in ("base",) + main_arms + ref_arms + abl_arms:
                if arm in ref_arms and s > 2:
                    continue
                plan[t, arm, s] = name(t, arm, s)
    for s in range(3):
        for arm in ("base",) + main_arms:
            plan["c100", arm, s] = name("c100", arm, s)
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
        with open(f, newline="", encoding="utf-8") as fh:
            n = 0
            for r in csv.DictReader(fh):
                key = (r.get("run"), r.get("split"), r.get("scorer"))
                if None in key or any(r.get(q) in (None, "") for q in METRICS):
                    continue  # an older report without every column: that run is scored again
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
        r = plan.get((t, arm, s))
        return cache.get((r, sp, sc)) if r in found else None

    def deltas(t, arm, sp, sc, q):
        d = []
        for s in range(5):
            x, b = val(t, arm, s, sp, sc), val(t, "base", s, sp, sc)
            if x is not None and b is not None:
                d.append((s, x[q] - b[q]))
        return d

    md = ["# Step 7 report (v8e)", "RAW+CW unless said otherwise. Differences are arm minus SW-GCD of the same seed, in points.",
          "N->K and N->N' are % of Novel images; shares are % of all errors; starved = % of Novel classes that are the majority of no cluster."]
    # absolute numbers
    rows = []
    for t in SETS + ("c100",):
        for arm in ("base",) + main_arms + ref_arms + abl_arms:
            for sp in ("Test", "D_U"):
                v = [val(t, arm, s, sp) for s in range(5)]
                v = [x for x in v if x is not None]
                if v:
                    rows.append([t, arm, sp, len(v)] + [f"{np.mean([x[q] for x in v]):.2f}" for q in ("All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "starved")])
    md += ["\n## Mean over seeds (absolute)", table(rows, ["set", "arm", "split", "seeds", "All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "starved"])]

    keys = [("Test", "All"), ("D_U", "All"), ("Test", "New"), ("Test", "N->K"), ("D_U", "N->K"), ("Test", "N->N'"), ("Test", "uFew"), ("D_U", "uFew"), ("Test", "starved")]
    summary, rows = {}, []
    for arm in main_arms + ref_arms + abl_arms:
        for t in SETS:
            dd = {k: deltas(t, arm, k[0], "RAW+CW", k[1]) for k in keys}
            if not dd[("Test", "All")]:
                continue
            summary[arm, t] = {k: float(np.mean([x for _, x in v])) for k, v in dd.items() if v}
            te = dd[("Test", "All")]
            fq = [curve(found[plan[t, arm, s]]) for s, _ in te]
            fb = [curve(found[plan[t, "base", s]]) for s, _ in te]
            er = [x.get("raw_te_er", np.nan) - y.get("raw_te_er", np.nan) for x, y in zip(fq, fb)]
            rows.append([arm, t, len(te), f"{summary[arm, t][('Test', 'All')]:+.2f} (" + ", ".join(f"s{s} {x:+.1f}" for s, x in te) + ")"]
                        + [f"{summary[arm, t][k]:+.2f}" if k in summary[arm, t] else "-" for k in keys[1:]]
                        + [f"{np.nanmean(er):+.0f}" if np.isfinite(np.nanmean(er)) else "-"])
    md += ["\n## Arm minus SW-GCD, per set (RAW+CW)", table(rows, ["arm", "set", "seeds", "Test All (each seed)"] + [f"{sp} {q}" for sp, q in keys[1:]] + ["ER"])]

    verdict, rows = {}, []
    for arm in main_arms:
        if not all((arm, t) in summary for t in SETS):
            rows.append([arm, "missing sets: " + ",".join(t for t in SETS if (arm, t) not in summary)] + [""] * 7)
            continue
        pool = {k: float(np.mean([summary[arm, t][k] for t in SETS if k in summary[arm, t]])) for k in keys}
        worst = min(summary[arm, t][("Test", "All")] for t in SETS)
        c = [pool[("Test", "All")] >= 1.0, worst >= -0.5, pool[("Test", "N->K")] <= -2.0, pool[("D_U", "All")] >= 0.0]
        verdict[arm] = (all(c), pool)
        rows.append([arm, f"{pool[('Test', 'All')]:+.2f}", f"{worst:+.2f}", f"{pool[('Test', 'N->K')]:+.2f}", f"{pool[('D_U', 'All')]:+.2f}",
                     f"{pool[('Test', 'uFew')]:+.2f}", f"{pool[('Test', 'starved')]:+.2f}", " ".join("yes" if x else "NO" for x in c), "PASS" if all(c) else "fail"])
    md += ["\n## Rule R7 (pooled over Aircraft, Cars, CUB)",
           table(rows, ["arm", "R7.1 Test All", "R7.2 worst set", "R7.3 Test N->K", "R7.4 D_U All", "Test uFew", "Test starved", "R7.1-4", "verdict"])]
    passed = sorted([(v[1][("Test", "All")], v[1][("Test", "uFew")], arm) for arm, v in verdict.items() if v[0]], reverse=True)
    if passed:
        best = passed[0]
        close = [x for x in passed[1:] if best[0] - x[0] <= 0.3]
        if close:
            best = max([best] + close, key=lambda x: x[1])
        lock = best[2]
        md.append(f"\nLOCK: {lock} (PASS arms: {', '.join(x[2] for x in passed)})")
    else:
        lock = "ood"
        md.append("\nLOCK: ood (no arm passed R7)" if verdict else "\nLOCK: not decided, runs missing")

    # other scorers for the fair-measurement rule
    rows = []
    for arm in main_arms:
        for sc in ("HEAD", "RAW+KM", "PLDA+CW"):
            r = [arm, sc]
            for t in SETS:
                d = deltas(t, arm, "Test", sc, "All")
                r.append(f"{np.mean([x for _, x in d]):+.2f}" if d else "-")
            rows.append(r)
    md += ["\n## Test All, arm minus SW-GCD, other scorers", table(rows, ["arm", "scorer"] + list(SETS))]

    # CIFAR-100 check
    rows = []
    for arm in main_arms:
        r = [arm]
        for sp, q in (("Test", "All"), ("D_U", "All"), ("Test", "N->K"), ("Test", "uFew")):
            d = deltas("c100", arm, sp, "RAW+CW", q)
            r.append(f"{np.mean([x for _, x in d]):+.2f} ({len(d)} seeds)" if d else "-")
        rows.append(r)
    md += ["\n## CIFAR-100-LT (Kaggle), check only", table(rows, ["arm", "Test All", "D_U All", "Test N->K", "Test uFew"])]
    d = deltas("c100", lock, "Test", "RAW+CW", "All") if lock else []
    if d and np.mean([x for _, x in d]) < -1.0:
        md.append(f"\nWARNING: the locked arm {lock} is {np.mean([x for _, x in d]):+.2f} on C100 Test All: tell Tam before locking.")

    text = "\n".join(md) + "\n"
    (out / "report_r7.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
