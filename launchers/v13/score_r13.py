"""Step 13 (v13) scoring: ImageNet-100-LT and Herbarium 19. CPU only; labels are used for scoring only. Can be run while kernels are still going.
  python -X utf8 score_r13.py --stop --roots runs_r13                                   the check after part a (seconds; reads epoch_curve.csv only)
  python -X utf8 score_r13.py --work worktree_v8 --roots runs_r13 --out report_r13       the full report of finished runs
  --model free only if kernels 13-20 were built with --model free

The model is fixed before these runs. Nothing in this report can change it. Rules fixed 2026-12-25 before the runs. Differences are ours minus the plain host of the same seed.
  CHECK at 60% (ImageNet-100-LT epoch 60 of 100, Herbarium epoch 30 of 50), for each set and host, 3 seeds, mean of RAW+KM and RAW+CW:
     STOP if Test New <= -3.0 or Test All <= -1.5 or D_U All <= -3.0, or if a run is broken (no score, NaN). Otherwise GO. (On 69 older pairs the difference in Test All at epoch 60
     and at epoch 100 agree: r = 0.94, the change has SD 0.9 and is never above 1.9 points.) A stopped set is reported in the paper as stopped, never left out.
  P6 ImageNet-100-LT, for each host: "works on ImageNet-100-LT" only if Test All >= +1.0 with RAW+KM and >= 0 with RAW+CW, Test New >= -1.0 with both,
     and D_U All >= 0 with both.
  P7 Herbarium 19, for each host: "works on Herbarium 19" only if D_U All >= +1.0 with RAW+KM and >= 0 with RAW+CW, and D_U New >= -1.0 with both.
     Herbarium has no separate test images here: its Test set IS D_U, so there is one table, on D_U.
  P5b "best on this set" only if ours on some host beats BaCon, SimGCD, SelEx and (ImageNet-100-LT) BaCon with the authors' own script, 200 epochs, there with the same scorer (mean over seeds).
"""
import argparse
import csv
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_r7 import METRICS, PRUNE, env_of, find_runs, load_cache, save_cache, table  # noqa: E402
from score_r11 import centre_oracle  # noqa: E402

PRUNE.update({"_not_scored", "_smoke"})
import numpy as np  # noqa: E402

SETS, SEEDS, SC = ("in100", "herb"), (0, 1, 2), ("RAW+KM", "RAW+CW", "HEAD")
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "w30l"
LOCK, SIMP = {"free": ("pt11_free", "simgcd_free"), "w30l": ("pt9_w30l", "simgcd_pt")}[MODEL]
STOP_EP = {"in100": 60, "herb": 30}
FULL = {"in100": "ImageNet-100-LT", "herb": "Herbarium 19"}
NAMES = {"bacon": "BaCon", "simgcd": "SimGCD", "selex": "SelEx", "bacon_orig": "BaCon (authors' script, 200 ep)", LOCK: "BaCon + ours", SIMP: "SimGCD + ours"}
EP = {("in100", "selex"): 20, ("in100", ""): 100, ("herb", "selex"): 50, ("herb", ""): 50}
Q = ("All", "micro All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved")
splits = lambda t: ("Test", "D_U") if t == "in100" else ("D_U",)


def score_one(mods, path, km_seeds=(0, 1, 2)):
    """The same scorers as report_v8.score_feats without the PLDA ones (reserved). Herbarium: Test is D_U, so it is scored once."""
    from report_v8 import COLS, score
    ev, ebp, m = mods
    with np.load(path) as z:
        d = {n: z[n] for n in z.files}
    k, c = int(d["num_known"]), int(d["num_classes"])
    xl, yl, yu = ev.l2_norm(d["x_lab"]), d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    counts, out = np.bincount(np.concatenate([yl, yu]), minlength=c), []
    todo = [("D_U", d["x_du"], yu, d.get("logits_du"))]
    if "x_test" in d and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"])):
        todo.insert(0, ("Test", d["x_test"], d["y_test"].astype(np.int64), d.get("logits_test")))
    for split, x, y, lg in todo:
        x = ev.l2_norm(x)
        if lg is not None:
            out.append((split, "HEAD", score(m, y, lg.argmax(1).astype(np.int64), k, c, counts)))
        r = {"KM": [], "CW": []}
        for s in km_seeds:
            r["KM"].append(score(m, y, ev.run_greedy_kmeans_gpu(x, c, seed=s), k, c, counts))
            fine = ev.run_greedy_kmeans_gpu(x, min(len(x), 2 * c), seed=s)
            r["CW"].append(score(m, y, ebp.eb_ward_merge(x, c, xl=xl, yl=yl, fine_labels=fine, mode="cap_ward")["pred"], k, c, counts))
        for t, v in r.items():
            out.append((split, f"RAW+{t}", {q: float(np.mean([w[q] for w in v])) for q in COLS}))
    return out


def curves(roots):
    """run name -> {epoch: row of epoch_curve.csv}; a run fetched in two parts keeps the longest curve."""
    out = {}
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in PRUNE]
            b = os.path.basename(d)
            if "epoch_curve.csv" in files and b.startswith("v13_") and "_smoke_" not in b:
                with open(Path(d) / "epoch_curve.csv", newline="", encoding="utf-8") as fh:
                    c = {int(float(r["epoch"])): r for r in csv.DictReader(fh)}
                if len(c) > len(out.get(b, {})):
                    out[b] = c
    return out


def check(roots, out):
    """GO or STOP after part a."""
    cv, md, rows, per = curves(roots), ["# Step 13, check at 60% of the epochs", f"Our model: {LOCK} / {SIMP}. Difference = ours minus the same host, same seed, same epoch. "
                                        "STOP if, over 3 seeds, the mean of KM and CW is <= -3.0 for Test New, <= -1.5 for Test All or <= -3.0 for D_U All, or a run is broken."], [], []
    col = {"Test All KM": "raw_te_km", "Test All CW": "raw_te_cw", "Test New KM": "raw_te_km_new", "Test New CW": "raw_te_cw_new", "D_U All KM": "raw_du_km_mac", "D_U All CW": "raw_du_cw_mac",
           "true centres": "raw_te_orc"}
    for t in SETS:
        for host, x, y in (("BaCon", LOCK, "bacon"), ("SimGCD", SIMP, "simgcd")):
            d, note = [], []
            for s in SEEDS:
                a, b = (cv.get(f"v13_{t}_s{s}_{EP[t, '']}ep_{z}", {}).get(STOP_EP[t]) for z in (x, y))
                if not a or not b:
                    note.append(f"seed {s}: no epoch {STOP_EP[t]} of " + " and ".join(n for n, v in ((x, a), (y, b)) if not v))
                    continue
                v = {q: float(a[c]) - float(b[c]) for q, c in col.items()}
                per.append([FULL[t], host, s] + [f"{float(b[c]):.1f} / {float(a[c]):.1f}" for c in col.values()])
                d.append(v)
            if not d:
                rows.append([FULL[t], host, "not known yet", 0] + ["-"] * len(col) + ["; ".join(note)])
                continue
            m = {q: float(np.mean([v[q] for v in d])) for q in col}
            new, al, du = ((m[f"{q} KM"] + m[f"{q} CW"]) / 2 for q in ("Test New", "Test All", "D_U All"))
            bad = any(not np.isfinite(z) for v in d for z in v.values())
            verdict = "STOP" if bad or new <= -3.0 or al <= -1.5 or du <= -3.0 else "GO"
            if len(d) < len(SEEDS) and not bad:
                verdict = f"not known yet ({verdict} so far)"
            rows.append([FULL[t], host, verdict, len(d)] + [f"{m[q]:+.2f}" for q in col] + [f"mean of KM and CW: Test New {new:+.2f}, Test All {al:+.2f}, D_U All {du:+.2f}" + ("; NaN in a run" if bad else "") + ("; " + "; ".join(note) if note else "")])
    md += ["\n## Verdict", table(rows, ["set", "host", "verdict", "seeds"] + list(col) + ["what decided"]),
           "\nHerbarium: Test is D_U. GO = push part b of the same kernels on the same accounts. STOP = do not push part b; report to Tam. Do not change any setting.",
           "\n## Each seed: host / ours", table(per, ["set", "host", "seed"] + list(col))]
    text = "\n".join(md) + "\n"
    (out / "check_r13.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=str(HERE / "worktree_v8"))
    p.add_argument("--roots", required=True)
    p.add_argument("--out", default="report_r13")
    p.add_argument("--model", default="w30l", choices=["w30l", "free"])
    p.add_argument("--stop", action="store_true", help="the check after part a")
    a = p.parse_args()
    if a.stop:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        return check([Path(r.strip()) for r in a.roots.split(";") if r.strip()], Path(a.out).resolve())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))
    plan = {(t, arm, s): f"v13_{t}_s{s}_{EP[t, 'selex' if arm == 'selex' else '']}ep_{arm}" for t in SETS for arm in NAMES for s in SEEDS if arm != "bacon_orig"}
    plan.update({("in100", "bacon_orig", s): f"v13_in100_s{s}_200ep_bacon_orig" for s in SEEDS})
    old0 = "bacon_orig_v2_in100_s0_200ep_plain"  # the same settings, run on 23 December
    found = find_runs([Path(r.strip()) for r in a.roots.split(";") if r.strip()], set(plan.values()) | {old0})
    if plan["in100", "bacon_orig", 0] not in found and old0 in found:
        plan["in100", "bacon_orig", 0] = old0
    found = {r: d for r, d in found.items() if r in plan.values()}
    with open(out / "runs_found.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "arm", "seed", "run", "path", "env"])
        for (t, arm, s), r in sorted(plan.items()):
            w.writerow([t, arm, s, r, found.get(r, "MISSING"), env_of(found[r]) if r in found else ""])
    miss = sorted(r for r in plan.values() if r not in found)
    cache = load_cache(out / "scores_cache.csv")
    todo = [r for r in sorted(found) if (r, "D_U", "RAW+CW") not in cache]
    print(f"found {len(found)} of {len(plan)} runs, {len(todo)} to score", flush=True)
    if todo:
        from sowf_a6000 import ebward_plugin, eval_suite, metrics
        for i, r in enumerate(todo, 1):
            for split, scorer, v in score_one((eval_suite, ebward_plugin, metrics), found[r] / "final_features.npz"):
                cache[r, split, scorer] = v
            save_cache(out / "scores_cache.csv", cache)
            print(f"[scored {i}/{len(todo)}] {r}", flush=True)

    def val(t, arm, s, sp, sc):
        r = plan.get((t, arm, s))
        return cache.get((r, sp, sc)) if r in found and not (arm == "selex" and sc == "HEAD") else None  # SelEx has no classifier head

    vals = lambda t, arm, sp, sc, q: [val(t, arm, s, sp, sc)[q] for s in SEEDS if val(t, arm, s, sp, sc)]

    def diff(t, x, y, sp, q, sc):
        """Paired x - y: mean, standard error, positive pairs, pairs."""
        d = [val(t, x, s, sp, sc)[q] - val(t, y, s, sp, sc)[q] for s in SEEDS if val(t, x, s, sp, sc) and val(t, y, s, sp, sc)]
        return (float(np.mean(d)), float(np.std(d, ddof=1) / len(d) ** 0.5) if len(d) > 1 else float("nan"), sum(z > 0 for z in d), len(d)) if d else None

    pm = lambda d: "-" if d is None else f"{d[0]:+.2f} +- {d[1]:.2f} ({d[2]}/{d[3]})"
    md = ["# Step 13 report (v13): ImageNet-100-LT and Herbarium 19. No SW-GCD, no PLDA", f"Our model: {LOCK} on BaCon, {SIMP} on SimGCD.",
          "All, Old, New are class means (macro); micro All counts every image once. N->K and N->N' are % of Novel images, K->N is % of Known images, shares are % of all errors; "
          "starved = % of Novel classes that are the majority of no cluster. Differences: paired by seed, mean +- standard error (positive pairs / pairs).",
          "**Herbarium 19: Test is D_U** (the Kaggle copy has no usable separate test images), so it has one table, on D_U. 50 epochs, loss from epoch 20 (ramp 5), because 100 epochs do not fit "
          "one Kaggle session; ImageNet-100-LT uses the locked 100-epoch settings. SelEx: its authors' settings (20 and 50 epochs). SimGCD: the authors' memax_weight. "
          "The authors of BaCon and SimGCD train for 200 epochs; ours and the hosts here train for 100 (Herbarium 50).",
          "Runs missing: " + (", ".join(miss) or "none")]

    say = []
    for t, rule in (("in100", "P6"), ("herb", "P7")):
        sp = splits(t)[0]
        for host, x, y in (("BaCon", LOCK, "bacon"), ("SimGCD", SIMP, "simgcd")):
            need = [(sp, "All", "RAW+KM", 1.0), (sp, "All", "RAW+CW", 0.0), (sp, "New", "RAW+KM", -1.0), (sp, "New", "RAW+CW", -1.0)]
            need += [("D_U", "All", "RAW+KM", 0.0), ("D_U", "All", "RAW+CW", 0.0)] if t == "in100" else []
            got = [(q, diff(t, x, y, *q[:3])) for q in need]
            full = all(d is not None and d[3] == len(SEEDS) for _, d in got)
            say.append([f"{rule} works on {FULL[t]} with {host}", ("YES" if all(d[0] >= q[3] for q, d in got) else "NO") if full else "not known yet",
                        "; ".join(f"{q[0]} {q[1]} {q[2][4:]} {pm(d)} (needs >= {q[3]:+.1f})" for q, d in got)])
    for t in SETS:
        for sp in splits(t):
            for sc in SC[:2]:
                b = {arm: float(np.mean(vals(t, arm, sp, sc, "All"))) for arm in NAMES if len(vals(t, arm, sp, sc, "All")) == len(SEEDS)}
                base, our = {x: v for x, v in b.items() if x in ("bacon", "simgcd", "selex", "bacon_orig")}, {x: v for x, v in b.items() if x in (LOCK, SIMP)}
                if len(base) < (4 if t == "in100" else 3) or len(our) < 2:
                    say.append([f"P5b best on {FULL[t]}, {sp}, {sc}", "not known yet", f"complete arms: {', '.join(NAMES[x] for x in b) or 'none'}"])
                    continue
                o, h = max(our, key=our.get), max(base, key=base.get)
                say.append([f"P5b best on {FULL[t]}, {sp}, {sc}", "YES" if our[o] > base[h] else "NO", f"{NAMES[o]} {our[o]:.1f} against {NAMES[h]} {base[h]:.1f} ({our[o] - base[h]:+.1f})"])
    md += ["\n## What the paper may say", table(say, ["claim", "allowed", "numbers"])]

    for t in SETS:
        for sp in splits(t):
            rows = []
            for arm in NAMES:
                row = [NAMES[arm]]
                for sc in SC:
                    v = {q: vals(t, arm, sp, sc, q) for q in ("All", "Old", "New")}
                    n = len(v["All"])
                    row.append((" / ".join(f"{np.mean(v[q]):.1f}" for q in v) + (f" (std {np.std(v['All'], ddof=1):.1f}, {n} seeds)" if n > 1 else " (1 seed)")) if n else "-")
                rows.append(row)
            md += [f"\n## Main table, {FULL[t]}, {sp if t == 'in100' else 'D_U (= Test)'}: All / Old / New", table(rows, ["method"] + list(SC))]

    rows = [[FULL[t], host, sp, sc] + [pm(diff(t, x, y, sp, q, sc)) for q in Q] for t in SETS for host, x, y in (("BaCon", LOCK, "bacon"), ("SimGCD", SIMP, "simgcd"))
            for sp in splits(t) for sc in SC if diff(t, x, y, sp, "All", sc)]
    md += ["\n## Ours minus the host", table(rows, ["set", "host", "split", "scorer"] + list(Q))]
    rows = [[FULL[t], NAMES[arm], sp, sc, len(vals(t, arm, sp, sc, "All"))] + [f"{np.mean(vals(t, arm, sp, sc, q)):.2f}" for q in Q]
            for t in SETS for arm in NAMES for sp in splits(t) for sc in SC if vals(t, arm, sp, sc, "All")]
    md += ["\n## Absolute values, mean over the seeds that exist", table(rows, ["set", "method", "split", "scorer", "seeds"] + list(Q))]
    rows = []
    for arm in NAMES:
        o = [centre_oracle(found[plan["in100", arm, s]] / "final_features.npz") for s in SEEDS if plan.get(("in100", arm, s)) in found]
        if o:
            rows.append([NAMES[arm], len(o)] + [f"{np.mean([x[q] for x in o]):.1f}" for q in ("New", "N->K", "N->N'")])
    if rows:
        md += ["\n## ImageNet-100-LT: Test images to the nearest TRUE class centre (diagnosis with labels, not a method)", table(rows, ["method", "seeds", "New", "N->K", "N->N'"])]
    text = "\n".join(md) + "\n"
    (out / "report_r13.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
