"""Step 11 (v11) scoring. CPU only; labels are used for scoring and diagnosis only. Can be run while kernels are still going.
  python -X utf8 score_r11.py --work worktree_v8 --out report_r11
         --roots "D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v8f\\runs_r8;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v9\\runs_r9;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v10\\runs_r10;D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v11\\runs_r11"
         --import_csv "..\\v10\\report_r10\\scores_cache.csv"
Arms, each = pt9_w30l (the locked model) with one change: pt11_free = Novel images are not pushed from the 5 nearest Novel prototypes;
pt11_lab15 = D_L anchor 0.15 instead of 0.35; pt11_freelab = both; pt11_w03 = whole prototype loss 0.3 instead of 0.6; pt11_ns1 = C prototypes instead of K + 2(C-K); pt11_nogate = no OOD weight (ablation only).
simgcd / simgcd_pt = SimGCD without / with the prototype loss of pt9_w30l.

Two rounds, fixed 2026-12-24 before the runs. ROUND 1 = seeds 0 and 1 of all five candidates (free, lab15, freelab, w03, ns1). It only stops arms: an arm goes
on if, minus pt9_w30l, Test N->K (CW) <= -1.0 and Test All >= -1.0 with CW and with KM; at most two go on, the lowest N->K first. ROUND 2 = their third
seed and CIFAR-100-LT.

Rule R11. An arm that went on replaces pt9_w30l only if ALL hold, paired by seed, seeds 0-2, pooled = mean of Aircraft, Cars, CUB:
  R11.1 Test N->K, RAW+CW, minus pt9_w30l <= -2.0        R11.2 Test All, RAW+CW, minus pt9_w30l >= -0.5
  R11.3 Test All, RAW+KM, minus pt9_w30l >= -0.5         R11.4 CIFAR-100-LT Test New, RAW+CW, minus pt9_w30l >= 0 (3 seeds)
Several pass: the lowest N->K. It then needs seeds 3 and 4: Test All minus BaCon >= +1.0 and Test N->K minus pt9_w30l <= -1.0.
None passes: pt9_w30l stays and the search for a lower N->K ends.
OOD gate (pt9_w30l minus pt11_nogate): "the gate helps" only if Test All or Test N->K is better by more than 2 standard errors and the other is not
worse by more than 2 standard errors.
SimGCD host: "also works on SimGCD" only if simgcd_pt minus simgcd has Test All >= +1.0 pooled and no set below -0.5, with RAW+KM and with the best
standard inference of SimGCD (HEAD) not below -0.5.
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
BASE, CAND = "pt9_w30l", ("pt11_free", "pt11_lab15", "pt11_freelab", "pt11_w03", "pt11_ns1")
S1 = (0, 1)  # round 1
ROUND2 = {"pt11_free": "3, 15", "pt11_ns1": "9, 15", "pt11_lab15": "12, 19, 20, 21", "pt11_freelab": "32, 36, 37, 38", "pt11_w03": "35, 36, 37, 38"}
CONFIRM = {"pt11_free": "22, 23", "pt11_ns1": "24, 25", "pt11_lab15": "26, 27", "pt11_freelab": "39, 40", "pt11_w03": "41, 42"}
T4 = ("bacon", BASE) + CAND + ("pt11_nogate",)
SIM = ("simgcd", "simgcd_pt")
Q = [("Test", "All"), ("Test", "Old"), ("Test", "New"), ("Test", "N->K"), ("Test", "K->N"), ("Test", "N->N'"), ("Test", "uFew"), ("Test", "starved"),
     ("D_U", "All"), ("D_U", "New"), ("D_U", "N->K"), ("D_U", "K->N"), ("D_U", "N->N'"), ("D_U", "uFew"), ("D_U", "starved")]


def run_name(t, arm, s):
    if arm.startswith("pt11") or arm in SIM:
        return f"v11_{t}_s{s}_100ep_{arm}"
    if t == "c100" or s in NEW_SEEDS:
        return f"v10_{t}_s{s}_100ep_{arm}"
    return f"v8f_{t}_s{s}_100ep_bacon" if arm == "bacon" else f"v9_{t}_s{s}_100ep_{arm}"


def centre_oracle(f):
    """Diagnosis with labels: Test images go to the nearest TRUE class centre (centres from D_L + D_U). A high N->K here means the features
    themselves mix Known and Novel, so no clustering or gate can repair it. Returns New accuracy, N->K, N->N' (class means, %)."""
    with np.load(f) as z:
        l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        k, c = int(z["num_known"]), int(z["num_classes"])
        x, y = l2(np.vstack([z["x_lab"], z["x_du"]]).astype(np.float64)), np.r_[z["y_lab"], z["y_du"]].astype(int)
        cen = np.zeros((c, x.shape[1]))
        np.add.at(cen, y, x)
        yt = z["y_test"].astype(int)
        p = (l2(z["x_test"].astype(np.float64)) @ l2(cen).T).argmax(1)
    m = lambda v: 100 * float(np.mean([v[yt == j].mean() for j in range(k, c) if (yt == j).any()]))
    return {"New": m(p == yt), "N->K": m(p < k), "N->N'": m((p >= k) & (p != yt))}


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
    p.add_argument("--out", default="report_r11")
    p.add_argument("--import_csv", default="")
    p.add_argument("--no_score", action="store_true")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(a.work).resolve()))
    plan = {(t, arm, s): run_name(t, arm, s) for t in SETS for arm in T4 for s in SEEDS + NEW_SEEDS}
    plan.update({("c100", arm, s): run_name("c100", arm, s) for arm in T4 for s in SEEDS})
    plan.update({(t, arm, s): run_name(t, arm, s) for t in SETS for arm in SIM for s in SEEDS})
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

    of, orc = out / "centre_oracle.csv", {}
    if of.is_file():
        with open(of, newline="", encoding="utf-8") as fh:
            orc = {r["run"]: {q: float(r[q]) for q in ("New", "N->K", "N->N'")} for r in csv.DictReader(fh)}
    for (t, arm, s), r in sorted(plan.items()):
        if r in found and r not in orc and s in SEEDS and arm not in SIM:
            orc[r] = centre_oracle(found[r] / "final_features.npz")
    with open(of, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "New", "N->K", "N->N'"])
        w.writerows([r, *(f"{v[q]:.4f}" for q in ("New", "N->K", "N->N'"))] for r, v in sorted(orc.items()))

    def val(t, arm, s, sp, sc="RAW+CW"):
        r = plan.get((t, arm, s))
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
    md = ["# Step 11 report (v11): one last try at N->K, ablations, SimGCD host; no SW-GCD, no PLDA",
          "N->K and N->N' are % of Novel images, K->N is % of Known images; starved = % of Novel classes that are the majority of no cluster. +- is one standard error over seeds."]
    better = lambda x, sign: x is not None and x[1] is not None and sign * x[0] > 2 * x[1]
    c100 = lambda x, y, q, sc="RAW+CW", sp="Test": [v for _, v in dl("c100", x, y, sp, q, sc)]
    full = lambda x, n=3: x is not None and all(v == n for v in x[3].values())

    # round 1: which arms go on
    rows, go, miss = [], {}, []
    for arm in CAND:
        nk, te, km, du = (pooled(arm, BASE, sp, q, sc, S1) for sp, q, sc in (("Test", "N->K", "RAW+CW"), ("Test", "All", "RAW+CW"), ("Test", "All", "RAW+KM"), ("D_U", "All", "RAW+CW")))
        if te is None or not full(te, 2):
            miss.append(arm)
        if te is None:
            rows.append([arm, "runs missing"] + [""] * 5)
            continue
        c = [nk[0] <= -1.0, te[0] >= -1.0, km[0] >= -1.0]
        if all(c) and full(te, 2):
            go[arm] = nk[0]
        rows.append([arm, pm(nk), pm(te), pm(km), pm(du), " ".join("yes" if x else "NO" for x in c), "/".join(str(n) for n in te[3].values())])
    adv = sorted(go, key=go.get)[:2]
    if miss:
        r1 = "NOT FINAL, runs missing for " + ", ".join(miss) + ". So far these pass: " + (", ".join(sorted(go, key=go.get)) or "none")
    elif adv:
        ks = sorted({int(x) for arm in adv for x in ROUND2[arm].split(",")} | {6, 18})
        r1 = "these go on: " + ", ".join(adv) + ". Push kernels " + ", ".join(map(str, ks)) + " (6 and 18 = third seed of the OOD-gate ablation and of SimGCD)"
    else:
        r1 = "no arm goes on, pt9_w30l stays and the search for a lower N->K ends. Push only kernels 6 and 18 (OOD-gate ablation, SimGCD)"
    md += ["\n## Round 1: candidate minus pt9_w30l, seeds 0 and 1 only", table(rows, ["arm", "Test N->K (CW), needs <= -1", "Test All (CW), needs >= -1", "Test All (KM), needs >= -1", "D_U All (CW)", "passes", "seeds air/cars/cub"]), f"\nROUND 1: {r1}."]

    # rule R11
    rows, ok, wait = [], {}, []
    for arm in adv:
        nk, te, km, cn = (pooled(arm, BASE, "Test", q, sc) for q, sc in (("N->K", "RAW+CW"), ("All", "RAW+CW"), ("All", "RAW+KM"), ("K->N", "RAW+CW")))
        c1 = c100(arm, BASE, "New")
        if te is None:
            rows.append([arm] + ["runs missing"] + [""] * 6)
            wait.append(arm)
            continue
        c = [nk[0] <= -2.0, te[0] >= -0.5, km[0] >= -0.5]
        done = full(te) and (len(c1) == 3 or not all(c))   # C100 matters only when the first three hold
        c.append(bool(c1) and float(np.mean(c1)) >= 0)
        if not done:
            wait.append(arm)
        elif all(c):
            ok[arm] = nk[0]
        rows.append([arm, pm(nk), pm(te), pm(km), (fm(float(np.mean(c1))) + f" ({len(c1)} seeds)") if c1 else "-", pm(cn), " ".join("yes" if x else "NO" for x in c), "/".join(str(n) for n in te[3].values())])
    ver = (f"{min(ok, key=ok.get)} replaces pt9_w30l, now confirm on seeds 3 and 4: push kernels {CONFIRM[min(ok, key=ok.get)]}" if ok else "pt9_w30l stays, the search for a lower N->K ends")
    if miss:
        ver = "NOT FINAL, round 1 is not complete"
    elif wait:
        ver = "NOT FINAL, runs missing for " + ", ".join(wait) + ". So far these pass all four: " + (", ".join(sorted(ok, key=ok.get)) or "none")
    md += ["\n## Rule R11: candidate minus pt9_w30l, same seed", table(rows, ["arm", "R11.1 Test N->K (CW)", "R11.2 Test All (CW)", "R11.3 Test All (KM)", "R11.4 C100 Test New", "Test K->N (CW)", "R11.1-4", "seeds air/cars/cub"]), f"\nR11: {ver}."]
    rows = []
    for arm in CAND:
        a_, b_ = pooled(arm, "bacon", "Test", "All", "RAW+CW", NEW_SEEDS), pooled(arm, BASE, "Test", "N->K", "RAW+CW", NEW_SEEDS)
        if a_ and b_:
            rows.append([arm, pm(a_), pm(b_), ("confirmed" if a_[0] >= 1.0 and b_[0] <= -1.0 else "NOT CONFIRMED") + ("" if full(a_, 2) and full(b_, 2) else " SO FAR (runs missing)")])
    if rows:
        md += ["\n## Confirmation on seeds 3 and 4", table(rows, ["arm", "Test All minus BaCon", "Test N->K minus pt9_w30l", "verdict"])]

    # OOD gate
    te, nk = (pooled(BASE, "pt11_nogate", "Test", q) for q in ("All", "N->K"))
    if te is None:
        gate = "runs missing"
    else:
        good, bad = better(te, 1) or better(nk, -1), better(te, -1) or better(nk, 1)
        gate = f"with gate minus without gate: Test All {pm(te)}, Test N->K {pm(nk)}. " + ("The gate helps." if good and not bad else "The gate does NOT show a clear benefit.") + ("" if full(te) else " NOT FINAL, seeds missing.")
    md += ["\n## OOD gate (ablation)", gate]

    # SimGCD host
    rows, v = [], []
    for sc in ("RAW+KM", "RAW+CW", "HEAD"):
        for t in SETS:
            if dl(t, "simgcd_pt", "simgcd", "Test", "All", sc):
                rows.append([sc, t, ", ".join(f"s{s} {x:+.1f}" for s, x in dl(t, "simgcd_pt", "simgcd", "Test", "All", sc))] + [fm(float(np.mean([x for _, x in dl(t, "simgcd_pt", "simgcd", sp, q, sc)]))) for sp, q in Q])
        x = pooled("simgcd_pt", "simgcd", "Test", "All", sc)
        if x:
            rows.append([sc, "pooled", ""] + [pm(pooled("simgcd_pt", "simgcd", sp, q, sc)) for sp, q in Q])
            v.append((sc, x))
    if len(v) == 3:
        d_ = dict(v)
        ok_ = d_["RAW+KM"][0] >= 1.0 and d_["RAW+KM"][2] >= -0.5 and d_["HEAD"][0] >= -0.5
        ver_s = ("works on SimGCD too" if ok_ else "does NOT pass on SimGCD") + ("" if full(d_["RAW+KM"]) else " (seeds missing, not final)")
    else:
        ver_s = "runs missing"
    md += ["\n## SimGCD host: with minus without the prototype loss", table(rows, ["scorer", "set", "Test All per seed"] + head) if rows else "", f"\nSimGCD: {ver_s}."]

    # change against pt9_w30l and against BaCon, both scorers
    for ref, title in ((BASE, "Each arm minus pt9_w30l"), ("bacon", "Each arm minus BaCon")):
        rows = []
        for sc in ("RAW+CW", "RAW+KM"):
            for arm in T4[1:]:
                if arm == ref:
                    continue
                for t in SETS + ("c100",):
                    te = dl(t, arm, ref, "Test", "All", sc)
                    if te:
                        rows.append([sc, arm, t, ", ".join(f"s{s} {x:+.1f}" for s, x in te)] + [fm(float(np.mean([x for _, x in dl(t, arm, ref, sp, q, sc)]))) for sp, q in Q])
                if pooled(arm, ref, "Test", "All", sc):
                    rows.append([sc, arm, "pooled (3 fine-grained)", ""] + [pm(pooled(arm, ref, sp, q, sc)) for sp, q in Q])
        md += [f"\n## {title}, same seed", table(rows, ["scorer", "arm", "set", "Test All per seed"] + head)]

    # do the features themselves mix Known and Novel?
    rows = []
    for t in SETS + ("c100",):
        for arm in T4:
            v = [orc[plan[t, arm, s]] for s in SEEDS if (t, arm, s) in plan and plan[t, arm, s] in orc and plan[t, arm, s] in found]
            if v:
                rows.append([t, arm, len(v)] + [f"{np.mean([x[q] for x in v]):.1f}" for q in ("New", "N->K", "N->N'")])
    md += ["\n## Diagnosis with labels: Test images to the nearest TRUE class centre. N->K here is confusion in the features, before any clustering", table(rows, ["set", "arm", "seeds", "New", "N->K", "N->N'"])]

    rows = []
    for t in SETS + ("c100",):
        for s in SEEDS:
            for arm in T4 + SIM:
                r = plan.get((t, arm, s))
                m = milestones(found[r]) if r in found else {}
                if not m or not {30, 60, 100} <= set(m):
                    continue
                drop = min(m[60]["raw_te_orc"], m[100]["raw_te_orc"]) - m[30]["raw_te_orc"]
                rows.append([t, s, arm] + [f"{m[e]['raw_te_orc']:.1f} / {m[e]['raw_te_cw']:.1f}" for e in (30, 60, 100)] + [fm(drop, 1), "COLLAPSE" if drop < -5 else "ok"])
    md += ["\n## Training curves: Test oracle / Test All RAW+CW at epochs 30, 60, 100", table(rows, ["set", "seed", "arm", "ep30", "ep60", "ep100", "worst later oracle minus ep30", "check"])]

    rows = []
    for sc in ("RAW+CW", "RAW+KM", "HEAD"):
        for t in SETS + ("c100",):
            for arm in T4 + SIM:
                for sp in ("Test", "D_U"):
                    v = [val(t, arm, s, sp, sc) for s in SEEDS + NEW_SEEDS if val(t, arm, s, sp, sc)]
                    if v:
                        rows.append([sc, t, arm, sp, len(v)] + [f"{np.mean([x[q] for x in v]):.2f}" for q in ("All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved")])
    md += ["\n## Absolute values, mean over the seeds that exist", table(rows, ["scorer", "set", "arm", "split", "seeds", "All", "Old", "New", "uFew", "N->K", "K->N", "N->N'", "share N->K", "share N->N'", "starved"])]
    text = "\n".join(md) + "\n"
    (out / "report_r11.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
