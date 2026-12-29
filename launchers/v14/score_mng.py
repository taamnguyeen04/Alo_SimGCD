"""Step 14 scoring: every finished run with the new grouping (mng_group.py) next to the old ways of grouping. CPU only. Labels are used for scoring only.
  python -X utf8 score_mng.py --list                       which runs are found and which are missing (seconds)
  python -X utf8 score_mng.py                              scores all old runs, writes report_mng/report_mng.md and all_scores.csv (about 10 s a run, Herbarium 3 to 5 min)
  python -X utf8 score_mng.py --only v14_                  after the kernels of step 14: scores the new runs, then prints rule T
The scores are kept in report_mng/scores_cache.csv, so the command can be stopped and started again, and a run is scored once.

Scorers, the same features for all of them:
  HEAD     the classifier head of the run            RAW+KM  k-means with C centres             SSKM  k-means that keeps the labelled images (GCD)
  RAW+CW   k-means with 2C centres + Cap-Ward        MNG     the new grouping                   MNG-  the new grouping without the size check of the Known classes
  RAW+KM-ind, SSKM-ind, RAW+CW-ind, MNG-ind  Test only: the group centres found on D_U, every Test image to the nearest one. Test is not clustered and nothing about its
           class sizes is used, the same way for all four
Clustering seeds 0, 1, 2 (mean). Herbarium: Test is D_U, so there is one split.

Rules, fixed 2026-12-25 before this script was run on Tam's machine. "best old" = the best of HEAD, RAW+KM, SSKM, RAW+CW for that set, host and split (mean over seeds).
  Runs that were used to choose the grouping are left out of rule G: BaCon seed 0 on Aircraft, Cars, CUB, CIFAR-100-LT.
  G1  ImageNet-100-LT, CIFAR-100-LT (imbalance 100 and 50), Herbarium, each set, plain hosts: MNG minus best old, D_U All >= +2.0 and Test All >= +1.0 (Herbarium: D_U only)
  G2  Aircraft, Cars, CUB, each set, plain hosts: MNG minus best old >= 0 on D_U All and on Test All
  G3  (what may be written, not a condition)
      G3a "helps the tail classes" only for a set where Few of MNG is not below the best Few of the four old scorers, on both splits. Few = class-average accuracy of the
          smallest third of ALL classes (Known and Novel, sizes counted on D_L + D_U); Many and Med are the other two thirds, Std = spread of the accuracy over classes.
          Known on 2026-12-25 from 10 runs: it holds on ImageNet-100-LT and CIFAR-100-LT (imbalance 100 and 50); the other sets were not looked at.
      G3b "helps the rare Novel classes" only for a set where uFew (the smallest third of the Novel classes) of MNG is not below that of the old scorer with the best All,
          on both splits. Known on 2026-12-25 from 23 runs: it holds on ImageNet-100-LT and Cars and fails on CIFAR-100-LT, Aircraft and CUB.
Training, seeds 0 and 1, everything scored with MNG; value = mean of Test All and D_U All. Blocks: ImageNet-100-LT, CIFAR-100-LT (imbalance 100, as in the papers of BaCon and LTL),
Herbarium, and the mean of Aircraft, Cars, CUB.
  R   one version for all sets: pt14r / pt14er (the new groups also replace BaCon's own pseudo-label contrastive loss) if its mean over the four blocks is higher than
      that of pt14 / pt14e, otherwise pt14 / pt14e
  T1  the version of R (pt14e or pt14er) minus plain BaCon: >= +1.0 on the mean of ImageNet-100-LT and CIFAR-100-LT, and not below 0 on either
  T2  slow (backbone learning rate x 0.1) minus plain BaCon >= +1.0 on each of the two sets: then that rate is used there for EVERY method, baselines too, and T1 is read
      as pt14es (or pt14ers) minus slow
  T3  the version of R (pt14 or pt14r) minus plain BaCon: >= 0 on Herbarium and >= 0 on the mean of Aircraft, Cars, CUB
What may be written (added 2026-12-25 evening, before any kernel of step 14 was pushed; no effect on R, T1, T2, T3)
  G4  on Test, MNG is told that the classes have equal sizes (N/C), as Cap-Ward is; MNG- is told nothing. "Better on Test" only for a set where MNG- too is >= +1.0 over the best
      old scorer on Test All. "Better inductively" only for a set where MNG-ind is above RAW+KM-ind, SSKM-ind, RAW+CW-ind and HEAD (plain hosts)
  T4  "the loss gives better features" only if the version read by T1 is also not below its baseline with RAW+KM and with RAW+CW (each: mean of Test All and D_U All, mean of the
      two sets of T1). Otherwise only "the loss helps together with the new grouping"
  T5  "training helps on ImageNet-100-LT / CIFAR-100-LT" only for a set where the version read by T1 is not below frozen DINOv2 with MNG (mean of Test All and D_U All)
  Next to published numbers (k-means on Test) only our RAW+KM on Test may be put.
A rule that fails is reported, not repaired: no setting is changed after looking.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GCD = HERE.parent.parent  # D:\gcd-hosts
TIERS = ["Many", "Med", "Few", "Std"]  # thirds of all classes
PUB = ["kMany", "kMed", "kFew", "kStd", "uMany", "uMed", "uFew", "uStd"]  # as in the papers: thirds of the Known (k) and of the Novel (u) classes, Std over the three
COLS = ["All", "Old", "New"] + PUB + TIERS + ["N->K", "N->N'", "K->N", "share N->K", "share N->N'", "share Known", "starved", "micro All"]
SCORERS = ["HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG", "MNG-ind"]
OLD = SCORERS[:4]
IND = ["RAW+KM-ind", "SSKM-ind", "RAW+CW-ind"]  # and MNG-ind
FULL = {"in100": "ImageNet-100-LT (IR 213)", "c100ir100": "CIFAR-100-LT (IR 100)", "c100": "CIFAR-100-LT (IR 50)", "herb": "Herbarium 19 (IR 46)", "air": "Aircraft (IR 10)", "cars": "Cars (IR 10)", "cub": "CUB (IR 10)"}
HIGH, FINE = ("in100", "c100ir100", "c100", "herb"), ("air", "cars", "cub")
PRUNE = {"data_src", "data_parts", "worktree_v8", "images", "__pycache__", ".git", "venv", ".venv", "venv-hosts", "CUB_200_2011", "a6000_worktree", "node_modules"}
CHOSEN_ON = {"v8f_air_s0_100ep_bacon", "v8f_cars_s0_100ep_bacon", "v8f_cub_s0_100ep_bacon", "v10_c100_s0_100ep_bacon"}


def registry():
    """(set, arm, seed) -> names under which the run may be stored, the first one found is used."""
    r = {}
    for t in FINE:
        for s in range(5):
            r[t, "BaCon", s] = [f"v8f_{t}_s{s}_100ep_bacon"] if s < 3 else [f"v10_{t}_s{s}_100ep_bacon"]
            r[t, "BaCon + pt9_w30l", s] = [f"v9_{t}_s{s}_100ep_pt9_w30l"] if s < 3 else [f"v10_{t}_s{s}_100ep_pt9_w30l"]
        for s in range(3):
            r[t, "SimGCD", s] = [f"v12_{t}_s{s}_100ep_simgcd", f"v11_{t}_s{s}_100ep_simgcd"]
            r[t, "SelEx", s] = [f"v12_{t}_s{s}_50ep_selex"]
            r[t, "BaCon + pt11_free", s] = [f"v11_{t}_s{s}_100ep_pt11_free"]
            r[t, "BaCon + pt14", s] = [f"v14_{t}_s{s}_100ep_pt14"]
            r[t, "BaCon slow", s], r[t, "SimGCD slow", s] = [f"v14_{t}_s{s}_100ep_slow"], [f"v14_{t}_s{s}_100ep_simgcdslow"]
            r[t, "BaCon + pt14r", s] = [f"v14_{t}_s{s}_100ep_pt14r"]
    # an earlier look at the slower backbone (one seed, 50 epochs), only shown, in no rule
    for n, h in (("BaCon", "bacon"), ("SimGCD", "simgcd")):
        r["in100", f"{n}, 50 epochs", 0], r["in100", f"{n} slow, 50 epochs", 0] = [f"dr_{h}_in100_s0_50ep_lr10"], [f"dr_{h}_in100_s0_50ep_lr01"]
    for s in range(3):
        r["c100", "BaCon", s] = [f"v10_c100_s{s}_100ep_bacon"]
        r["c100", "SimGCD", s] = [f"v12_c100_s{s}_100ep_simgcd"]
        r["c100", "SelEx", s] = [f"v12_c100_s{s}_20ep_selex"] + (["selex_c100_ir50_s0_100ep_plain"] if s == 0 else [])
        r["c100ir100", "BaCon", s] = [f"v14_c100ir100_s{s}_100ep_bacon"]
        r["c100ir100", "SimGCD", s] = [f"v14_c100ir100_s{s}_100ep_simgcd"]
        r["c100ir100", "SelEx", s] = [f"v14_c100ir100_s{s}_20ep_selex"] + (["selex_c100_ir100_s0_100ep_plain"] if s == 0 else [])
        r["c100", "BaCon + pt9_w30l", s] = [f"v10_c100_s{s}_100ep_pt9_w30l"]
        r["c100", "BaCon + pt11_free", s] = [f"v11_c100_s{s}_100ep_pt11_free"]
        r["in100", "BaCon", s] = [f"v13_in100_s{s}_100ep_bacon"]
        r["in100", "SimGCD", s] = [f"v13_in100_s{s}_100ep_simgcd"]
        r["in100", "SelEx", s] = [f"v13_in100_s{s}_20ep_selex"]
        r["in100", "BaCon, authors' script", s] = [f"v13_in100_s{s}_200ep_bacon_orig"] + (["bacon_orig_v2_in100_s0_200ep_plain"] if s == 0 else [])
        r["herb", "BaCon", s] = [f"v13_herb_s{s}_50ep_bacon"]
        r["herb", "SimGCD", s] = [f"v13_herb_s{s}_50ep_simgcd"]
        r["herb", "SelEx", s] = [f"v13_herb_s{s}_50ep_selex"]
        r["herb", "SimGCD, 200 epochs", s], r["herb", "BaCon, 200 epochs", s] = [f"v14_herb_s{s}_200ep_simgcd"], [f"v14_herb_s{s}_200ep_bacon"]
        r["herb", "BaCon slow", s], r["herb", "SimGCD slow", s] = [f"v14_herb_s{s}_50ep_slow"], [f"v14_herb_s{s}_50ep_simgcdslow"]
        r["herb", "BaCon + pt14", s] = [f"v14_herb_s{s}_50ep_pt14"]
        r["herb", "BaCon + pt14r", s] = [f"v14_herb_s{s}_50ep_pt14r"]
        for t in ("in100", "c100ir100"):
            r[t, "SimGCD slow", s] = [f"v14_{t}_s{s}_100ep_simgcdslow"]
            r[t, "BaCon, DINO ViT-B/16", s] = [f"v14_{t}_s{s}_100ep_dino1"]
            r[t, "BaCon, DINO ViT-B/16, authors' settings", s] = [f"v14_{t}_s{s}_200ep_dino1_orig"]
            for a, n in (("pt14e", "BaCon + pt14e"), ("pt14er", "BaCon + pt14er"), ("slow", "BaCon slow"), ("pt14es", "BaCon slow + pt14e"), ("pt14ers", "BaCon slow + pt14er")):
                r[t, n, s] = [f"v14_{t}_s{s}_100ep_{a}"]
    return r


def frozen():
    """Features of DINOv2 before any training: the honest lower bar for ImageNet and CIFAR-100."""
    e, c = GCD / "research_redesign" / "scratch" / "ijcai_audit" / "ep0_cache", GCD / "research_parallel_neurips" / "experiments" / "rtx4050_suite" / "cifar100_cache"
    return {("in100", "DINOv2 frozen", 0): e / "in100_ep0_dinov2.npz", ("herb", "DINOv2 frozen", 0): e / "herb19_ep0_dinov2.npz", ("cars", "DINOv2 frozen", 0): e / "cars_ir10_ep0_dinov2.npz",
            ("c100ir100", "DINOv2 frozen", 0): c / "cifar100_ep0_ir100.npz", ("c100", "DINOv2 frozen", 0): c / "cifar100_ep0_ir50.npz"}


def find(roots, reg):
    want = {n: k for k, ns in reg.items() for n in ns}
    hit, dup = {}, []
    for root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in PRUNE and not x.startswith("build_kaggle")]
            b = os.path.basename(d)
            if "final_features.npz" in files:
                dirs[:] = []
                if b in want:
                    if b in hit:
                        dup.append((b, d))
                    hit.setdefault(b, Path(d) / "final_features.npz")
    for b, d in dup:
        same = (Path(d) / "final_features.npz").stat().st_size == hit[b].stat().st_size
        print(f"[DUPLICATE] {b}: using {hit[b].parent}, also {d} ({'same size' if same else 'SIZES DIFFER, check'})")
    return {k: next(((n, hit[n]) for n in ns if n in hit), None) for k, ns in reg.items()}


def tiers(m, y, p, k, c, counts):
    """The largest, middle and smallest third of all classes, and the spread of the accuracy over classes. Same matching as every other column.
    Then the same thirds for the Known and for the Novel classes alone, the format of table 4 in BaCon and table 3 in LTL (there on Test)."""
    q, _ = m.hungarian_match(y, p)
    n = np.bincount(y, minlength=c)
    acc = np.where(n > 0, 100.0 * np.bincount(y[q == y], minlength=c) / np.maximum(n, 1), np.nan)
    order, t = np.argsort(-counts, kind="stable"), c // 3
    out = dict(zip(TIERS, (float(np.nanmean(acc[order[:t]])), float(np.nanmean(acc[order[t:-t]])), float(np.nanmean(acc[order[-t:]])), float(np.nanstd(acc)))))
    e = m.evaluate_predictions(y, p, c, k, counts)
    for g in ("k", "u"):
        v = [float(e[f"{g}_{q}"]) for q in ("head", "med", "few")]
        out.update({g + "Many": v[0], g + "Med": v[1], g + "Few": v[2], g + "Std": float(np.std(v))})
    return out


def group_means(x, p):
    u, i = np.unique(p, return_inverse=True)
    t = np.zeros((len(u), x.shape[1]))
    np.add.at(t, i.reshape(-1), x)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def score_file(mods, path, seeds):
    from mng_group import MICRO, mng_groups
    from report_v8 import score
    ev, ebp, m = mods
    with np.load(path) as z:
        d = {n: z[n] for n in z.files}
    yl, yu = d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    k = int(d["num_known"]) if "num_known" in d else int(yl.max()) + 1
    c = int(d["num_classes"]) if "num_classes" in d else int(max(yl.max(), yu.max())) + 1
    xl, counts, out = ev.l2_norm(d["x_lab"]), np.bincount(np.concatenate([yl, yu]), minlength=c), {}
    todo = [("D_U", d["x_du"], yu, d.get("logits_du"))]
    if "x_test" in d and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"])):
        todo.append(("Test", d["x_test"], d["y_test"].astype(np.int64), d.get("logits_test")))
    centres = {}
    for split, x, y, lg in todo:
        x = ev.l2_norm(x)
        s1 = lambda p: {**score(m, y, np.asarray(p, np.int64), k, c, counts), **tiers(m, y, np.asarray(p, np.int64), k, c, counts)}
        if lg is not None:
            out[split, "HEAD"] = [s1(lg.argmax(1))]
        for s in seeds:
            put = lambda n, p: out.setdefault((split, n), []).append(s1(p))

            def both(n, p):  # the split itself, then on Test also the centres that the same way of grouping found on D_U
                p = np.asarray(p, np.int64)
                put(n, p)
                if split == "D_U":
                    centres[n, s] = group_means(x, p)
                else:
                    put(n + "-ind", (x @ centres[n, s].T).argmax(1))
            both("RAW+KM", ev.run_greedy_kmeans_gpu(x, c, seed=s))
            both("SSKM", ev.run_sskm_gpu(x, xl, yl, c, k, seed=s))
            both("RAW+CW", ebp.eb_ward_merge(x, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(x, min(len(x), 2 * c), seed=s), mode="cap_ward")["pred"])
            micro = ev.run_greedy_kmeans_gpu(x, min(len(x), MICRO * c), seed=s)
            put("MNG-", mng_groups(xl, yl, x, k, c, micro, balanced=split == "Test", size_check=False)["pred"])
            r = mng_groups(xl, yl, x, k, c, micro, balanced=split == "Test")
            put("MNG", r["pred"])
            if split == "D_U":
                centres[s] = r["centres"]
            else:
                put("MNG-ind", (x @ centres[s].T).argmax(1))
    return {q: {a: float(np.mean([v[a] for v in vs])) for a in COLS} for q, vs in out.items()}


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def report(got, cache, out):
    val = lambda run, sp, sc, q="All": cache[run, sp, sc][q] if (run, sp, sc) in cache else None
    sets = [t for t in FULL if any(k[0] == t for k in got)]
    arms = lambda t: [a for a in dict.fromkeys(k[1] for k in got) if any(k[0] == t and k[1] == a for k in got)]
    mean = lambda t, a, sp, sc, q="All", skip=(): (lambda v: float(np.mean(v)) if v else None)([x for (tt, aa, s), run in got.items() if tt == t and aa == a and run not in skip for x in [val(run, sp, sc, q)] if x is not None])
    f = lambda v, sg="": "-" if v is None else f"{v:{sg}.1f}"
    md = ["# Step 14: the new grouping against the old ones", "Class-average accuracy (%), mean over runs and 3 clustering seeds. MNG = new grouping, MNG- = without the size check, MNG-ind = Test images go to the "
          "group centres found on D_U. best old = the best of HEAD, RAW+KM, SSKM, RAW+CW."]
    for sp in ("D_U", "Test"):
        rows = []
        for t in sets:
            for a in arms(t):
                v = {sc: mean(t, a, sp, sc) for sc in SCORERS}
                if v["MNG"] is None:
                    continue
                best = max(v[s] for s in OLD if v[s] is not None)
                rows.append([FULL[t], a, sum(1 for k in got if k[:2] == (t, a))] + [f(v[s]) for s in SCORERS if not (sp == "D_U" and s == "MNG-ind")] + [f"{v['MNG'] - best:+.1f}", f"{v['MNG'] - v['RAW+KM']:+.1f}"])
        md += [f"\n## All, {sp}", table(rows, ["set", "features of", "runs"] + [s for s in SCORERS if not (sp == "D_U" and s == "MNG-ind")] + ["MNG - best old", "MNG - k-means"])]
    if "herb" in sets:  # the papers average over images, every other table here over classes
        md += ["\n## Herbarium 19, average over images (the measure of the published papers), All on D_U",
               "Published with DINOv2 ViT-B/14 (table 1 of arxiv.org/pdf/2506.02334): SimGCD 58.7, CiPR 59.2, RLCD 60.2. The authors of SimGCD train 200 epochs; our runs without '200 epochs' in the name train 50.",
               table([[a, sum(1 for k in got if k[:2] == ("herb", a))] + [f(mean("herb", a, "D_U", sc, "micro All")) for sc in OLD + ["MNG-", "MNG"]] for a in arms("herb") if mean("herb", a, "D_U", "MNG") is not None],
                     ["features of", "runs"] + OLD + ["MNG-", "MNG"])]
    # rule G
    plain, rows, res = ("BaCon", "SimGCD", "SelEx", "BaCon, authors' script"), [], {}
    for t in sets:
        d = {}
        for sp in ("D_U", "Test"):
            v = []
            for a in plain:
                w = {sc: mean(t, a, sp, sc, skip=CHOSEN_ON) for sc in OLD + ["MNG"]}
                if w["MNG"] is not None:
                    v.append((a, w["MNG"] - max(w[s] for s in OLD if w[s] is not None)))
            if v:
                d[sp] = float(np.mean([x for _, x in v]))
                rows.append([FULL[t], sp, f"{d[sp]:+.2f}", "; ".join(f"{a} {x:+.1f}" for a, x in v)])
        if d:
            res[t] = (d["D_U"] >= 2 and d.get("Test", 9) >= 1) if t in HIGH else (d["D_U"] >= 0 and d.get("Test", 0) >= 0)
    verdict = lambda ts: "not known yet" if any(t not in res for t in ts) else "PASS" if all(res[t] for t in ts) else "FAIL: " + ", ".join(FULL[t] for t in ts if not res[t])
    md += ["\n## Rule G (plain hosts, without the four runs used for choosing)", f"G1 high imbalance: **{verdict(HIGH)}**   G2 fine-grained: **{verdict(FINE)}**", table(rows, ["set", "split", "MNG - best old, mean over hosts", "each host"])]
    # rule G4: the version that is told nothing about class sizes, and Test without clustering it
    rows, free, ind = [], {}, {}
    for t in sets:
        for a in arms(t):
            w = {(sp, sc): mean(t, a, sp, sc) for sp in ("D_U", "Test") for sc in SCORERS + IND}
            if w["Test", "MNG"] is None:
                continue
            old = {sp: max(w[sp, s] for s in OLD if w[sp, s] is not None) for sp in ("D_U", "Test")}
            i = [w["Test", s] for s in IND + ["MNG-ind"]]
            best = None if None in i else max(i[:3] + [w["Test", "HEAD"] or 0])
            if a in plain:
                free.setdefault(t, []).append(w["Test", "MNG-"] - old["Test"])
                if None not in i:
                    ind.setdefault(t, []).append(i[3] - best)
            rows.append([FULL[t], a] + [f(w[sp, sc] - old[sp], "+") for sc in ("MNG-", "MNG") for sp in ("D_U", "Test")] + [f(w["Test", "HEAD"])] + [f(v) for v in i] + ["-" if None in i else f"{i[3] - best:+.1f}"])
    names = lambda d, lim: ", ".join(FULL[t] for t, v in d.items() if np.mean(v) >= lim) or "no set"
    md += ["\n## Rule G4 (class sizes not told, and Test not clustered)", "MNG- knows nothing about class sizes. The columns 'ind' put every Test image to the nearest group centre found on D_U, the same way for all four; HEAD does not cluster Test either.",
           f"May write 'better on Test' for: {names(free, 1)}", f"May write 'better inductively' for: {names(ind, 1e-9)}",
           table(rows, ["set", "features of", "MNG- minus best old, D_U", "MNG- minus best old, Test", "MNG minus best old, D_U", "MNG minus best old, Test"] + [f"Test {s}" for s in ["HEAD"] + IND + ["MNG-ind"]] + ["MNG-ind minus the best of the other four"])]
    # where the gain comes from: MNG minus the old scorer with the best All, plain hosts, all seeds
    rows, tail = [], {}
    for t in sets:
        for sp in ("D_U", "Test"):
            v = []
            for a in plain:
                w = {sc: mean(t, a, sp, sc) for sc in OLD + ["MNG"]}
                if w["MNG"] is not None:
                    ref = max((s for s in OLD if w[s] is not None), key=lambda s: w[s])
                    v.append([mean(t, a, sp, "MNG", q) - mean(t, a, sp, ref, q) for q in ("All", "Old", "New", "uFew", "N->K", "N->N'", "starved")])
            if v:
                d = np.mean(v, 0)
                tail.setdefault(t, []).append(d[3] >= 0)
                rows.append([FULL[t], sp] + [f"{x:+.1f}" for x in d])
    md += ["\n## Where the gain comes from (MNG minus the old scorer with the best All, plain hosts; for N->K, N->N' and starved, lower is better)",
           "G3b, may write 'helps the rare Novel classes' for: " + (", ".join(FULL[t] for t, v in tail.items() if all(v)) or "no set"),
           table(rows, ["set", "split", "All", "Old", "New", "uFew", "N->K", "N->N'", "starved"])]
    # the tail over all classes
    rows, few = [], {}
    for sp in ("D_U", "Test"):
        for t in sets:
            for a in arms(t):
                v = {sc: mean(t, a, sp, sc, "Few") for sc in OLD + ["MNG"]}
                if v["MNG"] is None:
                    continue
                d = v["MNG"] - max(v[s] for s in OLD if v[s] is not None)
                if a in plain:
                    few.setdefault((t, sp), []).append(d)
                rows.append([FULL[t], sp, a] + [f(v[s]) for s in OLD + ["MNG"]] + [f"{d:+.1f}"] + [f(mean(t, a, sp, s, q)) for q in ("Many", "Med", "Std") for s in ("RAW+KM", "RAW+CW", "MNG")])
    good = [FULL[t] for t in sets if (t, "D_U") in few and all(np.mean(v) >= 0 for (u, _), v in few.items() if u == t)]
    md += ["\n## The tail over all classes (Few = smallest third of all classes, Known and Novel; Std = spread over classes, lower is better)",
           "G3a, may write 'helps the tail classes' for: " + (", ".join(good) or "no set"),
           table(rows, ["set", "split", "features of"] + [f"Few {s}" for s in OLD + ["MNG"]] + ["Few, MNG - best old"] + [f"{q} {s}" for q in ("Many", "Med", "Std") for s in ("RAW+KM", "RAW+CW", "MNG")])]
    # the format of the published tables: balanced Test, thirds of the Known and of the Novel classes
    rows = [[FULL[t], a, sc, f(mean(t, a, "Test", sc))] + [f(mean(t, a, "Test", sc, q)) for q in PUB] for t in ("in100", "c100ir100", "c100") if t in sets for a in arms(t) for sc in ("RAW+KM", "SSKM", "RAW+CW", "MNG")
            if mean(t, a, "Test", sc) is not None]
    md += ["\n## Published format (table 4 of BaCon, table 3 of LTL): Test, thirds of the Known (k) and of the Novel (u) classes, Std over the three groups",
           "Published for CIFAR-100-LT at imbalance 100, k-means on DINO ViT-B/16, k Many / Med / Few / Std, u Many / Med / Few / Std, All: BaCon-S 74.4 / 67.1 / 60.8 / 5.6, 73.7 / 66.1 / 59.8 / 5.7, 67.2; "
           "LTL 80.9 / 73.6 / 69.2 / 4.8, 79.6 / 73.1 / 68.8 / 4.5, 74.4.", table(rows, ["set", "features of", "grouping", "All"] + PUB)]
    # errors
    for sp in ("D_U", "Test"):
        rows = [[FULL[t], a, sc] + [f(mean(t, a, sp, sc, q)) for q in COLS] for t in sets for a in arms(t) for sc in SCORERS + IND if mean(t, a, sp, sc) is not None]
        md += [f"\n## Errors, {sp}", "N->K and N->N' are % of Novel images, share = % of all errors, starved = % of Novel classes that are the majority of no group.", table(rows, ["set", "features of", "grouping"] + COLS)]
    # rule T
    pair = lambda t, a, b: [np.mean([x - y for sp in ("Test", "D_U") for x, y in [(val(got[t, a, s], sp, "MNG"), val(got[t, b, s], sp, "MNG"))] if x is not None and y is not None])
                            for s in range(5) if (t, a, s) in got and (t, b, s) in got and val(got[t, a, s], "D_U", "MNG") is not None and val(got[t, b, s], "D_U", "MNG") is not None]
    rows, tv = [], {}
    for t in sets:
        for a, b in (("BaCon + pt9_w30l", "BaCon"), ("BaCon + pt11_free", "BaCon"), ("BaCon + pt14", "BaCon"), ("BaCon + pt14r", "BaCon"), ("BaCon + pt14r", "BaCon + pt14"), ("BaCon + pt14e", "BaCon"),
                     ("BaCon + pt14er", "BaCon"), ("BaCon + pt14er", "BaCon + pt14e"), ("BaCon slow", "BaCon"), ("BaCon slow + pt14e", "BaCon slow"), ("BaCon slow + pt14er", "BaCon slow"),
                     ("BaCon slow + pt14e", "BaCon"), ("BaCon slow + pt14er", "BaCon"), ("SimGCD slow", "SimGCD")):
            v = pair(t, a, b)
            if v:
                tv[t, a, b] = float(np.mean(v))
                q = lambda sp, m: (lambda z: f"{np.mean(z):+.1f}" if z else "-")([val(got[t, a, s], sp, "MNG", m) - val(got[t, b, s], sp, "MNG", m) for s in range(5) if (t, a, s) in got and (t, b, s) in got and val(got[t, a, s], sp, "MNG") is not None and val(got[t, b, s], sp, "MNG") is not None])
                rows.append([FULL[t], f"{a} minus {b}", len(v), f"{tv[t, a, b]:+.2f}", ", ".join(f"{x:+.1f}" for x in v)] + [q(sp, m) for sp in ("Test", "D_U") for m in ("All", "New", "N->K", "starved")])
    md += ["\n## Training, everything scored with MNG", table(rows, ["set", "difference", "seeds", "mean of Test All and D_U All", "each seed"] + [f"{sp} {m}" for sp in ("Test", "D_U") for m in ("All", "New", "N->K", "starved")])]
    # the same differences with every scorer: does the loss make better features, or only features that suit MNG?
    def cross(t, a, b, sc):
        s_ok = [s for s in range(5) if (t, a, s) in got and (t, b, s) in got]
        v = [np.mean([x - y for x, y in p if x is not None and y is not None]) for s in s_ok for p in [[(val(got[t, a, s], sp, sc), val(got[t, b, s], sp, sc)) for sp in ("Test", "D_U")]] if any(x is not None and y is not None for x, y in p)]
        return float(np.mean(v)) if v else None
    kinds = ["RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG", "MNG-ind"]
    md += ["\n## Training, the same differences with every scorer (mean of Test All and D_U All; MNG-ind: Test only)",
           table([[FULL[t], f"{a} minus {b}"] + [f(cross(t, a, b, sc), "+") for sc in kinds] for t, a, b in tv], ["set", "difference"] + kinds)]
    if any("pt14" in k[1] or k[1] == "BaCon slow" for k in got):
        two, say = ("in100", "c100ir100"), []
        num = lambda v: ", ".join(f"{n} {x:+.2f}" for n, x in v)
        fine = lambda a, b: (lambda v: None if None in v else float(np.mean(v)))([tv.get((t, a, b)) for t in FINE])
        d = [("ImageNet", tv.get(("in100", "BaCon + pt14er", "BaCon + pt14e"))), ("CIFAR-100", tv.get(("c100ir100", "BaCon + pt14er", "BaCon + pt14e"))),
             ("Herbarium", tv.get(("herb", "BaCon + pt14r", "BaCon + pt14"))), ("Aircraft-Cars-CUB", fine("BaCon + pt14r", "BaCon + pt14"))]
        known = [x for x in d if x[1] is not None]
        r = "" if not known or np.mean([x for _, x in known]) <= 0 else "r"
        full = len(known) == 4
        say.append("- R: " + ("not known yet" if not known else f"{'use' if full else 'so far'} {'pt14r / pt14er' if r else 'pt14 / pt14e'} (r minus not r: {num(known)}, mean {np.mean([x for _, x in known]):+.2f}" + (")" if full else "; blocks missing, not final)")))
        v = [tv.get((t, "BaCon slow", "BaCon")) for t in two]
        slow = None if None in v else min(v) >= 1
        t1 = lambda a, b: (lambda v: "not known yet" if None in v else f"{'PASS' if np.mean(v) >= 1 and min(v) >= 0 else 'FAIL'} ({num(zip(('ImageNet', 'CIFAR-100'), v))}, mean {np.mean(v):+.2f})")([tv.get((t, a, b)) for t in two])
        say.append(f"- T1: pt14e{r} minus BaCon: " + t1(f"BaCon + pt14e{r}", "BaCon"))
        say.append("- T2: slow minus BaCon: " + ("not known yet" if slow is None else f"{'PASS' if slow else 'FAIL'} ({num(zip(('ImageNet', 'CIFAR-100'), v))})"))
        say.append(f"- T1 with the slower backbone{'' if slow else ' (counts only if T2 passes)'}: pt14e{r}s minus slow: " + t1(f"BaCon slow + pt14e{r}", "BaCon slow"))
        h, g = tv.get(("herb", f"BaCon + pt14{r}", "BaCon")), fine(f"BaCon + pt14{r}", "BaCon")
        say.append(f"- T3: pt14{r} minus BaCon: " + ("not known yet" if h is None or g is None else f"{'PASS' if h >= 0 and g >= 0 else 'FAIL'}") + " (" + num([x for x in (("Herbarium", h), ("mean of Aircraft, Cars, CUB", g)) if x[1] is not None]) + ")")
        for t in two:
            fz = [mean(t, "DINOv2 frozen", sp, "MNG") for sp in ("Test", "D_U")]
            if None not in fz:
                say.append(f"- {FULL[t]}, against frozen DINOv2 with the same grouping (Test All / D_U All, {fz[0]:.1f} / {fz[1]:.1f}): " + "; ".join(
                    f"{x} {mean(t, x, 'Test', 'MNG') - fz[0]:+.1f} / {mean(t, x, 'D_U', 'MNG') - fz[1]:+.1f}" for x in arms(t) if x.startswith("BaCon") and "authors" not in x and "DINO" not in x and mean(t, x, "D_U", "MNG") is not None))
        a, b = (f"BaCon slow + pt14e{r}", "BaCon slow") if slow else (f"BaCon + pt14e{r}", "BaCon")
        x = {sc: [cross(t, a, b, sc) for t in two] for sc in ("RAW+KM", "RAW+CW")}
        say.append(f"- T4: {a} minus {b} with other groupings: " + ("not known yet" if any(None in v for v in x.values()) else (
            "PASS, may write 'better features'" if all(np.mean(v) >= 0 for v in x.values()) else "FAIL, write only 'helps together with the new grouping'") + " (" + "; ".join(
            f"{sc}: {num(zip(('ImageNet', 'CIFAR-100'), v))}, mean {np.mean(v):+.2f}" for sc, v in x.items()) + ")"))
        x = [[(lambda m1, m2: None if None in (m1, m2) else m1 - m2)(mean(t, a, sp, "MNG"), mean(t, "DINOv2 frozen", sp, "MNG")) for sp in ("Test", "D_U")] for t in two]
        say.append(f"- T5: {a} minus frozen DINOv2: " + "; ".join(f"{n} " + ("not known yet" if None in v else f"{'PASS' if np.mean(v) >= 0 else 'FAIL'} ({np.mean(v):+.2f})") for n, v in zip(("ImageNet", "CIFAR-100"), x)))
        md += ["\n### Rules R and T"] + say
    text = "\n".join(md) + "\n"
    (out / "report_mng.md").write_text(text, encoding="utf-8")
    print("\n## ".join(p for p in text.split("\n## ") if not p.startswith("Errors")))
    print(f"[written] {out / 'report_mng.md'} (the error tables are only there)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=str(HERE / "worktree_v8"))
    p.add_argument("--roots", default=";".join(str(GCD / x) for x in ("Ke_hoach_y_tuong_1_2", "research_redesign/evidence")), help="folders to search, separated by ;")
    p.add_argument("--out", default="report_mng")
    p.add_argument("--only", default="", help="score only runs whose name contains this text")
    p.add_argument("--no_frozen", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reg = registry()
    hit = find([Path(r.strip()) for r in a.roots.split(";") if r.strip()], reg)
    paths = {k: v for k, v in hit.items() if v}
    if not a.no_frozen:
        paths.update({k: (f"frozen_{k[0]}", f) for k, f in frozen().items() if f.is_file()})
    miss = {}
    for k in reg:
        if k not in paths:
            miss.setdefault(k[:2], []).append(k[2])
    print(f"{len(paths)} runs found. Missing: " + ("; ".join(f"{t} {arm} seeds {s}" for (t, arm), s in miss.items()) or "none"), flush=True)
    if a.list:
        for k, (n, f) in sorted(paths.items()):
            print("  ", *k, "|", n, "|", f)
        return
    cf, cache = out / "scores_cache.csv", {}
    if cf.is_file():
        with open(cf, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if all(r.get(q) for q in COLS):  # a cache from before the columns Many, Med, Few, Std is scored again
                    cache[r["run"], r["split"], r["scorer"]] = {q: float(r[q]) for q in COLS}
    old = {n for n, sp, _ in cache if sp == "Test" and (n, "Test", "RAW+KM-ind") not in cache}  # a cache from before the columns 'ind'
    cache = {q: v for q, v in cache.items() if q[0] not in old}
    todo = [(k, n, f) for k, (n, f) in paths.items() if (n, "D_U", "MNG") not in cache and a.only in n]
    todo.sort(key=lambda x: (x[0][0] == "herb", x[0]))  # the slow set last
    if todo:
        sys.path.insert(0, str(Path(a.work).resolve()))
        from sowf_a6000 import ebward_plugin, eval_suite, metrics
        t0 = time.time()
        for i, (k, n, f) in enumerate(todo, 1):
            for (sp, sc), v in score_file((eval_suite, ebward_plugin, metrics), f, (0, 1, 2)).items():
                cache[n, sp, sc] = v
            with open(cf, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["run", "split", "scorer"] + COLS)
                w.writerows([[*q] + [round(v[c], 4) for c in COLS] for q, v in sorted(cache.items())])
            print(f"[{i}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {n}: D_U k-means {cache[n, 'D_U', 'RAW+KM']['All']:.1f}, Cap-Ward {cache[n, 'D_U', 'RAW+CW']['All']:.1f}, MNG {cache[n, 'D_U', 'MNG']['All']:.1f}", flush=True)
    got = {k: n for k, (n, _) in paths.items() if (n, "D_U", "MNG") in cache}
    with open(out / "all_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "features of", "seed", "run", "split", "scorer"] + COLS)
        for (t, arm, s), n in sorted(got.items()):
            for sp in ("D_U", "Test"):
                for sc in SCORERS + IND:
                    if (n, sp, sc) in cache:
                        w.writerow([t, arm, s, n, sp, sc] + [round(cache[n, sp, sc][q], 2) for q in COLS])
    report(got, cache, out)


if __name__ == "__main__":
    main()
