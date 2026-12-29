"""Early look at ImageNet-100-LT (Modal, epoch 60 of 100). CPU only; labels are used for scoring only.
  python -X utf8 score_scout.py --work worktree_v8 --roots runs_v13m --out report_v13m

Rule fixed on 25 December before the runs. Differences are minus BaCon, same seed, epoch 60, mean of RAW+KM and RAW+CW, mean over the seeds that exist.
A version is BAD if Test New <= -3.0 or Test All <= -1.5 or D_U All <= -3.0 (the stop rule of step 13).
  A  pt9_w30l not bad                                  -> pt9_w30l is final. Push the ImageNet kernels 13-14 of step 13.
  B  pt9_w30l bad, pt11_free not bad and better by >= 3.0 on Test New -> do not push 13-14. Tam decides between the two versions.
  C  both bad, or pt9_w30l bad and pt11_free hardly better            -> do not push 13-14. ImageNet-100-LT is reported as a limit of the method.
One seed is weak evidence: in earlier runs the difference of one seed scattered by 2.4 points on Test New and 1.0 on Test All (standard deviation).
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

ARMS = {"bacon": "BaCon", "pt9_w30l": "ours, locked (pt9_w30l)", "pt11_free": "ours + free 5 (pt11_free)"}
COL = {"Test All": ("raw_te_km", "raw_te_cw"), "Test New": ("raw_te_km_new", "raw_te_cw_new"), "D_U All": ("raw_du_km_mac", "raw_du_cw_mac")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=str(HERE / "worktree_v8"))
    p.add_argument("--roots", required=True)
    p.add_argument("--out", default="report_v13m")
    p.add_argument("--fast", action="store_true", help="only the curves, no N->K table (seconds)")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    from score_r7 import table
    runs = {}
    for root in a.roots.split(";"):
        for d, _, files in os.walk(root):
            m = re.fullmatch(r"v13m_in100_s(\d)_100ep_(\w+)", os.path.basename(d))
            if m and m.group(2) in ARMS and "epoch_curve.csv" in files:
                with open(Path(d) / "epoch_curve.csv", newline="", encoding="utf-8") as fh:
                    runs[m.group(2), int(m.group(1))] = (Path(d), {int(float(r["epoch"])): r for r in csv.DictReader(fh)})
    seeds = sorted({s for _, s in runs})
    rows, diff = [], {}
    for ep in (30, 40, 50, 60):
        for arm in ARMS:
            for s in seeds:
                r = runs.get((arm, s), (None, {}))[1].get(ep)
                if not r:
                    continue
                b, line = runs.get(("bacon", s), (None, {}))[1].get(ep), [ep, s, ARMS[arm]]
                for q, (k, c) in COL.items():
                    x, y = float(r[k]), float(r[c])
                    dz = (x + y - float(b[k]) - float(b[c])) / 2 if b else float("nan")
                    line.append(f"{x:.1f} / {y:.1f}" + ("" if arm == "bacon" or not b else f" ({dz:+.1f})"))
                    if arm != "bacon" and b:
                        diff.setdefault((arm, ep), {}).setdefault(q, []).append(dz)
                rows.append(line + [f"{float(r['raw_te_orc']):.1f}"])
    md = ["# ImageNet-100-LT, early look on Modal (stopped at epoch 60 of 100)", f"Seeds: {seeds}. Each cell: RAW+KM / RAW+CW (mean difference to BaCon of the same seed and epoch). The loss of our versions starts at epoch 30.",
          table(rows, ["epoch", "seed", "version", "Test All", "Test New", "D_U All", "true centres"])]
    d = {arm: {q: float(np.mean(v)) for q, v in diff[arm, 60].items()} for arm in ("pt9_w30l", "pt11_free") if (arm, 60) in diff}
    bad = {arm: not all(np.isfinite(list(v.values()))) or v["Test New"] <= -3.0 or v["Test All"] <= -1.5 or v["D_U All"] <= -3.0 for arm, v in d.items()}
    txt = "; ".join(f"{arm} " + ", ".join(f"{q} {v:+.1f}" for q, v in d[arm].items()) + (" = BAD" if bad[arm] else " = not bad") for arm in d)
    if "pt9_w30l" not in d:
        say = "NOT KNOWN YET: BaCon or pt9_w30l has no epoch 60"
    elif not bad["pt9_w30l"]:
        say = "A: pt9_w30l is final. Push kernels 13-14 of step 13"
    elif "pt11_free" not in d:
        say = "NOT KNOWN YET: pt9_w30l is bad, pt11_free has no epoch 60"
    elif not bad["pt11_free"] and d["pt11_free"]["Test New"] - d["pt9_w30l"]["Test New"] >= 3.0:
        say = "B: do not push kernels 13-14. Tam decides between pt9_w30l and pt11_free"
    else:
        say = "C: do not push kernels 13-14. ImageNet-100-LT is a limit of the method"
    md += ["\n## Decision (rule fixed before the runs)", f"**{say}**", txt or "no complete pair"]
    if not a.fast:
        sys.path.insert(0, str(Path(a.work).resolve()))
        from score_r13 import Q, score_one
        from sowf_a6000 import ebward_plugin, eval_suite, metrics
        rows = []
        for (arm, s), (path, _) in sorted(runs.items(), key=lambda x: (x[0][1], list(ARMS).index(x[0][0]))):
            if (path / "stop_features.npz").is_file():
                rows += [[s, ARMS[arm], sp, sc] + [f"{v[q]:.1f}" for q in Q] for sp, sc, v in score_one((eval_suite, ebward_plugin, metrics), path / "stop_features.npz")]
                print(f"[scored] {path.name}", flush=True)
        md += ["\n## Errors at epoch 60", "N->K and N->N' are % of Novel images, K->N is % of Known images, shares are % of all errors, starved = % of Novel classes that are the majority of no cluster.",
               table(sorted(rows, key=lambda r: (r[2] != "Test", r[3], r[0])), ["seed", "version", "split", "scorer"] + list(Q))]
    text = "\n".join(md) + "\n"
    (out / "report_v13m.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
