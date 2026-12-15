"""Collect final_metrics.json of many runs into one table (mean ± std over seeds).

    python tools/collect_results.py <dir with kaggle outputs> [--head head] [--csv out.csv]

Run names follow kaggle_push.py:
    simgcd_<dataset>_<config>[_dg][_dp][_t]_<imbN|ssb>_s<seed>[_<recipe>][_<suffix>].
Recipe is inferred from effective_config.json (head_warmup_epochs, bb_ramp_epochs, bb_lr_scale).
Only final_metrics.json is read, i.e. LAST-epoch numbers (never the ORACLE lines).
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from lpft import recipe_name  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NAME_RE = re.compile(r"^simgcd_(?P<ds>[a-z0-9]+)_(?P<cfg>.+)_(?P<split>imb\d+|ssb|lt)_s(?P<seed>\d+)(?:_.*)?$")

ACC_KEYS = (
    "all", "old", "new",
    "known_many", "known_med", "known_few",
    "novel_many", "novel_med", "novel_few",
)

COLS = (
    [f"test_{k}" for k in ACC_KEYS] + ["test_effrank"]
    + [f"du_{k}" for k in ACC_KEYS] + ["du_effrank"]
    + ["bb_rel_drift"]
)

DISPLAY_COLS = [
    "test_all", "test_old", "test_new",
    "test_known_few", "test_novel_few", "test_effrank",
    "du_all", "du_old", "du_new",
    "du_known_few", "du_novel_few", "du_effrank",
    "bb_rel_drift",
]


def _infer_recipe(dirpath):
    ec_path = os.path.join(dirpath, "effective_config.json")
    if not os.path.isfile(ec_path):
        return "off"
    with open(ec_path, encoding="utf-8") as f:
        ec = json.load(f)
    return recipe_name(
        ec.get("head_warmup_epochs", 0),
        ec.get("bb_ramp_epochs", 0),
        ec.get("bb_lr_scale", 1.0),
    )


def collect(root, head="head"):
    groups = defaultdict(list)
    for dirpath, _, files in os.walk(root):
        if "final_metrics.json" not in files:
            continue
        run = os.path.basename(dirpath)
        m = NAME_RE.match(run)
        rec = _infer_recipe(dirpath)
        key = (m["ds"], m["split"], m["cfg"], rec) if m else ("?", "?", run, rec)
        with open(os.path.join(dirpath, "final_metrics.json"), encoding="utf-8") as f:
            fm = json.load(f)
        row = {}
        for split in ("test", "du"):
            h = fm.get("splits", {}).get(split, {}).get(head)
            if h:
                for k in ACC_KEYS:
                    if h.get(k) is not None:
                        row[f"{split}_{k}"] = 100.0 * float(h[k])
            er = (fm.get("effrank") or {}).get(split)
            if er is not None:
                row[f"{split}_effrank"] = float(er)
        dr = fm.get("bb_rel_drift")
        if dr is not None:
            row["bb_rel_drift"] = float(dr)
        row["seed"] = int(m["seed"]) if m else -1
        row["fix"] = fm.get("fix_version")
        row["m1"] = fm.get("m1_version")
        groups[key].append(row)

    out = []
    for (ds, sp, cfg, recipe), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r["seed"])
        rec = {
            "dataset": ds,
            "split": sp,
            "config": cfg,
            "recipe": recipe,
            "n": len(rows),
            "seeds": ",".join(str(r["seed"]) for r in rows),
        }
        for c in COLS:
            v = np.array([r[c] for r in rows if c in r], dtype=float)
            if len(v):
                mean = float(v.mean())
                std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
                ndig = 6 if c == "bb_rel_drift" else 2
                rec[c] = round(mean, ndig)
                rec[c + "_std"] = round(std, ndig)
        out.append(rec)
    return out


def _fmt_cell(rec, col):
    if col not in rec:
        return f"{'-':>13s}"
    if col == "bb_rel_drift":
        return f"{rec[col]:.4f}±{rec[col + '_std']:.4f}"
    return f"{rec[col]:6.2f}±{rec[col + '_std']:4.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--head", default="head", choices=["head", "global", "km_cls", "km_concat"])
    ap.add_argument("--csv", default="")
    a = ap.parse_args()

    out = collect(a.root, head=a.head)
    print(f"head = {a.head}   (mean ± std over seeds; n = number of seeds)")
    header = (f"{'dataset':8s} {'split':6s} {'config':22s} {'recipe':7s} n  "
              + "  ".join(f"{c:>14s}" for c in DISPLAY_COLS))
    print(header)
    for rec in out:
        cells = [_fmt_cell(rec, c) for c in DISPLAY_COLS]
        print(f"{rec['dataset']:8s} {rec['split']:6s} {rec['config']:22s} {rec['recipe']:7s} "
              f"{rec['n']:<2d} " + "  ".join(f"{x:>14s}" for x in cells))

    if a.csv:
        base_fields = ["dataset", "split", "config", "recipe", "n", "seeds"]
        metric_fields = [f for c in COLS for f in (c, c + "_std")]
        fieldnames = base_fields + metric_fields
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(out)
        print("written", a.csv)


if __name__ == "__main__":
    main()
