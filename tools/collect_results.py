"""Collect final_metrics.json of many runs into one table (mean ± std over seeds).

    python tools/collect_results.py <dir with kaggle outputs> [--head head] [--csv out.csv]

Run names follow kaggle_push.py: simgcd_<dataset>_<config>[_dg][_dp][_t]_<imbN|ssb>_s<seed>.
Only final_metrics.json is read, i.e. LAST-epoch numbers (never the ORACLE lines).
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import numpy as np

NAME_RE = re.compile(r"^simgcd_(?P<ds>[a-z0-9]+)_(?P<cfg>.+)_(?P<split>imb\d+|ssb)_s(?P<seed>\d+)(?:_.*)?$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--head", default="head", choices=["head", "global", "km_cls", "km_concat"])
    ap.add_argument("--csv", default="")
    a = ap.parse_args()

    groups = defaultdict(list)
    for dirpath, _, files in os.walk(a.root):
        if "final_metrics.json" not in files:
            continue
        run = os.path.basename(dirpath)
        m = NAME_RE.match(run)
        key = (m["ds"], m["split"], m["cfg"]) if m else ("?", "?", run)
        fm = json.load(open(os.path.join(dirpath, "final_metrics.json"), encoding="utf-8"))
        row = {}
        for split in ("test", "du"):
            h = fm["splits"].get(split, {}).get(a.head)
            if h:
                row.update({f"{split}_{k}": 100 * h[k] for k in ("all", "old", "new")})
        row["seed"] = int(m["seed"]) if m else -1
        row["fix"] = fm.get("fix_version")
        groups[key].append(row)

    cols = ["test_all", "test_old", "test_new", "du_all", "du_old", "du_new"]
    out = []
    print(f"head = {a.head}   (mean ± std over seeds; n = number of seeds)")
    print(f"{'dataset':8s} {'split':6s} {'config':28s} n  " + "  ".join(f"{c:>13s}" for c in cols))
    for (ds, sp, cfg), rows in sorted(groups.items()):
        cells = []
        rec = {"dataset": ds, "split": sp, "config": cfg, "n": len(rows),
               "seeds": ",".join(str(r["seed"]) for r in rows)}
        for c in cols:
            v = np.array([r[c] for r in rows if c in r], dtype=float)
            if len(v):
                cells.append(f"{v.mean():6.2f}±{v.std(ddof=1) if len(v) > 1 else 0:4.2f}")
                rec[c], rec[c + "_std"] = round(float(v.mean()), 2), round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 2)
            else:
                cells.append(f"{'-':>13s}")
        print(f"{ds:8s} {sp:6s} {cfg:28s} {len(rows)}  " + "  ".join(f"{x:>13s}" for x in cells))
        out.append(rec)
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in out for k in r}))
            w.writeheader()
            w.writerows(out)
        print("written", a.csv)


if __name__ == "__main__":
    main()
