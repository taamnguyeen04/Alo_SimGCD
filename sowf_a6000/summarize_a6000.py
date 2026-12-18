"""Summarize all completed A6000/Modal Kill-Test, 200-ep Trajectory, and Herb19/CIFAR100-LT Audit results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out_root",
        type=str,
        default="/media/RAID5Array/backup_home/tindd4/Alo_SimGCD/sowf_a6000_outputs",
    )
    args = ap.parse_args()
    root = Path(args.out_root)
    if not root.is_dir():
        print(f"[ERR] out_root does not exist: {root}")
        return

    # 1. Herbarium-19 & CIFAR-100-LT Ep0 Audit
    audit_csv = root / "ep0_audit" / "herb19_cifar100_ep0_audit.csv"
    if audit_csv.is_file():
        print("\n=== 1. Zero-Shot Ep0 Audit (CIFAR-100-LT & Herbarium-19) ===")
        with open(audit_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        hdr = f"{'Benchmark':26s} | {'TE RAW+KM':>9s} {'TE RAW+CW':>9s} {'TE PLDA+KM':>10s} {'TE PLDA+CW':>10s} {'TE H50+CW':>9s} | {'DU P+CW(M/m)':>13s} {'DU H50+CW(M/m)':>14s}"
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(
                f"{r['benchmark']:26s} | {float(r['raw_te_km']):9.2f} {float(r['raw_te_cw']):9.2f} "
                f"{float(r['plda_te_km']):10.2f} {float(r['plda_te_cw']):10.2f} {float(r['hyb50_te_cw']):9.2f} | "
                f"{float(r['plda_du_cw_mac']):6.2f}/{float(r['plda_du_cw_mic']):<6.2f} "
                f"{float(r['hyb50_du_cw_mac']):6.2f}/{float(r['hyb50_du_cw_mic']):<6.2f}"
            )

    # 2. All epoch_curve.csv milestones (includes in-progress runs!)
    curves = sorted(root.glob("*/epoch_curve.csv"))
    if curves:
        print("\n=== 2. Training Milestones (Test Primary + D_U Secondary, 3-Seed Locked Eval) ===")
        hdr = (
            f"{'Run Name':30s} {'Ep':>4s} | {'HEAD':>5s} {'RAW+KM':>6s} {'uFew':>5s} "
            f"{'RAW+CW':>6s} {'PLDA+CW':>7s} {'H50+CW':>6s} | {'Orc':>4s} {'10NN':>4s} | {'DU R_CW/P_CW':>13s}"
        )
        print(hdr)
        print("-" * len(hdr))
        all_rows: List[Dict] = []
        fieldnames: List[str] = []
        for cp in curves:
            with open(cp, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    all_rows.append(r)
                    for k in r.keys():
                        if k not in fieldnames:
                            fieldnames.append(k)
                    head_v = float(r.get("head_te_mac") or 0.0)
                    print(
                        f"{r['run_name']:30s} {int(r['epoch']):4d} | "
                        f"{head_v:5.2f} {float(r['raw_te_km']):6.2f} {float(r['raw_te_km_ufew']):5.1f} "
                        f"{float(r['raw_te_cw']):6.2f} {float(r['plda_te_cw']):7.2f} {float(r['hyb50_te_cw']):6.2f} | "
                        f"{float(r['raw_te_orc']):4.1f} {float(r['raw_te_10nn']):4.1f} | "
                        f"{float(r['raw_du_cw_mac']):6.2f}/{float(r['plda_du_cw_mac']):<6.2f}"
                    )
        agg = root / "all_milestones_summary.csv"
        if all_rows:
            with open(agg, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
                w.writeheader()
                w.writerows(all_rows)
            print(f"\nSaved combined CSV -> {agg}")

    # 3. Completed runs count
    done = sorted(root.glob("*/summary.json"))
    print(f"\nCompleted training runs (summary.json): {len(done)}")
    for p in done:
        s = json.loads(p.read_text(encoding="utf-8"))
        fm = s["final_metrics"]
        print(
            f"  [DONE] {s['run_name']:30s} ({s['train_sec']/60.0:5.1f} min) -> "
            f"TE RAW+KM={fm['raw_te_km']:.2f}, RAW+CW={fm['raw_te_cw']:.2f}, PLDA+CW={fm['plda_te_cw']:.2f}, H50+CW={fm['hyb50_te_cw']:.2f}"
        )


if __name__ == "__main__":
    main()
