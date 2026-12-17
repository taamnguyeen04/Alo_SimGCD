"""Zero-retrain Full LT-GCD Table Evaluator (All / Old / New / Many / Med / Few / kMany..kFew / uMany..uFew).

Reads saved `final_features.npz` from every finished run under `--out_root` and outputs a complete
publication-ready CSV (`full_mmf_table.csv`) + clean terminal table for:
  - HEAD (parametric logits, when available)
  - RAW + KM
  - RAW + Cap-Ward (no double-whitening for SW-GCD)
  - PLDA + Cap-Ward
  - Hyb50 + Cap-Ward
on BOTH Held-Out Test (primary) and D_U (secondary), averaged across 3 locked seeds.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sowf_a6000 import ebward_plugin as ebp
from sowf_a6000.eval_suite import fit_hyb50_space, run_greedy_kmeans_gpu
from sowf_a6000.metrics import evaluate_predictions
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm


def _overall_mmf(y_true: np.ndarray, y_pred: np.ndarray, C: int, K: int, counts: np.ndarray) -> Dict[str, float]:
    """Return evaluate_predictions() + overall Many / Med / Few (top/mid/bot 1/3 across all C classes)."""
    from sowf_a6000.metrics import hungarian_match

    m = evaluate_predictions(y_true, y_pred, C, K, counts)
    mapped, _ = hungarian_match(y_true, y_pred)
    correct = (mapped == y_true)
    pca = np.full(C, np.nan, dtype=np.float64)
    for c in range(C):
        mask = (y_true == c)
        if mask.any():
            pca[c] = 100.0 * float(correct[mask].mean())
    order = np.argsort(-counts, kind="stable")
    t1, t2 = C // 3, (2 * C) // 3
    m["many"] = float(np.nanmean(pca[order[:t1]]))
    m["med"] = float(np.nanmean(pca[order[t1:t2]]))
    m["few"] = float(np.nanmean(pca[order[t2:]]))
    return m


def _avg_dicts(items: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ("macro_all", "macro_old", "macro_new", "many", "med", "few", "k_head", "k_med", "k_few", "u_head", "u_med", "u_few", "micro_all")
    return {k: round(float(np.nanmean([d[k] for d in items])), 2) for k in keys}


def eval_npz(npz_path: Path, seeds=(0, 1, 2), include_du: bool = False) -> List[Dict]:
    d = np.load(npz_path)
    run_name = npz_path.parent.name
    xl, yl = l2_norm(d["x_lab"]), np.asarray(d["y_lab"], dtype=np.int64)
    xu, yu = l2_norm(d["x_du"]), np.asarray(d["y_du"], dtype=np.int64)
    xt, yt = l2_norm(d["x_test"]), np.asarray(d["y_test"], dtype=np.int64)
    C, K = int(d["num_classes"]), int(d["num_known"])
    counts = np.bincount(np.concatenate([yl, yu]), minlength=C)

    tr_p = SpectralOpenWorldFilter(mode="wiener", shrinkage="oas", gamma_floor=1.0, wiener_p=0.5).fit(xl, yl, xu)
    spaces = {
        "RAW": (xl, xu, xt),
        "PLDA": (tr_p.transform(xl), tr_p.transform(xu), tr_p.transform(xt)),
        "Hyb50": fit_hyb50_space(xl, yl, xu, xt),
    }

    rows: List[Dict] = []
    splits = [("Test", xt, yt, d["logits_test"] if "logits_test" in d else None)]
    if include_du:
        splits.append(("DU", xu, yu, d["logits_du"] if "logits_du" in d else None))

    for sp_name, x_raw, y_gt, logits in splits:
        if logits is not None and logits.shape[1] == C and np.abs(logits).sum() > 0:
            m_head = _avg_dicts([_overall_mmf(y_gt, logits.argmax(axis=1), C, K, counts)])
            rows.append({"run_name": run_name, "split": sp_name, "method": "HEAD", **m_head})

        kf = min(len(x_raw), 2 * C)
        for tag, (xls, xus, xts) in spaces.items():
            xe = xts if sp_name == "Test" else xus
            if tag == "RAW":
                km_list = [_overall_mmf(y_gt, run_greedy_kmeans_gpu(xe, C, seed=s), C, K, counts) for s in seeds]
                rows.append({"run_name": run_name, "split": sp_name, "method": "RAW+KM", **_avg_dicts(km_list)})
            cw_list = []
            for s in seeds:
                fine = run_greedy_kmeans_gpu(xe, kf, seed=s)
                pred = ebp.eb_ward_merge(xe, C, xl=xls, yl=yl, fine_labels=fine, mode="cap_ward")["pred"]
                cw_list.append(_overall_mmf(y_gt, pred, C, K, counts))
            rows.append({"run_name": run_name, "split": sp_name, "method": f"{tag}+CW", **_avg_dicts(cw_list)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=str, default="/media/RAID5Array/backup_home/tindd4/Alo_SimGCD/sowf_a6000_outputs")
    ap.add_argument("--filter", type=str, default="", help="Optional substring filter on run_name")
    ap.add_argument("--include_du", action="store_true", default=False)
    args = ap.parse_args()

    root = Path(args.out_root)
    npzs = sorted(root.glob("*/final_features.npz"))
    if args.filter:
        npzs = [p for p in npzs if args.filter in p.parent.name]
    if not npzs:
        print(f"[WARN] No final_features.npz found under {root}")
        return

    all_rows: List[Dict] = []
    hdr = (
        f"{'Run Name':30s} {'Sp':4s} {'Method':8s} | {'All':>5s} {'Old':>5s} {'New':>5s} | "
        f"{'Many':>5s} {'Med':>5s} {'Few':>5s} | {'kM':>5s} {'kMd':>5s} {'kF':>5s} | {'uM':>5s} {'uMd':>5s} {'uF':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for p in npzs:
        for r in eval_npz(p, include_du=args.include_du):
            all_rows.append(r)
            print(
                f"{r['run_name']:30s} {r['split']:4s} {r['method']:8s} | "
                f"{r['macro_all']:5.1f} {r['macro_old']:5.1f} {r['macro_new']:5.1f} | "
                f"{r['many']:5.1f} {r['med']:5.1f} {r['few']:5.1f} | "
                f"{r['k_head']:5.1f} {r['k_med']:5.1f} {r['k_few']:5.1f} | "
                f"{r['u_head']:5.1f} {r['u_med']:5.1f} {r['u_few']:5.1f}",
                flush=True,
            )

    csv_p = root / "full_mmf_table.csv"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved full MMF table -> {csv_p}")


if __name__ == "__main__":
    main()
