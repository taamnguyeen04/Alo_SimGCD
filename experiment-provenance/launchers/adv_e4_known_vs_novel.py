"""Adversarial Investigation v2 — Track A5 (Part 1): Full Known vs Novel & MMF Decomposition of ALL E4 Runs
+ Track A8: Matched-N Artifact Verification.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
import pandas as pd

PULLED = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\pulled_artifacts")
OUT = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    dfs = []
    for f in sorted(PULLED.glob("*_full_mmf_table.csv")):
        d = pd.read_csv(f)
        d["src"] = f.stem.split("_")[0]
        dfs.append(d)
    for f in [
        Path(r"D:\gcd-hosts\icml_investigation_20261228\results\kaggle_in100_shuffled_known\sowf_out\full_mmf_table.csv"),
        Path(r"D:\gcd-hosts\icml_investigation_20261228\results\kaggle_in100_within_only\sowf_out\full_mmf_table.csv"),
    ]:
        if f.is_file():
            d = pd.read_csv(f)
            d["src"] = "kaggle"
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["run_name", "split", "method"])
    df.to_csv(OUT / "a5_all_e4_mmf_combined.csv", index=False)
    print("Columns:", list(df.columns))

    # Print exact Test & DU breakdown for Aircraft, CIFAR-100, IN100-LT
    for ds_pat, title in [("e4_air", "AIRCRAFT"), ("e4_c100ir50", "CIFAR-100 IR50"), ("e4_in100", "IN100-LT")]:
        print(f"\n==================== {title} (Test: macro_all | macro_old | macro_new | k_few | u_few) ====================")
        sub = df[df["run_name"].str.contains(ds_pat) & (df["split"] == "Test") & (df["method"].isin(["HEAD", "RAW+KM", "RAW+CW", "PLDA+CW"]))]
        cols = ["run_name", "method", "macro_all", "macro_old", "macro_new", "k_head", "k_med", "k_few", "u_head", "u_med", "u_few"]
        print(sub[cols].sort_values(["method", "run_name"]).to_string(index=False))

    # Print 3-seed paired Known vs Novel means on Aircraft & CIFAR-100
    print("\n==================== 3-SEED PAIRED KNOWN vs NOVEL SUMMARY ====================")
    for ds_title, pat_list in [
        ("AIRCRAFT", [
            (r"e4_air.*random_basis", "Random-Basis"),
            (r"e4_air.*l2sp_feat", "L2-SP"),
            (r"e4_air.*raw_cal", "Raw-Cal"),
            (r"e4_air.*shuffled_known", "Shuffled-Known"),
            (r"e4_air.*closer", "CloSeR-reimpl"),
            (r"e4_air.*lr02_tuned", "Host-LR0.2"),
            (r"e4_air.*within_only", "Within-Only"),
            (r"e4_air.*dual_pow", "Dual-Pow"),
        ]),
        ("CIFAR-100 IR50", [
            (r"e4_c100ir50.*shuffled_known", "Shuffled-Known"),
            (r"e4_c100ir50.*random_basis", "Random-Basis"),
            (r"e4_c100ir50.*raw_cal", "Raw-Cal"),
            (r"e4_c100ir50.*zca_total", "Total-ZCA"),
            (r"e4_c100ir50.*wiener", "Wiener"),
            (r"e4_c100ir50.*within_only", "Within-Only"),
            (r"e4_c100ir50.*lr02_tuned", "Host-LR0.2"),
            (r"e4_c100ir50.*dual_pow", "Dual-Pow"),
        ]),
    ]:
        print(f"\n--- {ds_title} ---")
        for meth in ["RAW+KM", "PLDA+CW"]:
            print(f"  [{meth}]")
            for pat, lbl in pat_list:
                s = df[df["run_name"].str.contains(pat, regex=True) & (df["split"] == "Test") & (df["method"] == meth)]
                if len(s) == 0:
                    continue
                print(f"    {lbl:16s} (n={len(s)}) | All={s['macro_all'].mean():5.2f} | Old={s['macro_old'].mean():5.2f} | New={s['macro_new'].mean():5.2f} | kF={s['k_few'].mean():5.2f} | uF={s['u_few'].mean():5.2f}")

    # Also read ALL 36 modal_pulled summary.json files (which cover s1/s2/lr02/raw_cal/l2sp even if full_mmf_table missed them!)
    print("\n==================== ALL 36 MODAL summary.json: OLD vs NEW (Exact) ====================")
    mp_rows = []
    for sj in sorted(Path(r"D:\gcd-hosts\icml_investigation_20261228\results\modal_pulled").rglob("summary.json")):
        d = json.loads(sj.read_text(encoding="utf-8"))
        fm = d.get("final_metrics", d)
        rname = d.get("run_name", sj.parent.name)
        if not (rname.startswith("e4_air") or rname.startswith("e4_c100")):
            continue
        # Note: for Aircraft K=50/100 (50% Old, 50% New) -> Old = 2*All - New; for C100 K=80/100 (80% Old, 20% New) -> Old = (All - 0.2*New)/0.8
        is_c100 = "c100" in rname
        w_new = 0.2 if is_c100 else 0.5
        def _old(all_v, new_v):
            if all_v is None or new_v is None: return float("nan")
            return (all_v - w_new * new_v) / (1.0 - w_new)
        mp_rows.append({
            "run_name": rname,
            "HEAD_All": fm.get("head_te_mac"), "HEAD_Old": fm.get("head_te_old"), "HEAD_New": fm.get("head_te_new"),
            "KM_All": fm.get("raw_te_km"), "KM_Old": _old(fm.get("raw_te_km"), fm.get("raw_te_km_new")), "KM_New": fm.get("raw_te_km_new"), "KM_uF": fm.get("raw_te_km_ufew"),
            "PCW_All": fm.get("plda_te_cw"), "PCW_Old": _old(fm.get("plda_te_cw"), fm.get("plda_te_cw_new")), "PCW_New": fm.get("plda_te_cw_new"), "PCW_uF": fm.get("plda_te_cw_ufew"),
        })
    mp_df = pd.DataFrame(mp_rows).drop_duplicates(subset=["run_name"]).sort_values("run_name")
    mp_df.to_csv(OUT / "a5_e4_36runs_old_new_exact.csv", index=False)
    print(mp_df.to_string(index=False, float_format=lambda x: f"{x:5.2f}"))

    # Verify Matched-N raw JSON artifacts
    print("\n==================== MATCHED-N VERIFIED ARTIFACTS ====================")
    for fn in ["tam04_matchedN_bal_frozen_summary.json", "tam04_matchedN_bal_trained_summary.json"]:
        d = json.loads((PULLED / fn).read_text(encoding="utf-8"))
        fm = d.get("final_metrics", d)
        print(f"  {fn}: HEAD={fm.get('head_te_mac'):.2f} (Old={fm.get('head_te_old'):.2f} New={fm.get('head_te_new'):.2f}) | "
              f"RAW+KM={fm.get('raw_te_km'):.2f} (New={fm.get('raw_te_km_new'):.2f}) | "
              f"PLDA+CW={fm.get('plda_te_cw'):.2f} (New={fm.get('plda_te_cw_new'):.2f}) | "
              f"DU_PLDA+CW={fm.get('plda_du_cw_mac'):.2f}")


if __name__ == "__main__":
    main()
