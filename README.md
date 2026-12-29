# MNG Experiment Provenance Archive (2026-12-29)

Dedicated immutable archival branch **`archive/provenance-mng-20261229`** on `Alo_SimGCD` for the **MNG (Mutual-Neighbour Grouping)** research track and its predecessor ProtoTail/OOD campaigns (`part_w`, `v8`..`v14`, `tach_truoc_26_12`, `chia_luc_hoc`, `ood_truoc_28_12`, `sua_nhanh_novel_28_12`, `nhan_gia_duoi_28_12`).

> **Note:** This branch does **NOT** modify `main`, `herb-proto-ablation`, `sowf-a6000-v1`, or `archive/provenance-plda-cw-sw-20261229`.
> No large binaries (`.pt`, `.pth`, `.npz`, `.npy`, datasets) or secrets/tokens are stored here.

## Structure
- `source_snapshots/grouping_evaluation/`: Exact snapshots of `mng_group.py`, `score_mng.py`, `ablate_mng.py`, `kmeans_tac_gia.py`, `02_check_v14.py`, `proto_evidence.py`, `report_v8.py`, `resume_ckpt.py`, `run_jobs.py`, `cache_images.py`.
- `launchers/<campaign>/`: Historical launchers and runtime patch scripts (`01_make_worktree.py`, `modal_*.py`, `kaggle_*.py`, etc.) across all campaigns.
- `configs/`: Job maps (`kernel_map.json`, `step15_map.json`).
- `metrics/`: Immutable copies of raw score CSVs (`all_scores.csv`, `ablation_scores.csv`, 102-run 3-host ablation CSV, `kmeans_tac_gia.csv`, `scores_cache.csv` v8e..v11).
- `manifests/`: Complete relational provenance manifests (`mng_provenance_registry.json`, `log_registry.csv`, `train_run_registry.csv`, `feature_registry.csv`, `file_hashes_sha256.csv`, etc.).
- `verification/`: Automated provenance verification script and report (`verify_mng_provenance.py`, `verification_report.json`).

## Provenance Honesty Statement
- This commit SHA is **`archive_commit_sha`**, NOT `original_execution_commit_sha`.
- Historical training runs built from local `worktree_v8` (copied from `a6000_worktree` + runtime patched by `01_make_worktree.py`) are accurately graded `RECOVERED` or `PARTIAL` — never inflated to `VERIFIED` without an execution-bound immutable git SHA.
