# Experiment Provenance Archive — PLDA / SOWF / Cap-Ward / SW-GCD

Created: 2026-12-29 | Branch: `archive/provenance-plda-cw-sw-20261229` (orphan archival branch — does NOT modify any development branch).

## Contents
- `source_snapshots/`: **7 exact effective source snapshots** (including deterministic runtime-patched E4 & V3 trees and byte-exact Kaggle Wave 5/8 `sowf_bundle`), with full SHA-256 index in `snapshots_index.json`.
- `runtime_patches/`: Uncommitted patches from `a6000_worktree` and `Alo_SEAL`.
- `launchers/`: Modal & CPU scripts for E4, Adversarial V2, and Investigation V3.
- `manifests/`: **163 individual per-run JSON manifests** linking each Run ID to its `snapshot_id`, `base_commit_sha`, and `effective_source_tree_sha256`.
- `logs/`: **118 sanitized `.log`/`.txt` files** with both `original_sha256` and `sanitized_sha256` recorded in `logs_sha256_index.json`.
- `source_diffs/`: Host comparison, V3 preregistration, claim ledger, and V2 reconciliation table.
- `verification/`: 12-point automated verification script and report JSON.
