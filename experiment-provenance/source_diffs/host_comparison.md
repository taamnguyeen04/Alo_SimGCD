# Code-Level Host Comparison & Structural Bottleneck Audit (Phase 1.2)

Verified directly from source files:
- **BaCon v5:** `C:\Users\tam\Documents\GitHub\BaCon\.worktrees\ijcai-v5\v5\src\prototail_gcd\baselines\bacon\{adapter.py,losses.py,model.py}` & `training/engine.py`
- **SimGCD:** `D:\gcd-hosts\SimGCD\{train.py,model.py,lpft.py,part_modules.py,ebward_v2.py}`
- **Alo_SelEx:** `D:\gcd-hosts\Alo_SelEx\methods\contrastive_training\contrastive_training.py` & `prototail/{selex_plugin.py,ebward_v2.py}`

## 1. Architectural & Objective Diff Across the 3 Hosts

| Dimension | **BaCon** (NeurIPS 2024, v5) | **SimGCD** (ICCV 2023) | **Alo_SelEx** (ECCV 2024) |
|---|---|---|---|
| **Backbone(s)** | **2 decoupled ViT-B/14** (`classification_backbone` + `contrastive_backbone`, shared frozen prefix blocks 0..10) | **1 shared ViT-B/14** (block 11 unfrozen) | **1 shared ViT-B/14 reg4** (block 11 unfrozen) |
| **Head / Projection** | `CosineClassifier` (768→C) + MLP `BaConProjectionHead` | `DINOHead` (768→256→C prototypes, L2-normed) | `DINOHead` (768→65,536-dim projection, no C-way parametric classifier) |
| **Batch Composition** | Balanced 50% `D_L` / 50% `D_U` (`BS=128`, 2 views) | Balanced 50% `D_L` / 50% `D_U` (`BS=128`, 2 views) | Balanced 50% `D_L` / 50% `D_U` (`BS=128`, 2 views) |
| **Supervised Objective** | `CE(logits/0.1)` (optionally `- logit_adj`) on `D_L` + `SupCon` on CL branch | `CE(logits/0.1)` on `D_L` + `SupCon` on `proj` | `SupCon` on `D_L` (`features`) |
| **Unsupervised / Discovery Objective** | `DistillLoss` (EMA teacher) + `distribution_regularizer(logits, freqs)` + `InfoNCE` + `soft_pseudo_label_contrastive_loss` (after warmup) | `DistillLoss` (student/teacher self-distill) + **`memax_weight * me_max(avg_probs)`** + `InfoNCE` | Multi-level `SSKM` hierarchy (`C, C/2, ...`) → confusion-weighted `InfoNCE` (label smoothing) + **hierarchical `SupCon` on sub-dimensions** `[:dim/2^(i+1)]` |
| **Native Evaluator** | K-Means (`sklearn`) on CL branch CLS (`z_cls`) | Parametric head argmax (`logits`) | `kmeans_pytorch` (random init, 1-shot) on `Test`; `SSKM` on `D_U` |
| **Recipe Diff (`M1`/`M2`)** | `M2` = LP-FT (5 ep head warmup + 3 ep ramp + `0.2×` BB LR) + ep0 distill. **Differs from original BaCon.** | `Plain` = original SimGCD; `M1` = adds LP-FT. | `Base` = original SelEx (only safe-FP16 & speed fixes). |

## 2. Exact Code-Level Root Causes of Long-Tail Failure in Each Host

### A. SimGCD (`train.py` L542–558) — **Batch-Quota Crowding by `me_max`**
- `avg_probs = (native_out / 0.1).softmax(dim=1).mean(dim=0)` averages over **ALL `2B` views (`50% D_L + 50% D_U`)** and maximizes entropy (`target = 1/C` per class, so `K/C = 0.50` total mass on Known columns `0..K-1`).
- Because `50%` of the batch is `D_L` (100% Known, trained with sharp CE at `T=0.1`), `D_L` **already consumes nearly the entire `0.50` Known mass quota**!
- Consequently, `me_max` mathematically **forces `D_U` Known samples out of columns `0..K-1` and into Novel columns `K..C-1`** (empirically verified: **`46.6%` of `D_U` Known samples are pushed to Novel columns**, and representation quality degrades after ep 10 from `69.96% → 64.00%`).
- **Why naive `EB-v2` fix failed (`Test -14.7 pp`):** Replacing `me_max` with `du_eb_prior_loss` forced raw unadjusted logits on `D_U` to match an `IR=213` distribution, suppressing tail columns (`Kn med = 1`) and collapsing `EffRank` (`486 → 391`).

### B. BaCon (`losses.py` L231–293, `adapter.py` L202–223) — **Unaligned Novel Prior + Evaluation Fragmentation**
- `estimate_class_frequencies` runs standard K-Means ($K=C$) on `D_L ∪ D_U` (which already fragments Head classes under `IR=213`), then sorts unmatched novel cluster counts descending (`L290`) and writes them into `estimate[K:]` **without aligning to classifier novel columns**!
- Because the CL branch is decoupled from CE, BaCon preserves high `10-NN` purity (`89.97% Test / 93.91% D_U`), yet standard K-Means / SSKM at inference drops **`-17.7 pp` to `-21.7 pp`** below its `10-NN` ceiling on `D_U` (`72.22%` vs `93.91%`).
- Adding `P0` (Part-Slot CE) injects extra Known CE directly into the shared backbone/logits, hurting Novel across all 3 hosts (`C08`, `C10`, `C13`).

### C. Alo_SelEx (`contrastive_training.py` L359–443) — **Balanced L0 SSKM + Unweighted $O(n_c^2)$ Head Domination in Hierarchical `SupCon`**
- At Level 0, SelEx clusters `D_L ∪ D_U` with balanced `SSKM` → fractures Novel Head on `D_U` (`D_U Novel = 55%`) and biases `Test` via `D_L` anchors (`SSKM Test = 78.16%`, `uTail = 52.82%`).
- In `EB-v2`, replacing L0 with Long-Tail `EB-Hier` boosted `D_U` (`+13.1 pp`) but crashed `Test Cap-Ward` (`-4.68 pp`, `Leak 7.4% → 16.4%`) because `sup_con_crit` (`L437`) averages over **samples**, giving a Head cluster of size $n_c$ gradient weight scaling as $O(n_c)$ in batch frequency × $O(n_c)$ positive pairs inside the batch — starving Tail classes on balanced `Test`.
