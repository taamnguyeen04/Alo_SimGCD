# Preregistration — Independent Investigation V3 (`20261228_v3`)

**Locked Timestamp:** 2026-12-28T16:31:00+07:00 (strictly BEFORE executing any new V3 experiment)  
**Scope:** SW-GCD plug-and-play investigation following `NCD_GCD (3).docx`. All V1/V2 numbers are treated as prior observations, NOT independent confirmation. Any post-hoc modification will be explicitly appended under `## Post-Hoc Amendments`.

## Global Statistical & Decision Rules (Locked)
- **Primary training endpoint (training-only claim):** Test **macro Novel** accuracy on **raw student features + fixed K-means** (`RAW+KM`, fixed restarts=10, clustering seed=0), reported alongside `Known`, `All`, `Novel Few`, `HEAD` (native head), and `D_U` separately. Filtered (`PLDA+CW`) metrics are reported separately as inference-assisted, NEVER used to prove training-only representation learning.
- **Practical effect threshold (reference criterion):** Novel gain `>= +1.0 pp` AND Known drop `<= 1.0 pp` (always accompanied by exact per-seed values, Mean ± SD, paired Δ, and sign flips).
- **Exact denominator verification:** On every confusion decomposition, verify `New_micro + N->K + N->N = 100.0%` and `ΔAll = (K/C)ΔKnown + (1-K/C)ΔNovel`.
- **Verdict labels:** `SUPPORTED`, `PARTIAL`, `REJECTED`, `UNRESOLVED`.

---

## Preregistered Experiment Entries

### Entry P0 — V2 Reconciliation & Implementation Audit
- **Question:** Do any V2 headline comparisons suffer from run-count mismatches (32 vs 36 vs 38), protocol mismatches (`Wiener β=0` vs `Dual-Pow β=0.2`, `Cap-Ward` vs `EB-Ward`), denominator mismatches, or implementation bugs (`known_perm` in A1, frozen `dist_prior` and untrained CE→CL logits in A2)?
- **Intervention:** Build exact `v2_reconciliation.csv` and `run_registry.csv` keyed by `(host, dataset, IR, seed, arm, split, decoder, beta, metric)`; write unit tests for sample alignment, λ=0 parity, permutation invariance, and denominator sum.
- **Falsification / Action:** Any V2 number that relies on mismatched protocols or buggy controls is invalidated and re-run cleanly.

### Entry B3 — Shuffled-Labels Paradox Resolution (Offline & Training)
- **Question:** Why does offline `Within (shuffled y_lab)` beat `Within (true y_lab)` on `audit_bacon_v3par` (`87.23–89.77%` vs `81.15–87.06%`), and why does E4 `Shuffled-Known` on `CIFAR-100 IR50` achieve `80.54%` RAW+KM Novel vs `75.03%` for `Dual-Pow`?
- **Competing Predictions:**
  - *H_B3a (Isotropic/Total Conditioning):* Shuffling `y_lab` across samples makes $\hat{\Sigma}_W^{\text{shuf}} \approx \hat{\Sigma}_T$ (global ZCA whitening), which removes dominant Known-class anisotropy and spreads Novel representations isotropically (improving Novel purity/kNN without true Known labels), while destroying Known-class discrimination.
  - *H_B3b (Mapping/Over-prediction Artifact):* Shuffled-Known inflates Novel accuracy mainly by shifting Hungarian matching or over-predicting Novel clusters (`K->N` surge) while collapsing Known (`60.31%`).
- **Intervention:** (1) Exact reproduction of `audit_bacon_v3par` offline whitening (fixed `0.9W + 0.1tr(W)I/d` AND repo OAS), comparing `Raw`, `Within(true)`, `Within(sample-shuffled, 3 seeds)`, `Total-ZCA(L)`, `Total-ZCA(L∪U)`, reporting `Known`, `Novel (mixed pool)`, `Novel-only`, `N->K`, `N->N`, `KM`, `ARI`, `NMI`, `pair P/R`, and predicted cluster-mass distribution; (2) Same full audit on E4 `CIFAR-100 IR50` and `Aircraft` `.npz` checkpoints.
- **Falsification:** If `Within(sample-shuffled)` matches or beats `Within(true)` on BOTH `Novel` (mixed pool & ARI) AND `Known` (within `-1.0 pp`), then true Known identity is NOT necessary for the whitening gain.

### Entry B2 — Does $W_K$ Actually Predict $W_N$ Better Than Unlabeled Controls?
- **Question:** On held-out Novel classes (and held-out pseudo-Novel splits of Known), does $W_K$ estimated from Known classes predict the directional within-class variance of $W_N$ better than unlabeled total covariance $T_L$, $T_{L\cup U}$, sample-shuffled $W_{\text{shuf}}$, diagonal/isotropic baselines, and matched-spectrum random orientations?
- **Competing Predictions:**
  - *H_B2a (Genuine Shared Nuisance Transfer):* Even after projecting out global anisotropy of $T$ (whitening by $T^{-1/2}$), $W_K$ correlates positively and significantly ($p < 0.01$ over 100 random matched-spectrum/orthogonal permutations) with $W_N$ across held-out Novel classes.
  - *H_B2b (Global Anisotropy Artifact):* Raw correlation between $W_K$ and $W_N$ is merely shared global anisotropy of $T$; once $T$ is removed, $W_K$ does not predict $W_N$ better than unlabeled $T$ or random matched-spectrum controls.
- **Endpoints:** Spearman rank correlation of directional variance, scale-calibrated log-variance MSE (calibrated on independent Known CV split), held-out Gaussian NLL, and band-wise $\gamma$ removal/inversion effect on Novel-Novel separation & rare-class pairs.
- **Falsification:** If $W_K$ fails to beat $T_{L\cup U}$ and matched-spectrum permutations after removing global $T$, **REJECT** the "shared nuisance transfer from Known to Novel" explanation and attribute gains to spectral conditioning / Known-class benefit.

### Entry B9 — Novelty Stress-Test vs RCA (JMLR 2005), XQDA (CVPR 2015), CloSeR, WCGT
- **Question:** Holding the relational distillation pipeline fixed, does SW-GCD's `(OAS-W, T, Wiener/Dual-Pow)` teacher beat classical `RCA` (pooled residual whitening $W^{-1/2}$, Bar-Hillel et al. JMLR 2005) and `XQDA` (Known-only intra/extra-class generalized eigenproblem with $1 - 1/\gamma$, Liao et al. CVPR 2015) on `Aircraft`, `CIFAR-100 IR50`, and `IN100-LT`?
- **Falsification:** If `RCA` or Known-only `XQDA` matches `SW-GCD` within `< 1.0 pp` Novel on `Aircraft` (the strongest SW-GCD setting), then algorithmic novelty of the open-world $\Sigma_T$ spectral filter is **REJECTED** (reducing novelty to empirical diagnosis + standard metric distillation).

### Entry A1-Fix & A2-Fix — Bug-Fixed Causal Gradient Replay (Modal GPU)
- **Question:** After fixing (1) true sample-level label shuffle (fixed across epochs, preserving histogram, same target for both views) vs class-renaming vs per-step random targets in A1, and (2) real EMA update of `dist_prior` + clean decoupling of `CE→CL` pseudo-loss (`cl_no_pseudo` vs `cl_with_frozen_ce` vs `full_bacon`) in A2, which loss terms genuinely cause Novel geometry degradation?
- **Controls:** Exact per-step parameter update norm + layer-wise norm matching, logging activation grad norm, param grad norm, post-momentum update norm, and cumulative displacement.
- **Budget:** 2 seeds × 15 epochs (375 steps) on Modal `tam04` (L4/A10G).

### Entry B5-Cross — Decisive Host × Dataset Cross-Check (Modal GPU)
- **Question:** Is the V2 "Two-Regime" split (`SW-GCD` helps Novel on `Aircraft/SimGCD`, not on `C100-IR50/BaCon`) truly a **Dataset/Regime** effect, or a **Host (`SimGCD` vs `BaCon`)** confound?
- **Competing Predictions:**
  - *H_Regime (Dataset-driven):* Crossing hosts preserves the pattern — `BaCon on Aircraft` still sees `SW-GCD` beat `Host LR=0.2` and `Raw-Cal` on `RAW+KM Novel` (`>= +1.0 pp`), while `SimGCD on C100-IR50` sees `Host LR=0.2` match/beat `SW-GCD`.
  - *H_Host (Host-driven confound):* Crossing hosts flips or erases the pattern (`BaCon on Aircraft` fails to benefit from `SW-GCD`, OR `SimGCD on C100-IR50` benefits strongly from `SW-GCD`).
- **Arms (minimum decisive matrix, seed 0 first, then seeds 1–2 if positive/borderline):**
  - `BaCon on Aircraft IR10`: `host_default`, `host_lr02`, `raw_cal`, `within_only`, `shuffled_sample`, `dual_pow` (100 ep).
  - `SimGCD on CIFAR-100 IR50`: `host_default`, `host_lr02`, `raw_cal`, `within_only`, `shuffled_sample`, `dual_pow` (100 ep).
- **Budget:** Modal `tam11` & `tam12` (parallel, ~35–45 min wall-clock).

### Entry B1 & B4 — Controlled Image-Pair Invariance & Teacher→Student Ranking vs Entropy Trace
- **Question (B1):** On real images with foreground segmentation masks (`CUB-200` masks if present locally, plus natural same-class/different-background & different-class/similar-background triplets), how invariant are `Frozen DINOv2`, `Host`, `Host LR=0.2`, `Teacher h(z)`, and `Raw Student` to background swaps vs sham cut-paste?
- **Question (B4):** Does SW-GCD's training effect come from **neighbor ranking** or merely **teacher distribution sharpness/entropy**?
- **Intervention (B4):** 4-way swap on same batch candidates & λ: (1) `Raw-Cal` (entropy-matched), (2) `Spectral` (`Dual-Pow`), (3) `Raw-Rank + Spectral-Probs`, (4) `Spectral-Rank + Raw-Probs`.
- **Falsification:** If `Raw-Rank + Spectral-Probs` matches `Spectral` within `< 1.0 pp` while `Spectral-Rank + Raw-Probs` drops to `Raw-Cal`, then ranking is NOT the causal mechanism (entropy shaping is).

---

## Post-Hoc Amendments
*(None yet — will log every deviation with timestamp here.)*
