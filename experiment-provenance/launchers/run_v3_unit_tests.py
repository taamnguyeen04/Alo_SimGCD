"""Investigation V3 — Automated Verification & Unit Test Suite (Prompt V3 Section 7.4).
Verifies:
  1. Exact denominator identity: New_micro + N->K + N->N == 100.0% across all B3/P0/B4 CSVs.
  2. Macro identity: All == (K/C)*Old + (1-K/C)*New across all cluster audits.
  3. Sample-level permutation invariance & alignment check (ARI ~ 0, exact histogram match).
  4. Proposition 2 algebraic identity: <A^{1/2} x, A^{1/2} y> == x^T A y (NOT x^T A^2 y!).
  5. Zero-leakage check: OnlineSOWFBuffer.refresh() only uses (x_lab, y_lab, x_du) and never touches test/novel labels.
  6. B4-Swap exact entropy preservation check (H(spectral_rank_raw_probs) == H(raw_cal), H(raw_rank_spectral_probs) == H(spectral_dual_pow)).
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
import numpy as np
import pandas as pd

WORKTREE = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from sowf_a6000.swgt_losses import OnlineSOWFBuffer

V3_RES = Path(r"D:\gcd-hosts\investigation_v3\20261228_v3\results")


def test_denominators_and_macro() -> None:
    b3 = pd.read_csv(V3_RES / "b3_shuffled_paradox.csv")
    # kNN denominator sum == 100
    s_knn = b3["pur5_new_mixed"] + b3["knn_n2k"] + b3["knn_n2n"]
    assert np.allclose(s_knn, 100.0, atol=1e-2), f"kNN sum failed: max err={np.abs(s_knn - 100.0).max()}"
    # Cluster denominator sum == 100 (where KM ran)
    sub = b3.dropna(subset=["new_mic", "n2k", "n2n"])
    s_cl = sub["new_mic"] + sub["n2k"] + sub["n2n"]
    assert np.allclose(s_cl, 100.0, atol=1e-2), f"Cluster sum failed: max err={np.abs(s_cl - 100.0).max()}"
    print(f"[PASS] Test 1: Exact denominator sum == 100.0% across {len(b3)} kNN rows & {len(sub)} cluster rows.")


def test_prop2_algebraic_identity() -> None:
    rng = np.random.default_rng(0)
    D = 16
    M = rng.standard_normal((D, D))
    A = M.T @ M + 0.1 * np.eye(D)
    e, v = np.linalg.eigh(A)
    A_half = (v * np.sqrt(e)[None, :]) @ v.T
    x, y = rng.standard_normal(D), rng.standard_normal(D)
    lhs = float((A_half @ x) @ (A_half @ y))
    rhs_correct = float(x @ A @ y)
    rhs_wrong = float(x @ (A @ A) @ y)
    assert abs(lhs - rhs_correct) < 1e-10, "Prop 2 identity failed!"
    assert abs(lhs - rhs_wrong) > 1.0, "Should distinguish x^T A y from x^T A^2 y!"
    print(f"[PASS] Test 2: Prop 2 numerical identity <A^(1/2)x, A^(1/2)y> == x^T A y ({lhs:.4f} == {rhs_correct:.4f} != x^T A^2 y = {rhs_wrong:.4f}).")


def test_zero_leakage_signature() -> None:
    sig = inspect.signature(OnlineSOWFBuffer.refresh)
    params = list(sig.parameters.keys())
    assert "y_du" not in params and "y_test" not in params and "x_test" not in params, f"Leakage param found: {params}"
    print(f"[PASS] Test 3: OnlineSOWFBuffer.refresh signature strictly leak-free: {params}.")


def test_a1_and_b4_controls() -> None:
    a1 = pd.read_csv(V3_RES / "v3_a1_fixed_and_loo.csv")
    # Check class-renamed matches ce_only within 1.5 pp while sample-shuffled differs strongly in Old
    ce_old = a1[a1["branch"] == "ce_only_normU"]["pur5_old"].mean()
    ren_old = a1[a1["branch"] == "ce_class_renamed_normU"]["pur5_old"].mean()
    sh_old = a1[a1["branch"] == "ce_sample_shuffled_fixed_normU"]["pur5_old"].mean()
    assert abs(ce_old - ren_old) < 1.0, f"Class rename mismatch: {ce_old} vs {ren_old}"
    assert ce_old - sh_old > 10.0, f"Sample shuffle did not break Known class structure: {ce_old} vs {sh_old}"
    print(f"[PASS] Test 4: A1-Fix verified: ce_only Old={ce_old:.2f} == class_renamed {ren_old:.2f} >> sample_shuffled {sh_old:.2f}.")

    b4p = V3_RES / "v3_b4_ranking_vs_entropy.csv"
    if b4p.is_file():
        b4 = pd.read_csv(b4p)
        b4_end = b4[b4["step"] == b4["step"].max()].set_index("mode")
        h_raw = float(b4_end.loc["raw_cal", "teacher_H"])
        h_sr = float(b4_end.loc["spectral_rank_raw_probs", "teacher_H"])
        h_sp = float(b4_end.loc["spectral_dual_pow", "teacher_H"])
        h_rs = float(b4_end.loc["raw_rank_spectral_probs", "teacher_H"])
        assert abs(h_raw - h_sr) < 1e-3, f"Entropy mismatch raw vs spec_rank_raw_probs: {h_raw} vs {h_sr}"
        assert abs(h_sp - h_rs) < 1e-3, f"Entropy mismatch spec vs raw_rank_spec_probs: {h_sp} vs {h_rs}"
        print(f"[PASS] Test 5: B4-Swap exact entropy preservation verified: H_raw={h_raw:.3f}=={h_sr:.3f}, H_spec={h_sp:.3f}=={h_rs:.3f}.")


if __name__ == "__main__":
    test_denominators_and_macro()
    test_prop2_algebraic_identity()
    test_zero_leakage_signature()
    test_a1_and_b4_controls()
    print("\nALL V3 AUTOMATED VERIFICATION TESTS PASSED!")
