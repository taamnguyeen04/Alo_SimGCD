#!/usr/bin/env bash
# GPU 2 (Ready to run NOW — Cars 200ep & ep0 Audit already finished!)
# Decisive Regime-B Test: Herbarium-19 (683 classes, natural long-tail, ep0=19.49%)
# 50-epoch Trajectory (milestones 15,30,50): Plain vs SW-GCD vs NO-PLDA SelfRef_Raw (--auto_match_tau)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

echo "=== [GPU 2] Herbarium-19 (683 classes, natural LT) 50-ep Kill-Test ==="

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name herb19_s0_50ep_plain \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --srd_weight 0.0 --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name herb19_s0_50ep_swgcd \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name herb19_s0_50ep_selfref_raw \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

echo "=== [GPU 2] Herbarium-19 50-ep DONE ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
