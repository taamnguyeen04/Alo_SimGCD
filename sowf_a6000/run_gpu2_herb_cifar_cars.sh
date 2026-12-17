#!/usr/bin/env bash
# GPU 2:
#   Part 1 (~8 min): 0-retrain DINOv2 Ep0 Audit on CIFAR-100-LT (IR50, IR100) + Herbarium-19 (683 classes, natural LT)
#   Part 2 (~1.3 hr): Stanford Cars-196 IR=10 200-ep Trajectory (Plain vs SW-GCD vs SelfRef_Raw)
# Note: Cars196 ep0 std(RAW)/std(SOWF) = 2.581 -> scale-matched tau_t=0.25 for NO-PLDA SelfRef_Raw.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

echo "=== [GPU 2] Part 1: CIFAR-100-LT & Herbarium-19 Frozen Ep0 Audit ==="
python -u sowf_a6000/audit_herb19_cifar100_ep0.py --out_dir "${OUT_ROOT}/ep0_audit"

echo "=== [GPU 2] Part 2: Stanford Cars-196 IR=10 200-ep Trajectory (Seed 0) ==="
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name cars_s0_200ep_plain \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 0.0 --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name cars_s0_200ep_swgcd \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name cars_s0_200ep_selfref_raw \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.25 --adaptive_srd \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

echo "=== [GPU 2] ALL DONE ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
