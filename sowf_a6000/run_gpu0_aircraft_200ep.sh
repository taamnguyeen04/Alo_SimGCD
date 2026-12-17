#!/usr/bin/env bash
# GPU 0: Aircraft-100 IR=10 200-epoch Trajectory + 2-Seed Verification
# Tests whether SW-GCD's +7.4..+19.9 pp 30-ep Kill-Test win holds at 60, 100, and 200 epochs!
# Note: Aircraft scale-matched tau_t for NO-PLDA raw teacher = 0.20 (std ratio = 2.015).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0] Aircraft-100 IR=10 200-ep Trajectory ==="

# 1. Seed 0 Plain SimGCD (200 ep)
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name air_s0_200ep_plain \
  --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 0.0 --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

# 2. Seed 0 SW-GCD (Online PLDA dual_pow, 200 ep)
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name air_s0_200ep_swgcd \
  --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

# 3. Seed 0 NO-PLDA Control: SelfRef_Raw (T=I, scale-matched tau_t=0.20, 200 ep)
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name air_s0_200ep_selfref_raw \
  --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.20 \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

# 4. Seed 1 SW-GCD (200 ep)
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name air_s1_200ep_swgcd \
  --dataset aircraft --imb_ratio 10 --seed 1 --epochs 200 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

# 5. Seed 1 NO-PLDA Control: SelfRef_Raw (200 ep)
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name air_s1_200ep_selfref_raw \
  --dataset aircraft --imb_ratio 10 --seed 1 --epochs 200 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.20 \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] ALL DONE ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
