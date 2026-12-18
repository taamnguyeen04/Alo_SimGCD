#!/usr/bin/env bash
# GPU 0 (Wave 2): Cross-Host #3 Alo_SelEx (ECCV 2024) Full 100 ep on Aircraft-100 & IN100-LT
# Completes 3/3 Host Table (SimGCD + BaCon + Alo_SelEx) alongside Colab T4 SelEx CIFAR-100 IR=50!
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0] Block 1: Cross-Host Alo_SelEx on Aircraft-100 IR=10 (100 ep, ZERO ep0 anchor a=0.0) ==="

python -u sowf_a6000/train_selex_killtest.py \
  --run_name selex_air_s0_100ep_plain \
  --dataset aircraft --imb_ratio 10 --seed 0 --epochs 100 \
  --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name selex_air_s0_100ep_swgcd_a0 \
  --dataset aircraft --imb_ratio 10 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.00 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name selex_air_s0_100ep_noplda_a0 \
  --dataset aircraft --imb_ratio 10 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] Block 2: Cross-Host Alo_SelEx on IN100-LT IR=213 (100 ep, T0 wiener) ==="

python -u sowf_a6000/train_selex_killtest.py \
  --run_name selex_in100_s0_100ep_plain \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --srd_weight 0.0 --eval_epochs "15,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name selex_in100_s0_100ep_swgcd_t0w \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name selex_in100_s0_100ep_noplda_t0 \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,50,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] Computing Full Many/Med/Few + kFew/uFew Table Across ALL A6000 Runs ==="
python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 0] WAVE 2 SELEX QUEUE DONE ==="
