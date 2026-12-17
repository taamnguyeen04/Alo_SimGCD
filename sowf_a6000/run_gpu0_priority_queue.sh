#!/usr/bin/env bash
# GPU 0 (IDLE NOW — FREE A6000, $0 Modal cost!)
#   Block 1 (~1.3 hr): Anti-collapse unbiased T0 / alpha=0.70 rescue on CUB, Cars, CIFAR-100-LT (200 ep)
#   Block 2 (~2.2 hr): Cross-Host BaCon (true LT host) on High-IR Tier 1: CIFAR-100-LT IR=100 & IN100-LT IR=213 (100 ep)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0] Block 1: Anti-Collapse Unbiased-T0 / Wiener Validation (CUB, Cars, CIFAR-100 200ep) ==="

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name cub_s0_200ep_swgcd_t0w \
  --dataset cub --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name cars_s0_200ep_swgcd_a70w \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 10 \
  --anchor_alpha 0.70 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name cifar100_ir100_s0_200ep_swgcd_t0w \
  --dataset cifar100 --imb_ratio 100 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] Block 2: Cross-Host BaCon on High-IR CIFAR-100-LT IR=100 & IN100-LT IR=213 (100 ep) ==="

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_cifar100_ir100_s0_100ep_plain \
  --dataset cifar100 --imb_ratio 100 --seed 0 --epochs 100 \
  --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_cifar100_ir100_s0_100ep_swgcd \
  --dataset cifar100 --imb_ratio 100 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_cifar100_ir100_s0_100ep_selfref_raw \
  --dataset cifar100 --imb_ratio 100 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_in100_ir213_s0_100ep_plain \
  --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 100 \
  --srd_weight 0.0 --eval_epochs "15,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_in100_ir213_s0_100ep_swgcd \
  --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_in100_ir213_s0_100ep_selfref_raw \
  --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,50,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] ALL PRIORITY QUEUE DONE ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
