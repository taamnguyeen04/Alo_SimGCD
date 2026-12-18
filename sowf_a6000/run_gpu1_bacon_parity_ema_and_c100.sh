#!/usr/bin/env bash
# GPU 1: Official BaCon + EMA Teacher (R2) on IN100-LT + Official BaCon (R1) on CIFAR-100-LT IR=50
# Verifies (1) R2 BaCon+EMA Teacher (~84% recipe) Plain vs +SW-GCD on IN100-LT,
#          (2) R1 Official BaCon Plain vs +SW-GCD on CIFAR-100-LT IR=50 (~2.2 hr total on A6000)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

echo "=== [GPU 1] Part 1: Official BaCon + EMA Teacher (R2) on ImageNet-100-LT s0 (100 ep) ==="

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s0_100ep_ema_plain" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --use_ema_teacher --teacher_m0 0.996 \
  --srd_weight 0.0 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s0_100ep_ema_swgcd_t0w" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --use_ema_teacher --teacher_m0 0.996 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Part 2: Official BaCon (R1) on CIFAR-100-LT IR=50 s0 (100 ep) ==="

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_c100_ir50_s0_100ep_plain" \
  --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_c100_ir50_s0_100ep_swgcd_t0w" \
  --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_v2_" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 1] BACON PARITY R2 (EMA) + C100 DONE ==="
