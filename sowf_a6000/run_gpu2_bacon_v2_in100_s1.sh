#!/usr/bin/env bash
# GPU 2: Official BaCon V2 (NeurIPS 2023) Seed-1 on ImageNet-100-LT (IR=213, s1, 100 ep)
# Runs 3 arms: Plain vs SW-GCD (T0w) vs NO-PLDA (T0) (~3.7 hr total on A6000)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

echo "=== [GPU 2] Official BaCon V2 (No Teacher) on ImageNet-100-LT s1 (100 ep) ==="

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s1_100ep_plain" \
  --dataset imagenet_100 --seed 1 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s1_100ep_swgcd_t0w" \
  --dataset imagenet_100 --seed 1 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s1_100ep_noplda_t0" \
  --dataset imagenet_100 --seed 1 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_v2_in100" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 2] BACON V2 IN100 s1 DONE ==="
