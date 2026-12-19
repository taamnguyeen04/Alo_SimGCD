#!/usr/bin/env bash
# GPU 2: Official BaCon V2 (NeurIPS 2023) IN100 s2 (closes 3-seed 9/9!) + Cars s0 + Herbarium-19 s0
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

echo "=== [GPU 2] Block 1: Official BaCon V2 ImageNet-100-LT s2 (100 ep — closes 3-seed 9/9!) ==="
python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s2_100ep_plain" \
  --dataset imagenet_100 --seed 2 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s2_100ep_swgcd_t0w" \
  --dataset imagenet_100 --seed 2 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_in100_s2_100ep_noplda_t0" \
  --dataset imagenet_100 --seed 2 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 2] Block 2: Official BaCon V2 Stanford Cars-196 IR=10 s0 (100 ep) ==="
python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_cars_s0_100ep_plain" \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_cars_s0_100ep_swgcd_a0" \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_cars_s0_100ep_noplda_a0" \
  --dataset scars --imb_ratio 10 --seed 0 --epochs 100 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 2] Block 3: Official BaCon V2 Herbarium-19 Natural LT s0 (50 ep) ==="
python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_herb19_s0_50ep_plain" \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_herb19_s0_50ep_swgcd_a0_w05w" \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.5 --sowf_mode wiener --sowf_refresh 10 \
  --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_herb19_s0_50ep_noplda_a0" \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.5 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_v2_" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 2] BACON V2 IN100 9/9 + CARS + HERB19 DONE ==="
