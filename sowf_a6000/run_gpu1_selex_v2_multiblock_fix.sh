#!/usr/bin/env bash
# GPU 1: Official Alo_SelEx V2 Multi-Block Safe SRD Scaling (gfb=9 -> w=0.25, gfb=10 -> w=0.40) + Cars & Herbarium-19
# Fixes multi-block SGD overshoot discovered on Aircraft (gfb=9, 3 blocks, w=2.0) and IN100 (gfb=10, 2 blocks, w=2.0)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

echo "=== [GPU 1] Block 1: Official Alo_SelEx V2 Aircraft s0 Multi-Block Safe Weight (w=0.25, a=0.35, R=10) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_air_s0_50ep_swgcd_w025" \
  --dataset aircraft --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.25 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_air_s0_50ep_noplda_w025" \
  --dataset aircraft --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.25 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 2: Official Alo_SelEx V2 IN100-LT s0 Multi-Block Safe Weight (w=0.40, a=1.0, R=0) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_in100_s0_20ep_swgcd_w04" \
  --dataset imagenet_100 --seed 0 --official_selex \
  --srd_weight 0.40 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "10,20" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_in100_s0_20ep_noplda_w04" \
  --dataset imagenet_100 --seed 0 --official_selex \
  --srd_weight 0.40 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "10,20" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 3: Official Alo_SelEx V2 Stanford Cars-196 IR=10 s0 (50 ep, gfb=9, w=0.25) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_cars_s0_50ep_plain" \
  --dataset scars --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_cars_s0_50ep_swgcd_w025" \
  --dataset scars --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.25 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_cars_s0_50ep_noplda_w025" \
  --dataset scars --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.25 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 4: Official Alo_SelEx V2 Herbarium-19 Natural LT s0 (50 ep, gfb=9, w=0.25 — vs PartCo-SelEx Table C) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_herb19_s0_50ep_plain" \
  --dataset herbarium_19 --seed 0 --official_selex \
  --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_herb19_s0_50ep_swgcd_w025" \
  --dataset herbarium_19 --seed 0 --official_selex \
  --srd_weight 0.25 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "selex_v2_" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 1] OFFICIAL ALO_SELEX V2 MULTI-BLOCK FIX + CARS + HERB19 DONE ==="
