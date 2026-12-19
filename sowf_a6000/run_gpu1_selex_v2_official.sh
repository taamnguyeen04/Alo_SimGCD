#!/usr/bin/env bash
# GPU 1: Official Alo_SelEx V2 Parity Verification across 4 LT-GCD Benchmarks (12 runs, ~2.5 hr total on A6000)
# Exact SarahRastegar/SelEx config.py + Euclidean -cdist + 65536-d DINOHead + fixed confusion_factor + proto_interval=1
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

echo "=== [GPU 1] Block 1: Official Alo_SelEx V2 on FGVC-Aircraft-100 IR=10 s0 (50 ep, gfb=9, T=0.5, sm=0.75) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_air_s0_50ep_plain" \
  --dataset aircraft --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_air_s0_50ep_swgcd_a0" \
  --dataset aircraft --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_air_s0_50ep_noplda_a0" \
  --dataset aircraft --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 2: Official Alo_SelEx V2 on CIFAR-100-LT IR=50 s0 (20 ep, gfb=10, T=0.15, sm=0.5) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_c100_ir50_s0_20ep_plain" \
  --dataset cifar100 --imb_ratio 50 --seed 0 --official_selex \
  --srd_weight 0.0 --eval_epochs "10,20" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_c100_ir50_s0_20ep_swgcd_t0w" \
  --dataset cifar100 --imb_ratio 50 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "10,20" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_c100_ir50_s0_20ep_noplda_t0" \
  --dataset cifar100 --imb_ratio 50 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "10,20" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 3: Official Alo_SelEx V2 on ImageNet-100-LT IR=213 s0 (20 ep, gfb=10, T=0.15, sm=0.5) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_in100_s0_20ep_plain" \
  --dataset imagenet_100 --seed 0 --official_selex \
  --srd_weight 0.0 --eval_epochs "10,20" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_in100_s0_20ep_swgcd_t0w" \
  --dataset imagenet_100 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "10,20" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_in100_s0_20ep_noplda_t0" \
  --dataset imagenet_100 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "10,20" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 4: Official Alo_SelEx V2 on CUB-200 IR=10 s0 (50 ep, gfb=10, T=0.25, sm=0.75) ==="
python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_cub_s0_50ep_plain" \
  --dataset cub --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_cub_s0_50ep_swgcd_t0d" \
  --dataset cub --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_selex_killtest.py \
  --run_name "selex_v2_cub_s0_50ep_noplda_t0" \
  --dataset cub --imb_ratio 10 --seed 0 --official_selex \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "25,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "selex_v2_" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 1] OFFICIAL ALO_SELEX V2 (4 BENCHMARKS, 12 RUNS) DONE ==="
