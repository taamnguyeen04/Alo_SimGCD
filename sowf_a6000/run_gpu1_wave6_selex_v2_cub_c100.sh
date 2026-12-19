#!/usr/bin/env bash
# GPU 1 (AUTO-WAIT FOR WAVE 5 GPU 1): Official Alo_SelEx V2 3-Seed 9/9 Closer on CUB-200 & CIFAR-100-LT (IR=50 & IR=100)
# Uses verified multi-block safe SRD weight gfb=10 -> w=0.40
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

echo "=== [GPU 1] Block 1: Official Alo_SelEx V2 CUB-200 s0 (w=0.40) + s1 & s2 (closes 3-seed 9/9!) ==="
for S in 0 1 2; do
  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_cub_s${S}_50ep_plain" \
    --dataset cub --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_cub_s${S}_50ep_swgcd_w04" \
    --dataset cub --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "25,50" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_cub_s${S}_50ep_noplda_w04" \
    --dataset cub --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "25,50" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 1] Block 2: Official Alo_SelEx V2 CIFAR-100-LT IR=50 s0 (w=0.40) + s1 & s2 (closes 3-seed 9/9!) ==="
for S in 0 1 2; do
  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_c100_ir50_s${S}_20ep_plain" \
    --dataset cifar100 --imb_ratio 50 --seed "${S}" --official_selex \
    --srd_weight 0.0 --eval_epochs "10,20" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_c100_ir50_s${S}_20ep_swgcd_w04" \
    --dataset cifar100 --imb_ratio 50 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "10,20" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_c100_ir50_s${S}_20ep_noplda_w04" \
    --dataset cifar100 --imb_ratio 50 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "10,20" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 1] Block 3: Official Alo_SelEx V2 CIFAR-100-LT IR=100 s0, s1, s2 (full 3-seed 9/9!) ==="
for S in 0 1 2; do
  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_c100_ir100_s${S}_20ep_plain" \
    --dataset cifar100 --imb_ratio 100 --seed "${S}" --official_selex \
    --srd_weight 0.0 --eval_epochs "10,20" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_c100_ir100_s${S}_20ep_swgcd_w04" \
    --dataset cifar100 --imb_ratio 100 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "10,20" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_c100_ir100_s${S}_20ep_noplda_w04" \
    --dataset cifar100 --imb_ratio 100 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "10,20" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "selex_v2_" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 1] WAVE 6 SELEX V2 (CUB + C100-IR50 + C100-IR100 3-SEED 9/9) DONE ==="
