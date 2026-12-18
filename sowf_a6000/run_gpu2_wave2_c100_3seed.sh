#!/usr/bin/env bash
# GPU 2 (Wave 2): Full 3-Seed Verification of CIFAR-100-LT IR=50 Breakthrough (80.6-81.0% / DU 70.6%)
# Runs Seed 1 & Seed 2 (Plain, SW-GCD T0 wiener, NO-PLDA T0) at full 200 ep (~6 hr total)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

for SEED in 1 2; do
  echo "=== [GPU 2] CIFAR-100-LT IR=50 Seed ${SEED} (200 ep, Plain / SW-GCD T0w / NO-PLDA T0) ==="

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir50_s${SEED}_200ep_plain" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 200 \
    --srd_weight 0.0 --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir50_s${SEED}_200ep_swgcd_t0w" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 200 \
    --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir50_s${SEED}_200ep_noplda_t0" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 200 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "c100_ir50" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 2] WAVE 2 CIFAR100-IR50 3-SEED QUEUE DONE ==="
