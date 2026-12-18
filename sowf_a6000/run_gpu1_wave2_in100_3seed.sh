#!/usr/bin/env bash
# GPU 1 (Wave 2): Full 3-Seed Verification of IN100-LT IR=213 Breakthrough (89.3% > ep0 88.3%)
# Runs Seed 1 & Seed 2 (Plain, SW-GCD T0 wiener, NO-PLDA T0) at 100 ep (~4.5 hr total)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

for SEED in 1 2; do
  echo "=== [GPU 1] IN100-LT IR=213 Seed ${SEED} (100 ep, Plain / SW-GCD T0w / NO-PLDA T0) ==="

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_s${SEED}_100ep_plain" \
    --dataset imagenet_100 --seed "${SEED}" --epochs 100 \
    --srd_weight 0.0 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_s${SEED}_100ep_swgcd_t0w" \
    --dataset imagenet_100 --seed "${SEED}" --epochs 100 \
    --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_s${SEED}_100ep_noplda_t0" \
    --dataset imagenet_100 --seed "${SEED}" --epochs 100 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "in100_s" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 1] WAVE 2 IN100 3-SEED QUEUE DONE ==="
