#!/usr/bin/env bash
# GPU 2 (Wave 3): Full 3-Seed SimGCD on CIFAR-100-LT IR=100 (s1 & s2 x 3 arms, 200 ep, unified dual_pow)
# Auto-waits cleanly for GPU 2 Wave 2 (c100_ir50_s2) to exit before starting (~9.5 hr total, 0 CU!)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

while pgrep -f "run_gpu2_wave2_c100_3seed" >/dev/null 2>&1 || pgrep -f "c100_ir50_s2_200ep_" >/dev/null 2>&1; do
  echo "[GPU 2 Wave 3] $(date '+%H:%M:%S') Waiting 60s for Wave 2 (c100_ir50_s2) to finish..."
  sleep 60
done
echo "[GPU 2 Wave 3] $(date '+%H:%M:%S') GPU 2 is FREE — starting SimGCD CIFAR-100-LT IR=100 (s1 & s2)!"

for SEED in 1 2; do
  echo "=== [GPU 2 Wave 3] SimGCD CIFAR-100-LT IR=100 Seed ${SEED} (200 ep, Plain / SW-GCD T0d / NO-PLDA T0) ==="

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir100_s${SEED}_200ep_plain" \
    --dataset cifar100 --imb_ratio 100 --seed "${SEED}" --epochs 200 \
    --srd_weight 0.0 --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir100_s${SEED}_200ep_swgcd_t0d" \
    --dataset cifar100 --imb_ratio 100 --seed "${SEED}" --epochs 200 \
    --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir100_s${SEED}_200ep_noplda_t0" \
    --dataset cifar100 --imb_ratio 100 --seed "${SEED}" --epochs 200 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "c100_ir100" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 2] WAVE 3 CIFAR100-IR100 3-SEED QUEUE DONE ==="
