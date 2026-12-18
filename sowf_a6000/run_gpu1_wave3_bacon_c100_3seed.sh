#!/usr/bin/env bash
# GPU 1 (Wave 3): Full 3-Seed Cross-Host BaCon (NeurIPS 2023) on CIFAR-100-LT IR=50 (s1 & s2 x 3 arms, 100 ep)
# Auto-waits cleanly for GPU 1 Wave 2 (in100_s2_100ep_noplda_t0) to exit before starting (~5.5 hr total, 0 CU!)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

while pgrep -f "run_gpu1_wave2_in100_3seed" >/dev/null 2>&1 || pgrep -f "in100_s2_100ep_noplda_t0" >/dev/null 2>&1; do
  echo "[GPU 1 Wave 3] $(date '+%H:%M:%S') Waiting 30s for Wave 2 (in100_s2_100ep_noplda_t0) to finish..."
  sleep 30
done
echo "[GPU 1 Wave 3] $(date '+%H:%M:%S') GPU 1 is FREE — starting Cross-Host BaCon CIFAR-100-LT IR=50 (s1 & s2)!"

for SEED in 1 2; do
  echo "=== [GPU 1 Wave 3] BaCon CIFAR-100-LT IR=50 Seed ${SEED} (100 ep, Plain / SW-GCD T0w / NO-PLDA T0) ==="

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_c100_ir50_s${SEED}_100ep_plain" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 100 \
    --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_c100_ir50_s${SEED}_100ep_swgcd_t0w" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 100 \
    --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_c100_ir50_s${SEED}_100ep_noplda_t0" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 100 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_c100_ir50" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 1] WAVE 3 BACON C100-IR50 3-SEED QUEUE DONE ==="
