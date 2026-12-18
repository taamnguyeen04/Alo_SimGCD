#!/usr/bin/env bash
# GPU 0 (Wave 3): Final 7th/7 IJCAI Ablation + Full 3-Seed Unified dual_pow (IN100-LT & CIFAR-100-LT IR=50)
#   Block 1 (~55 min): abl_c100_ir50_r10_a00 (completes 7/7 IJCAI Ablations with Kaggle Wave 8!)
#   Block 2 (~2.0 hr): in100_s1 & s2 100ep swgcd_t0d (completes 3-seed unified dual_pow on IN100-LT!)
#   Block 3 (~3.5 hr): c100_ir50_s1 & s2 200ep swgcd_t0d (completes 3-seed unified dual_pow on CIFAR-100 IR=50!)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0 Wave 3] Block 1: Final 7th/7 IJCAI Ablation (CIFAR-100-LT IR=50, R=10, a=0.00) ==="
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name abl_c100_ir50_r10_a00 \
  --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 100 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 10 \
  --anchor_alpha 0.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 0 Wave 3] Block 2: Unified dual_pow 3-Seed Completion on IN100-LT IR=213 (s1, s2, 100 ep) ==="
for SEED in 1 2; do
  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_s${SEED}_100ep_swgcd_t0d" \
    --dataset imagenet_100 --seed "${SEED}" --epochs 100 \
    --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 0 Wave 3] Block 3: Unified dual_pow 3-Seed Completion on CIFAR-100-LT IR=50 (s1, s2, 200 ep) ==="
for SEED in 1 2; do
  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "c100_ir50_s${SEED}_200ep_swgcd_t0d" \
    --dataset cifar100 --imb_ratio 50 --seed "${SEED}" --epochs 200 \
    --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "30,60,100,200" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 0 Wave 3] Refreshing Full Many/Med/Few + Summary Tables ==="
python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 0] WAVE 3 UNIFIED + ABLATION QUEUE DONE ==="
