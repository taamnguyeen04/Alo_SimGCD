#!/usr/bin/env bash
# GPU 1: ImageNet-100-LT (IR=213)
#   Part 1 (~30 min): Pre-registered 2-Seed 15-ep NO-PLDA Kill-Test (4 arms x 2 seeds = 8 runs)
#   Part 2 (~2.5 hr): 200-epoch Trajectory (seed 0, milestones 15,50,100,200) for Plain vs SW-GCD vs SelfRef_Raw
# Note: IN100 std(RAW)/std(SOWF) = 1.044 -> tau_t=0.10 is already scale-matched.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

echo "=== [GPU 1] Part 1: IN100-LT 2-Seed 15-ep Kill-Test ==="
for SEED in 0 1; do
  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_kt_s${SEED}_plain" \
    --dataset imagenet_100 --imb_ratio 100 --seed "${SEED}" --epochs 15 \
    --srd_weight 0.0 --eval_epochs "15" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_kt_s${SEED}_swgcd" \
    --dataset imagenet_100 --imb_ratio 100 --seed "${SEED}" --epochs 15 \
    --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
    --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "15" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_kt_s${SEED}_selfref_raw" \
    --dataset imagenet_100 --imb_ratio 100 --seed "${SEED}" --epochs 15 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
    --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "15" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_kt_s${SEED}_ep0_anchor" \
    --dataset imagenet_100 --imb_ratio 100 --seed "${SEED}" --epochs 15 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "15" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 1] Part 1 Complete! Interim Summary: ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Part 2: IN100-LT 200-ep Trajectory (Seed 0) ==="
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name in100_s0_200ep_plain \
  --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 200 \
  --srd_weight 0.0 --eval_epochs "15,50,100,200" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name in100_s0_200ep_swgcd \
  --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,50,100,200" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name in100_s0_200ep_selfref_raw \
  --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 200 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,50,100,200" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] ALL DONE ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
