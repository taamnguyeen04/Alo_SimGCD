#!/usr/bin/env bash
# GPU 1 (Run AFTER in100_s0_200ep_selfref_raw finishes on GPU 1!)
# Crown-Jewel Natural Long-Tail Fine-Grained Benchmark: Herbarium-19 (683 classes, IR~700)
#   Block 1 (~2.0 hr): Cross-Host BaCon on Herbarium-19 (50 ep: Plain, SW-GCD, NO-PLDA SelfRef_Raw)
#   Block 2 (~2.0 hr): SimGCD Seed-1 on Herbarium-19 (50 ep: Plain, SW-GCD, NO-PLDA SelfRef_Raw)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=1
cd "${REPO_ROOT}"

echo "=== [GPU 1] Block 1: Cross-Host BaCon on Herbarium-19 (683 classes, 50 ep) ==="

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_herb19_s0_50ep_plain \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --srd_weight 0.0 --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_herb19_s0_50ep_swgcd \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name bacon_herb19_s0_50ep_selfref_raw \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] Block 2: SimGCD Seed-1 on Herbarium-19 (683 classes, 50 ep) ==="

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name herb19_s1_50ep_plain \
  --dataset herbarium_19 --seed 1 --epochs 50 \
  --srd_weight 0.0 --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name herb19_s1_50ep_swgcd \
  --dataset herbarium_19 --seed 1 --epochs 50 \
  --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name herb19_s1_50ep_selfref_raw \
  --dataset herbarium_19 --seed 1 --epochs 50 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

echo "=== [GPU 1] HERBARIUM-19 PRIORITY SUITE DONE ==="
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
