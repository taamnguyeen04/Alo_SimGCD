#!/usr/bin/env bash
# Wave 2 (3x A6000) — Run AFTER Wave 1 finishes!
#   GPU 0: Online Held-Out D_L^val 20% at 200 ep on Aircraft (s0, s1) + IN100-LT (s0)
#   GPU 1: IN100-LT IR=213 Seed 1 200-ep Trajectory (Plain, SW-GCD, SelfRef_Raw)
#   GPU 2: Herbarium-19 (683 classes, natural LT) 50-ep Trajectory (Plain, SW-GCD, SelfRef_Raw auto_match_tau)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

echo "=== GPU Status Before Wave 2 Launch ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

LOG0="${OUT_ROOT}/logs/wave2_gpu0_val20.log"
LOG1="${OUT_ROOT}/logs/wave2_gpu1_in100_s1_200ep.log"
LOG2="${OUT_ROOT}/logs/wave2_gpu2_herb19_50ep.log"

nohup bash -c "
set -euo pipefail
source '${SCRIPT_DIR}/env_a6000.sh'
export CUDA_VISIBLE_DEVICES=0
cd '${REPO_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name air_s0_200ep_swgcd_val20 --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --val_frac 0.20 --eval_epochs '30,60,100,200' --out_root '${OUT_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name air_s1_200ep_swgcd_val20 --dataset aircraft --imb_ratio 10 --seed 1 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --val_frac 0.20 --eval_epochs '30,60,100,200' --out_root '${OUT_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name in100_s0_200ep_swgcd_val20 --dataset imagenet_100 --imb_ratio 100 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --val_frac 0.20 --eval_epochs '15,50,100,200' --out_root '${OUT_ROOT}'
python -u sowf_a6000/summarize_a6000.py --out_root '${OUT_ROOT}'
" > "${LOG0}" 2>&1 &
PID0=$!

nohup bash -c "
set -euo pipefail
source '${SCRIPT_DIR}/env_a6000.sh'
export CUDA_VISIBLE_DEVICES=1
cd '${REPO_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name in100_s1_200ep_plain --dataset imagenet_100 --imb_ratio 100 --seed 1 --epochs 200 --srd_weight 0.0 --eval_epochs '15,50,100,200' --out_root '${OUT_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name in100_s1_200ep_swgcd --dataset imagenet_100 --imb_ratio 100 --seed 1 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --eval_epochs '15,50,100,200' --out_root '${OUT_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name in100_s1_200ep_selfref_raw --dataset imagenet_100 --imb_ratio 100 --seed 1 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.50 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --eval_epochs '15,50,100,200' --out_root '${OUT_ROOT}'
python -u sowf_a6000/summarize_a6000.py --out_root '${OUT_ROOT}'
" > "${LOG1}" 2>&1 &
PID1=$!

nohup bash -c "
set -euo pipefail
source '${SCRIPT_DIR}/env_a6000.sh'
export CUDA_VISIBLE_DEVICES=2
cd '${REPO_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name herb19_s0_50ep_plain --dataset herbarium_19 --seed 0 --epochs 50 --srd_weight 0.0 --eval_epochs '15,30,50' --out_root '${OUT_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name herb19_s0_50ep_swgcd --dataset herbarium_19 --seed 0 --epochs 50 --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --eval_epochs '15,30,50' --out_root '${OUT_ROOT}'
python -u sowf_a6000/train_simgcd_killtest.py --run_name herb19_s0_50ep_selfref_raw --dataset herbarium_19 --seed 0 --epochs 50 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau --eval_epochs '15,30,50' --out_root '${OUT_ROOT}'
python -u sowf_a6000/summarize_a6000.py --out_root '${OUT_ROOT}'
" > "${LOG2}" 2>&1 &
PID2=$!

echo ""
echo "Launched Wave 2 (3 parallel A6000 workers):"
echo "  GPU 0 (Held-Out val20 Air+IN100):  PID=${PID0} | log=${LOG0}"
echo "  GPU 1 (IN100 Seed-1 200ep):        PID=${PID1} | log=${LOG1}"
echo "  GPU 2 (Herbarium-19 50ep 3 arms):  PID=${PID2} | log=${LOG2}"
echo ""
echo "Monitor live:"
echo "  tail -f ${LOG0} ${LOG1} ${LOG2}"
