#!/usr/bin/env bash
# GPU 0: Exact BaCon v3 (prototail-kit pt-e1-bacon-s0-v3) Parity Check on ImageNet-100-LT (IR=213, s0, 100 ep)
# Uses exact pt-e1-bacon-s0-v3 recipe: EMA Teacher (m0=0.996) + freq_mode=parametric_hungarian + weight_decay=1e-4
# Runs 3 arms: Plain vs SW-GCD (T0w) vs NO-PLDA (T0) (~3.8 hr total on A6000)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0] BaCon v3 Parity (EMA + parametric_hungarian + wd=1e-4) on ImageNet-100-LT s0 (100 ep) ==="

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v3par_in100_s0_100ep_ema_plain" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --weight_decay 1e-4 --use_ema_teacher --teacher_m0 0.996 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode parametric_hungarian --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "15,30,50,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v3par_in100_s0_100ep_ema_swgcd_t0w" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --weight_decay 1e-4 --use_ema_teacher --teacher_m0 0.996 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode parametric_hungarian --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v3par_in100_s0_100ep_ema_noplda_t0" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --weight_decay 1e-4 --use_ema_teacher --teacher_m0 0.996 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode parametric_hungarian --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_v3par" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 0] BACON V3 PARITY (IN100) DONE ==="
