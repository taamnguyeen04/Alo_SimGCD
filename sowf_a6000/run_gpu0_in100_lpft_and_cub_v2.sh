#!/usr/bin/env bash
# GPU 0: ImageNet-100-LT (IR=213) Surgical Controls (M1 LP-FT + SimGCD LP-FT) + Official BaCon V2 CUB 3-Seed Closer
# Block 1 (~2.3 hr): Exact BaCon M1 (v3 + LP-FT warmup=5, bb_lr=0.2) Plain vs M1 + SW-GCD on IN100-LT s0
# Block 2 (~1.9 hr): Non-collapsing SimGCD + LP-FT (Plain / SW-GCD / NO-PLDA) on IN100-LT s0
# Block 3 (~2.4 hr): Official BaCon V2 CUB-200 s1 + s2 (closes 3-seed 9/9 with s0!)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0] Block 1: Exact BaCon M1 (v3 + LP-FT) vs M1 + SW-GCD on ImageNet-100-LT s0 (100 ep) ==="
python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_m1_lpft_in100_s0_100ep_plain" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --weight_decay 1e-4 --use_ema_teacher --teacher_m0 0.996 \
  --bb_warmup_epochs 5 --bb_lr_scale 0.2 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode parametric_hungarian --freq_ema 0.5 \
  --srd_weight 0.0 --eval_epochs "15,30,50,60,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_m1_lpft_in100_s0_100ep_swgcd_t0w" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --weight_decay 1e-4 --use_ema_teacher --teacher_m0 0.996 \
  --bb_warmup_epochs 5 --bb_lr_scale 0.2 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode parametric_hungarian --freq_ema 0.5 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50,60,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] Block 2: Non-collapsing SimGCD + LP-FT (Plain / SW-GCD / NO-PLDA) on ImageNet-100-LT s0 (100 ep) ==="
python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name "simgcd_lpft_in100_s0_100ep_plain" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --bb_warmup_epochs 5 --bb_lr_scale 0.2 \
  --srd_weight 0.0 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name "simgcd_lpft_in100_s0_100ep_swgcd_t0w" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --bb_warmup_epochs 5 --bb_lr_scale 0.2 \
  --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

python -u sowf_a6000/train_simgcd_killtest.py \
  --run_name "simgcd_lpft_in100_s0_100ep_noplda_t0" \
  --dataset imagenet_100 --seed 0 --epochs 100 \
  --bb_warmup_epochs 5 --bb_lr_scale 0.2 \
  --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
  --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
  --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"

echo "=== [GPU 0] Block 3: Official BaCon V2 CUB-200 IR=10 s1 & s2 (closes 3-seed 9/9) ==="
for S in 1 2; do
  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_cub_s${S}_100ep_plain" \
    --dataset cub --imb_ratio 10 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_cub_s${S}_100ep_swgcd_t0d" \
    --dataset cub --imb_ratio 10 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_cub_s${S}_100ep_noplda_t0" \
    --dataset cub --imb_ratio 10 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "lpft_in100" --include_du
python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_v2_cub" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 0] IN100 LP-FT/M1 + BACON V2 CUB 9/9 DONE ==="
