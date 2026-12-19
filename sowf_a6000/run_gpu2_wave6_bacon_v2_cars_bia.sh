#!/usr/bin/env bash
# GPU 2 (AUTO-WAIT FOR WAVE 5 GPU 2): BaCon V2 Cars 3-Seed 9/9 + BIA (ICLR 2026) 3-Seed IN100 + BaCon Herb19 gentle w=0.25
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=2
cd "${REPO_ROOT}"

echo "=== [GPU 2] Block 1: Official BaCon V2 Stanford Cars-196 s1 & s2 (closes 3-seed 9/9!) ==="
for S in 1 2; do
  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_cars_s${S}_100ep_plain" \
    --dataset scars --imb_ratio 10 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 0.0 --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_cars_s${S}_100ep_swgcd_a0" \
    --dataset scars --imb_ratio 10 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 \
    --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_cars_s${S}_100ep_noplda_a0" \
    --dataset scars --imb_ratio 10 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 \
    --anchor_alpha 0.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "30,60,100" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 2] Block 2: BIA (ICLR 2026) 3-Seed Head-to-Head on ImageNet-100-LT (SimGCD s0/1/2 + BaCon V2 s1/2) ==="
for S in 0 1 2; do
  python -u sowf_a6000/train_simgcd_killtest.py \
    --run_name "in100_s${S}_100ep_bia004" \
    --dataset imagenet_100 --seed "${S}" --epochs 100 \
    --srd_weight 0.0 --bia_lambda 0.004 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"
done

for S in 1 2; do
  python -u sowf_a6000/train_bacon_killtest.py \
    --run_name "bacon_v2_in100_s${S}_100ep_bia004" \
    --dataset imagenet_100 --seed "${S}" --epochs 100 \
    --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
    --known_sampling_power 0.8 --novel_sampling_power 0.5 \
    --freq_mode kmeans --freq_ema 0.5 \
    --srd_weight 0.0 --bia_lambda 0.004 --eval_epochs "15,30,50,100" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 2] Block 3: BaCon V2 Herbarium-19 gentle anchored SW-GCD (w=0.25, a=0.35, dual_pow) ==="
python -u sowf_a6000/train_bacon_killtest.py \
  --run_name "bacon_v2_herb19_s0_50ep_swgcd_w025" \
  --dataset herbarium_19 --seed 0 --epochs 50 \
  --dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 \
  --known_sampling_power 0.8 --novel_sampling_power 0.5 \
  --freq_mode kmeans --freq_ema 0.5 \
  --srd_weight 0.25 --sowf_mode dual_pow --sowf_refresh 10 \
  --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
  --eval_epochs "15,30,50" --out_root "${OUT_ROOT}"

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bacon_v2_cars" --include_du
python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "bia004" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 2] WAVE 6 BACON CARS 9/9 + BIA 3-SEED IN100 + HERB19 DONE ==="
