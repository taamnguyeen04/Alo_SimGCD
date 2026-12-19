#!/usr/bin/env bash
# GPU 0 (RUN IMMEDIATELY): Official Alo_SelEx V2 3-Seed 9/9 Closer on Aircraft, ImageNet-100-LT & Stanford Cars-196
# Uses verified multi-block safe SRD weights: gfb=9 (3 blocks) -> w=0.25, gfb=10 (2 blocks) -> w=0.40
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env_a6000.sh"

export CUDA_VISIBLE_DEVICES=0
cd "${REPO_ROOT}"

echo "=== [GPU 0] Block 1: Official Alo_SelEx V2 FGVC-Aircraft s1 & s2 (w=0.25 -> closes 3-seed 9/9!) ==="
for S in 1 2; do
  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_air_s${S}_50ep_plain" \
    --dataset aircraft --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_air_s${S}_50ep_swgcd_w025" \
    --dataset aircraft --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.25 --sowf_mode dual_pow --sowf_refresh 10 \
    --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
    --eval_epochs "25,50" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_air_s${S}_50ep_noplda_w025" \
    --dataset aircraft --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.25 --sowf_mode raw --sowf_refresh 10 \
    --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
    --eval_epochs "25,50" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 0] Block 2: Official Alo_SelEx V2 ImageNet-100-LT s1 & s2 (w=0.40 -> closes 3-seed 9/9!) ==="
for S in 1 2; do
  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_in100_s${S}_20ep_plain" \
    --dataset imagenet_100 --seed "${S}" --official_selex \
    --srd_weight 0.0 --eval_epochs "10,20" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_in100_s${S}_20ep_swgcd_w04" \
    --dataset imagenet_100 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode wiener --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd \
    --eval_epochs "10,20" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_in100_s${S}_20ep_noplda_w04" \
    --dataset imagenet_100 --seed "${S}" --official_selex \
    --srd_weight 0.40 --sowf_mode raw --sowf_refresh 0 \
    --anchor_alpha 1.00 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --auto_match_tau \
    --eval_epochs "10,20" --out_root "${OUT_ROOT}"
done

echo "=== [GPU 0] Block 3: Official Alo_SelEx V2 Stanford Cars-196 s1 & s2 (w=0.25 -> closes 3-seed 9/9!) ==="
for S in 1 2; do
  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_cars_s${S}_50ep_plain" \
    --dataset scars --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.0 --eval_epochs "25,50" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_cars_s${S}_50ep_swgcd_w025" \
    --dataset scars --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.25 --sowf_mode dual_pow --sowf_refresh 10 \
    --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 \
    --eval_epochs "25,50" --out_root "${OUT_ROOT}"

  python -u sowf_a6000/train_selex_killtest.py \
    --run_name "selex_v2_cars_s${S}_50ep_noplda_w025" \
    --dataset scars --imb_ratio 10 --seed "${S}" --official_selex \
    --srd_weight 0.25 --sowf_mode raw --sowf_refresh 10 \
    --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --auto_match_tau \
    --eval_epochs "25,50" --out_root "${OUT_ROOT}"
done

python -u sowf_a6000/eval_full_mmf.py --out_root "${OUT_ROOT}" --filter "selex_v2_" --include_du
python -u sowf_a6000/summarize_a6000.py --out_root "${OUT_ROOT}"
echo "=== [GPU 0] WAVE 6 SELEX V2 (AIR + IN100 + CARS 3-SEED 9/9) DONE ==="
