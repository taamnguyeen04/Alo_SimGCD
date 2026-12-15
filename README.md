# Acknowledgements

The codebase is largely built on this repo: https://github.com/sgvaze/generalized-category-discovery.

# simgcd-fix-v1 (ProtoTail on SimGCD)

See `HUONG_DAN_AGENT_SIMGCD.md` for what was fixed, how to verify
(`python -m pytest -q tests/` and `python tests/smoke_train_cpu.py`, CPU only)
and how to launch on Kaggle (`kaggle_push.py`). Report LAST-epoch numbers
from `outputs/simgcd/log/<run>/final_metrics.json`; never the ORACLE lines.

# M1 / HW / LR02 trên SimGCD (`simgcd-m1-v1`)

Nhánh `simgcd-m1-v1` bổ sung công thức **LP-FT (Linear Probing then Fine-Tuning)** từ BaCon sang SimGCD cùng hai biến thể tách lời (**HW**, **LR02**) và bộ đo đạc đối chiếu BaCon (Many/Med/Few, `eval_history.jsonl`, EffRank, `bb_rel_drift`, và `cls`/`uq` trong `final_preds_{split}.npz`). EMA teacher giữ mặc định **tắt** trên SimGCD (chỉ bật khi truyền `--use_momentum_teacher`).

## Bảng công thức

| Công thức | `--recipe` | `--head_warmup_epochs` (W) | `--bb_ramp_epochs` (R) | `--bb_lr_scale` (s) |
|---|---|---|---|---|
| Base (mặc định) | `none` | 0 | 0 | 1.0 |
| HW | `hw` | 5 | 3 | 1.0 |
| M1 | `m1` | 5 | 3 | 0.2 |
| LR02 (ablation) | `lr02` | 0 | 0 | 0.2 |

LP-FT bật khi `W > 0` hoặc `R > 0` hoặc `s != 1.0`. Khi tắt (`Base`), optimizer (2 nhóm từ `get_params_groups`), scheduler (`CosineAnnealingLR`) và đường train giống hệt commit `simgcd-fix-v1`.

## Lịch LR và khóa backbone (epoch đếm từ 0)

- Hệ số cosine:
  `cosine_factor(e) = 1e-3 + (1 - 1e-3) * 0.5 * (1 + cos(pi * e / epochs))`
- Hệ số backbone:
  - `e < W`: `bb_lr_multiplier(e) = 0.0` (đặt `requires_grad_(False)` cho đúng danh sách tham số backbone chụp sau `set_finetune_blocks`, đảm bảo `grad = None` và không tích lũy momentum/weight decay).
  - `W <= e < W + R` (khi `R > 0`): `bb_lr_multiplier(e) = s * (e - W + 1) / R`.
  - `e >= W + R`: `bb_lr_multiplier(e) = s`.
- Tốc độ học theo epoch:
  - `lr_head(e) = lr * cosine_factor(e)`
  - `lr_bb(e) = lr * cosine_factor(e) * bb_lr_multiplier(e)`

Với M1 (`W=5, R=3, s=0.2`): `e=0..4` khóa (`0.0`); `e=5` mở dần (`0.0667`); `e=6` (`0.1333`); từ `e=7` đạt đủ `0.2` (nhân thêm `cosine_factor(e)`). Chi tiết đối chiếu với bản BaCon M1 gốc xem [docs/M1_SIMGCD_NOTES.md](docs/M1_SIMGCD_NOTES.md).

## Lệnh chạy

Chạy trực tiếp `train.py`:

```bash
# Base
python train.py --dataset_name cub --imb_ratio 10 --epochs 200 --seed 0 --exact_log_dir --exp_name cub_base_s0

# HW (head warmup + ramp, bb_lr_scale=1.0)
python train.py --dataset_name cub --imb_ratio 10 --epochs 200 --seed 0 --exact_log_dir --exp_name cub_hw_s0 \
  --head_warmup_epochs 5 --bb_ramp_epochs 3 --bb_lr_scale 1.0

# M1 (head warmup + ramp, bb_lr_scale=0.2)
python train.py --dataset_name cub --imb_ratio 10 --epochs 200 --seed 0 --exact_log_dir --exp_name cub_m1_s0 \
  --head_warmup_epochs 5 --bb_ramp_epochs 3 --bb_lr_scale 0.2

# LR02 (không khóa, bb_lr_scale=0.2)
python train.py --dataset_name cub --imb_ratio 10 --epochs 200 --seed 0 --exact_log_dir --exp_name cub_lr02_s0 \
  --head_warmup_epochs 0 --bb_ramp_epochs 0 --bb_lr_scale 0.2
```

Dry-run / đẩy job Kaggle (recipe ghép được với mọi `--config`, ví dụ `Base`, `Prototype_Tailaware`, `Full`):

```bash
# Kiểm tra trước bằng --dry-run
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Base --recipe m1 --seed 0 --dry-run

# Ma trận CUB-LT 200 epoch, 3 seed (chỉ chạy khi sẵn sàng launch Kaggle)
IMB=10
for seed in 0 1 2; do
  for recipe in none hw m1; do
    python kaggle_push.py --dataset-name cub --imb-ratio $IMB --config Base --recipe $recipe --seed $seed
  done
done
```

Gom kết quả từ nhiều seed (đọc `final_metrics.json` và suy recipe từ `effective_config.json`):

```bash
python tools/collect_results.py ./kaggle_out --head head --csv results_head.csv
python tools/collect_results.py ./kaggle_out --head km_cls --csv results_kmcls.csv
```

Kiểm tra nhanh trên CPU (không cần GPU, không cần tải dữ liệu hay DINOv2):

```bash
python -m pytest -q tests/
python tests/smoke_train_cpu.py
```
