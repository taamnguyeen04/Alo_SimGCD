# SOWF / PLDA + Cap-Ward A6000 Verification Suite (`sowf-a6000-v1`)

Self-contained 3-GPU experiment suite for the `3× RTX A6000` server (`/media/RAID5Array/backup_home/tindd4/Alo_SimGCD`).

## Workload Allocation (3 Parallel GPUs)
- **GPU 0 (`run_gpu0_aircraft_200ep.sh`)**: `Aircraft-100 IR=10` **200-epoch trajectory** (`--eval_epochs 30,60,100,200`) comparing `Plain`, `SW-GCD`, and scale-matched `NO-PLDA SelfRef_Raw (tau_t=0.20)` across 2 seeds.
- **GPU 1 (`run_gpu1_in100_killtest.sh`)**: `ImageNet-100-LT (IR=213)`
  1. Pre-registered **2-Seed 15-ep NO-PLDA Kill-Test** (`Plain`, `SW-GCD`, `SelfRef_Raw`, `Ep0_Anchor`, `s0 & s1`) — finishes in ~30 min.
  2. **200-epoch trajectory** (`--eval_epochs 15,50,100,200`, `s0`) comparing `Plain`, `SW-GCD`, and `SelfRef_Raw`.
- **GPU 2 (`run_gpu2_herb_cifar_cars.sh`)**:
  1. **0-Retrain Ep0 Audit** on `CIFAR-100-LT (IR=50, IR=100)` and `Herbarium-19 (683 classes, natural LT)` evaluating `{RAW, PLDA_L, Hyb50} × {KM, Cap-Ward, EB-Ward}` on Test + `D_U` (~8 min).
  2. **Stanford Cars-196 IR=10 200-epoch trajectory** (`--eval_epochs 30,60,100,200`, `s0`) comparing `Plain`, `SW-GCD`, and scale-matched `NO-PLDA SelfRef_Raw (tau_t=0.25)`.

## Isolation & Resumability
- Outputs write exclusively to `/media/RAID5Array/backup_home/tindd4/Alo_SimGCD/sowf_a6000_outputs/`.
- Existing runs with `summary.json` are skipped automatically on restart (`--overwrite` to re-run).
- Print live/final summary tables anytime with:
  ```bash
  source /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/venv/bin/activate
  python sowf_a6000/summarize_a6000.py
  ```
