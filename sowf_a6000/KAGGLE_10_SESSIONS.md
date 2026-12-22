# 10 Priority Kaggle GPU Sessions (5 Accounts × 2 GPUs/Account)

Chạy tại thư mục:
```powershell
cd D:\gcd-hosts\research_redesign\a6000_worktree
```

Mỗi tài khoản Kaggle chạy tối đa **2 session GPU song song** → chuyển acc trên app đổi tài khoản, copy 2 lệnh của acc đó, thấy `PUSHED OK` là xong (có thể tắt máy đi ngủ). Mọi kernel đều tự chạy `eval_full_mmf.py` cuối buổi nên output sẵn có `summary.json`, `epoch_curve.csv`, `final_features.npz`, và `full_mmf_table.csv` (đủ `All/Old/New/Many/Med/Few/kFew/uFew`).

## Tài khoản 1 (Herbarium-19 80 ep — đường cong dài)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s0_80ep_swgcd --dataset herbarium_19 --seed 0 --epochs 80 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.35 --adaptive_srd --eval_epochs 15,30,50,80
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s0_80ep_plain --dataset herbarium_19 --seed 0 --epochs 80 --srd_weight 0.0 --eval_epochs 15,30,50,80
```

## Tài khoản 2 (Herbarium-19 80 ep NO-PLDA + Seed 2 SW-GCD)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s0_80ep_selfref_raw --dataset herbarium_19 --seed 0 --epochs 80 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.35 --adaptive_srd --auto_match_tau --eval_epochs 15,30,50,80
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s2_50ep_swgcd --dataset herbarium_19 --seed 2 --epochs 50 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.35 --adaptive_srd --eval_epochs 15,30,50
```

## Tài khoản 3 (Hoàn tất 3 seed Herbarium-19: Seed 2 Plain & NO-PLDA)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s2_50ep_plain --dataset herbarium_19 --seed 2 --epochs 50 --srd_weight 0.0 --eval_epochs 15,30,50
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s2_50ep_selfref_raw --dataset herbarium_19 --seed 2 --epochs 50 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.35 --adaptive_srd --auto_match_tau --eval_epochs 15,30,50
```

## Tài khoản 4 (CIFAR-100-LT IR=50, 200 ep — Plain & SW-GCD)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name cifar100_ir50_s0_200ep_plain --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 200 --srd_weight 0.0 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cifar100_ir50_s0_200ep_swgcd --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
```

## Tài khoản 5 (CIFAR-100-LT IR=50 NO-PLDA + Ablation Aircraft `alpha=0.0` không neo ep0)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name cifar100_ir50_s0_200ep_selfref_raw --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name air_s0_200ep_ablate_a0 --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 30,60,100,200
```
