# Wave-2 Priority Kaggle GPU Sessions (12 Sessions = 6 Accounts × 2 GPUs/Account)

Chạy tại thư mục:
```powershell
cd D:\gcd-hosts\research_redesign\a6000_worktree
```

Mỗi tài khoản Kaggle chạy tối đa **2 session GPU song song**. Đổi tài khoản trên app switcher → copy 2 lệnh của tài khoản đó → thấy `PUSHED OK` là xong. Mọi kernel tự động chạy `eval_full_mmf.py` cuối buổi (đủ `All/Old/New/Many/Med/Few/kFew/uFew` trên cả Test và `D_U`).

---

## Tài khoản 1 — Nhân rộng công thức thắng (`wiener + T_0, R=0, a=1.0`) lên **CUB-200** (200 ep, ~2.5–3h)
Mục tiêu: kiểm chứng xem bỏ refresh lỗi `R=10` có giúp CUB thắng cách biệt cả `RAW+CW` lẫn `PLDA+CW` như trên CIFAR-100 IR=50 (+3.5 → +8.6 pp) không.
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s0_200ep_swgcd_t0w --dataset cub --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s0_200ep_noplda_t0 --dataset cub --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100,200
```

## Tài khoản 2 — Nhân rộng `wiener + T_0 (R=0, a=1.0)` lên **CIFAR-100-LT IR=100** (đủ 200 ep, ~5.5–6h)
Mục tiêu: kiểm chứng trên đuôi dài gắt **IR=100** (Modal T4 trước bị timeout ở 4h ~ep 180; Kaggle chạy trọn 200 ep an toàn).
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name c100_ir100_s0_200ep_swgcd_t0w --dataset cifar100 --imb_ratio 100 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name c100_ir100_s0_200ep_noplda_t0 --dataset cifar100 --imb_ratio 100 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100,200
```

## Tài khoản 3 — Nhân rộng `wiener + T_0 (R=0, a=1.0)` lên **ImageNet-100-LT IR=213** (100 ep, ~5.5h)
Mục tiêu: xem `T_0 (R=0)` có diệt sạch tụt dốc ở ep 50→100 và phá mốc ~88–89% trên IN100-LT không (chạy 100 ep an toàn tuyệt đối dưới giới hạn 12h Kaggle, khớp mốc ep 15/50/100 với A6000).
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name in100_s0_100ep_swgcd_t0w --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 15,30,50,100
python sowf_a6000/kaggle_push_sowf.py --run_name in100_s0_100ep_noplda_t0 --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 15,30,50,100
```

## Tài khoản 4 — Cứu **Herbarium-19** (683 lớp, natural LT, Seed 2, 50 ep, ~8.3h)
Mục tiêu: bỏ neo ep0 yếu `19.5%` (`anchor_alpha=0.0`) + giảm trọng số `srd_weight=1.0` / `0.5` để vượt hẳn `Plain 49.9–50.1%` trên cùng Seed 2.
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s2_50ep_swgcd_a0_w1 --dataset herbarium_19 --seed 2 --epochs 50 --srd_weight 1.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 15,30,50
python sowf_a6000/kaggle_push_sowf.py --run_name herb19_s2_50ep_swgcd_a0_w05w --dataset herbarium_19 --seed 2 --epochs 50 --srd_weight 0.5 --sowf_mode wiener --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 15,30,50
```

## Tài khoản 5 — Cứu **Cars-196** (200 ep, ~4h) + Ablation `wiener` vs `dual_pow` ở `a=0.0`
Mục tiêu: bỏ neo ep0 `37%` (`anchor_alpha=0.0`, `srd_weight=1.0`) để đẩy Cars vượt `Plain+PLDA_CW 64.71%` (đồng thời có ablation công bằng giữa `wiener` và `dual_pow`).
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name cars_s0_200ep_swgcd_a0_w1w --dataset scars --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 1.0 --sowf_mode wiener --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cars_s0_200ep_swgcd_a0_w1d --dataset scars --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 1.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 30,60,100,200
```

## Tài khoản 6 — **Cross-Host Plug-and-Play trên BaCon (NeurIPS 2023)** — CIFAR-100-LT IR=50 (100 ep, ~4–4.5h)
Mục tiêu: chứng minh SW-GCD + Cap-Ward gắn thẳng vào host LT-GCD mạnh **BaCon** cũng tăng rõ rệt (không chỉ giúp mỗi SimGCD!).
```powershell
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_c100_ir50_s0_100ep_plain --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_c100_ir50_s0_100ep_swgcd_t0w --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100
```

## Tài khoản 7 (Session thứ 13 — Bonus hoàn tất đủ 3 nhánh BaCon) — **BaCon NO-PLDA control** (~4–4.5h)
```powershell
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_c100_ir50_s0_100ep_noplda_t0 --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100
```

## Bonus +3 Sessions (14–16) — **Cross-Host BaCon (NeurIPS 2023) trên Aircraft-100 IR=10** *(100 ep, ~2h/lệnh, ZERO ep0 anchor `a=0.0`)* ✅ **DONE (SW-GCD thắng +13.9 pp RAW+CW / +24.6 pp DU uF!)**
Mục tiêu: chốt Cross-Host BaCon ở **cả 2 chế độ** — vừa đuôi dài gắt (`CIFAR-100 IR=50`) vừa fine-grained lệch miền (`Aircraft-100`, nâng cấp kill-test 30 ep lên bản full 100 ep, hoàn toàn không dùng neo ep0).
```powershell
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_air_s0_100ep_plain --dataset aircraft --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_air_s0_100ep_swgcd_a0 --dataset aircraft --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_air_s0_100ep_noplda_a0 --dataset aircraft --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.00 --auto_match_tau --eval_epochs 30,60,100
```

---

## Wave 3 (+5 Sessions, 17–21) — Thống nhất toán tử `dual_pow` (`CUB` & `CIFAR-100 IR=50`) + Cross-Host `BaCon` trên `Cars-196`
Mục tiêu: (1) chứng minh `dual_pow` sửa lỗi cắt cứng trục của `wiener` trên `CUB` ($N_L < D$) và giữ nguyên thắng lợi trên `CIFAR-100 IR=50` (thống nhất về đúng 1 toán tử cho toàn bộ paper), (2) hoàn tất Cross-Host `BaCon` trên 3 bộ (`Aircraft`, `Cars`, `CIFAR-100-LT`).
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s0_200ep_swgcd_t0d --dataset cub --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name c100_ir50_s0_200ep_swgcd_t0d --dataset cifar100 --imb_ratio 50 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_cars_s0_100ep_plain --dataset scars --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_cars_s0_100ep_swgcd_a0 --dataset scars --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_cars_s0_100ep_noplda_a0 --dataset scars --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.00 --auto_match_tau --eval_epochs 30,60,100
```

---

## Wave 3b (+3 Sessions, 22–24) — **Cross-Host BaCon (NeurIPS 2023) trên ImageNet-100-LT IR=213** *(100 ep chuẩn BaCon, ~6.5–7.5h/lệnh)*
Mục tiêu: hoàn tất đủ 3 nhánh (`Plain / SW-GCD / NO-PLDA`) trên **bộ benchmark chủ lực nhất của BaCon (`IN100-LT IR=213`)** — khớp 100% công thức `T_0 wiener (R=0, a=1.0)` với `BaCon CIFAR-100 IR=50` và `SimGCD IN100-LT`.
```powershell
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s0_100ep_plain --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 15,50,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s0_100ep_swgcd_t0w --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 15,50,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s0_100ep_noplda_t0 --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 15,50,100
```

---

## Wave 4 (+5 Sessions: 3-Seed Aircraft + IN100 `dual_pow`) & Wave 4b (+3 Sessions: CUB `dual_pow` Seed 1)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name air_s1_200ep_plain --dataset aircraft --imb_ratio 10 --seed 1 --epochs 200 --srd_weight 0.0 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name air_s2_200ep_plain --dataset aircraft --imb_ratio 10 --seed 2 --epochs 200 --srd_weight 0.0 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name air_s2_200ep_swgcd --dataset aircraft --imb_ratio 10 --seed 2 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_beta 0.20 --sowf_refresh 10 --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.10 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name air_s2_200ep_selfref_raw --dataset aircraft --imb_ratio 10 --seed 2 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 10 --anchor_alpha 0.35 --srd_tau_s 0.15 --srd_tau_t 0.20 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name in100_s0_100ep_swgcd_t0d --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 15,30,50,100
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s1_200ep_plain --dataset cub --imb_ratio 10 --seed 1 --epochs 200 --srd_weight 0.0 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s1_200ep_swgcd_t0d --dataset cub --imb_ratio 10 --seed 1 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s1_200ep_noplda_t0 --dataset cub --imb_ratio 10 --seed 1 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100,200
```

## Wave 4c (+2 Sessions: Chốt đủ 3 Seed `SW-GCD dual_pow` vs `NO-PLDA` trên **CUB-200**, ~1.5h/lệnh)
```powershell
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s2_200ep_swgcd_t0d --dataset cub --imb_ratio 10 --seed 2 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cub_s2_200ep_noplda_t0 --dataset cub --imb_ratio 10 --seed 2 --epochs 200 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100,200
```

## Wave 5 (+10 Sessions ĐÃ TỰ ĐẨY TRỰC TIẾP 18/12 18:23 trên 5 acc `tam03/tam07/tam08/tam10/tam11`)
- **`tam03@vegapunk00`** (`~7.65h / 11.4h`): `vegapunk00/sowf-c100-ir100-s0-200ep-swgcd-t0d`, `vegapunk00/sowf-cub-s2-200ep-plain`
- **`tam07@monkeydluffy314`** (`~5.30h / 9.5h`): `monkeydluffy314/sowf-cars-s1-200ep-plain`, `monkeydluffy314/sowf-cars-s1-200ep-swgcd-a0-w1d`
- **`tam08@zoroswordsman`** (`~5.30h / 9.5h`): `zoroswordsman/sowf-cars-s1-200ep-noplda-a0-w1`, `zoroswordsman/sowf-cars-s2-200ep-plain`
- **`tam10@usoppsniper`** (`~5.30h / 9.5h`): `usoppsniper/sowf-cars-s2-200ep-swgcd-a0-w1d`, `usoppsniper/sowf-cars-s2-200ep-noplda-a0-w1`
- **`tam11@sanjivinsmoker`** (`~5.88h / 9.5h`): `sanjivinsmoker/sowf-cars-s0-200ep-noplda-a0-w1`, `sanjivinsmoker/sowf-air-s0-200ep-noplda-a0`

## Wave 6 (+5 Sessions 18/12 19:12: Cross-Host **BaCon CUB-200** chốt đủ **7/7 bộ** + Ma trận Ablation 2×2 `R=0, a=1.0` trên **Aircraft & Cars**)
```powershell
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_cub_s0_100ep_plain --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_cub_s0_100ep_swgcd_t0d --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_cub_s0_100ep_noplda_t0 --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --run_name air_s0_200ep_swgcd_t0d --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --run_name cars_s0_200ep_swgcd_t0d --dataset scars --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100,200
```

## Wave 7 (+5 Sessions 18/12 20:52: Cross-Host #3 **`Alo_SelEx` trên `CUB-200`** + Nhân bản **`BaCon IN100-LT 89.9%` Seed 1**)
```powershell
python sowf_a6000/kaggle_push_sowf.py --host selex --run_name selex_cub_s0_100ep_plain --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host selex --run_name selex_cub_s0_100ep_swgcd_t0d --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host selex --run_name selex_cub_s0_100ep_noplda_t0 --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 30,60,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s1_100ep_swgcd_t0w --dataset imagenet_100 --seed 1 --epochs 100 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 15,50,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s1_100ep_noplda_t0 --dataset imagenet_100 --seed 1 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 15,50,100
```

## Wave 8 (+13 Sessions ĐÃ TỰ ĐẨY TRỰC TIẾP 18/12 21:58 trên 7 acc `tam23/14/12/16/17/22/03`)
- **`tam23@nguyen214`** (`~6.7h / 9.3h`): `selex_c100_ir50_s0_100ep_noplda_t0`, `abl_c100_ir50_w05`
- **`tam14@frankyshipwright`** (`~4.4h / 6.5h`): `abl_c100_ir50_w10`, `selex_cars_s0_100ep_swgcd_a0`
- **`tam12@tonytonychopperr`** (`~4.4h / 6.5h`): `abl_c100_ir50_w40`, `selex_cars_s0_100ep_noplda_a0`
- **`tam16@jinbehelmsman`** (`~4.95h / 6.5h`): `abl_c100_ir50_tau005`, `bacon_air_s1_100ep_plain`
- **`tam17@mihawkdracule`** (`~4.95h / 6.5h`): `abl_c100_ir50_tau020`, `bacon_air_s1_100ep_swgcd_a0`
- **`tam22@kaaydee2004`** (`~4.95h / 6.5h`): `abl_c100_ir50_r10_a05`, `bacon_air_s1_100ep_noplda_a0`
- **`tam03@vegapunk00`** (`~3.6h / 6.3h`, slot 2 cạnh `c100_ir100_t0d`): `selex_cars_s0_100ep_plain`





---

## 5 Lệnh Bổ Sung (Session 14–18) — Cross-Host **BaCon** trên **IN100-LT** (đủ 3 nhánh, 100 ep, ~6h) & **Aircraft-100** (200 ep, ~3.5–4h)
```powershell
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s0_100ep_plain --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 15,30,50,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s0_100ep_swgcd_t0w --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode wiener --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --eval_epochs 15,30,50,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_in100_s0_100ep_noplda_t0 --dataset imagenet_100 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --sowf_refresh 0 --anchor_alpha 1.00 --adaptive_srd --auto_match_tau --eval_epochs 15,30,50,100
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_air_s0_200ep_plain --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 0.0 --eval_epochs 30,60,100,200
python sowf_a6000/kaggle_push_sowf.py --host bacon --run_name bacon_air_s0_200ep_swgcd_a0 --dataset aircraft --imb_ratio 10 --seed 0 --epochs 200 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 10 --anchor_alpha 0.00 --eval_epochs 30,60,100,200
```


