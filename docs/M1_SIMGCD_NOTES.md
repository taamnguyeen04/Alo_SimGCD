# Ghi chú triển khai M1 (LP-FT) trên SimGCD (`simgcd-m1-v1`)

## 1. Đối chiếu với bản M1 gốc của BaCon (`namiop/pt-m1-lpft-s0-step1`)

Đã kéo mã nguồn Kaggle kernel `namiop/pt-m1-lpft-s0-step1` (`src/prototail_gcd/v4_step1.py::LPFTController`, `src/prototail_gcd/baselines/bacon/adapter.py::optimizer_groups`, `src/prototail_gcd/training/engine.py`) và kiểm tra đủ 4 điểm so với Spec mục 2:

| Mục kiểm tra | Bản BaCon M1 gốc (`v4_step1.py`) | Spec mục 2 & bản SimGCD (`lpft.py` / `train.py`) | Khác biệt |
|---|---|---|---|
| (a) Ramp theo epoch hay step; epoch đạt mức đủ | Theo **epoch** (`LPFTController.apply_epoch(epoch)`): `ramp_step = epoch - head_warmup_epochs + 1`, `ramp = min(1.0, ramp_step / backbone_ramp_epochs)`. Với `(W=5, R=3, s=0.2)`: `e=0..4` khóa (`0.0`), `e=5` `0.0667`, `e=6` `0.1333`, từ `e=7` (1-indexed ep8) đạt đủ `0.2`. | Giống hệt: `bb_lr_multiplier(epoch, warmup, ramp, scale)` theo epoch, đạt `scale` tại `epoch = W + R - 1` (với `R > 0`, hoặc `epoch = W` nếu `R = 0`). | **Không khác biệt.** |
| (b) LR của head trong giai đoạn khóa | `grp["lr"] = base_lr * cos_factor` theo lịch cosine đầy đủ ngay từ `epoch = 0` (`min_lr_ratio = 1e-3`). | Giống hệt: `lr_head(e) = args.lr * cosine_factor(e, epochs, 1e-3)`. | **Không khác biệt.** |
| (c) `bb_lr_scale` nhân vào nhóm tham số nào | Chia tham số trainable của backbone (`blocks >= finetune_from_block`) thành nhóm reg & noreg (bias/1D, `weight_decay=0`) gắn `role="backbone"` và nhân `bb_mult` cho **cả hai nhóm** backbone. | Giống hệt: 4 nhóm `[head_reg, head_noreg, bb_reg, bb_noreg]` với `role='head' | 'bb'`, cả hai nhóm `bb` đều dùng `cosine_factor(e) * bb_lr_multiplier(e)`. | **Không khác biệt.** |
| (d) Backbone có chuyển `eval()` khi khóa không | **Không** (`self.model.train()` gọi mỗi batch; chỉ đặt `p.requires_grad = False` và `lr = 0`, `weight_decay = 0` khi khóa). | Giống hệt: giữ `student.train()` như cũ, khóa bằng `requires_grad_(False)` + `zero_grad(set_to_none=True)` nên `p.grad` là `None` (SGD bỏ qua hoàn toàn cả momentum lẫn weight decay). | **Không khác biệt.** |

## 2. Ghi chú đo đạc & kiểm thử

- **Many / Med / Few (B1):** Port nguyên văn `set_args_mmf` và `calculate_acc` từ `BaCon/util/cluster_and_log_utils.py` (ngưỡng ở chỉ số `int(1/3 * N)` và `int(2/3 * N)` trên đếm giảm dần, `>` cho Many, `<` cho Few, giữ nhánh đặc biệt CIFAR-10 khi `len(k_cls_idx) == 5`). Đếm ảnh trên `D_L ∪ D_U` bằng `pseudo.build_uq_to_true_label` để đúng không gian nhãn eval. `calculate_acc` giữ nguyên thang `[0, 100]` (và `-1.0` khi rỗng) khớp BaCon; trong `final_metrics.json` và `eval_history.jsonl`, 6 khóa `known_many / known_med / known_few / novel_many / novel_med / novel_few` được lưu theo thang `[0, 1]` thống nhất với `all / old / new` của SimGCD (và `tools/collect_results.py` nhân 100 đồng loạt).
- **EffRank (B4):** Cài theo đúng định nghĩa Roy–Vetterli spectral entropy trong Spec §3.B4 (`sigma = torch.linalg.svdvals(Z - mean(Z))`, `p = sigma / sum(sigma)`, `exp(-sum(p * log(p)))` trên CLS đã L2-normalize). (Lưu ý: script chẩn đoán `v4_step1.py` bên BaCon dùng Participation Ratio `(\sum \lambda)^2 / \sum \lambda^2` trên hiệp phương sai; SimGCD giữ đúng định nghĩa entropy của Spec §3.B4 và ghi tường minh công thức vào khóa `effrank.definition` của `final_metrics.json`.)
- **GPU / FP16:** Máy chạy kiểm thử chỉ có PyTorch CPU (`torch 2.13.0+cpu`, `cuda=False`) nên **chưa kiểm GPU** (`--fp16` với `GradScaler` trên CUB-LT). Cần chạy canary 2 epoch GPU trên Kaggle để xác nhận đường `GradScaler` trước khi chạy ma trận chính.
