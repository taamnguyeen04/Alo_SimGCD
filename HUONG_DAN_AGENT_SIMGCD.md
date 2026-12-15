# Hướng dẫn agent: chuẩn hoá ProtoTail trên SimGCD (`simgcd-fix-v1`)

*15/12/2026. Repo `taamnguyeen04/Alo_SimGCD`, gốc là commit `3b2edaf` (22/09/2026). Code sửa đã viết sẵn và đã test trên CPU; agent **không cần viết code**. Việc của agent: áp patch, chạy kiểm tra, đẩy job lên Kaggle, gửi kết quả về.*

## Phần A. Cho người đọc: đã sửa gì và vì sao

### A1. Gói gồm

| File | Nội dung |
|---|---|
| `simgcd-fix-v1.patch` | 1 commit trên `3b2edaf`, áp bằng `git am` |
| `HUONG_DAN_AGENT_SIMGCD.md` | File này (cũng nằm trong patch, ở gốc repo) |

Sau khi áp, repo có thêm hoặc sửa các file sau:

| File | Loại | Nội dung |
|---|---|---|
| `train.py` | sửa | F1–F8, F10 (xem bảng A2) |
| `part_modules.py` | sửa | Thêm loss tail-aware của BaCon; thêm cờ detach cho `PartFusedModel` |
| `dist_est.py` | mới | Ước lượng π̂, port từ `BaCon/model/dist_est.py` |
| `pseudo.py` | sửa | F7, F8; thêm độ thuần của cửa Novel |
| `backbone_adapter.py` | sửa | Nạp DINOv2 offline; đọc chỉ số block chắc hơn |
| `config.py` | sửa | Mọi root dữ liệu đều đặt được bằng biến môi trường |
| `data/get_datasets.py` | sửa | F9 |
| `teacher.py` | sửa | Docstring khớp code; teacher được lưu khi resume |
| `modal_train_simgcd.py` | sửa | `memax_weight` mặc định theo từng dataset như SimGCD gốc |
| `kaggle_push.py` | mới | Đẩy job lên Kaggle, cùng cách với `kaggle_push.py` của BaCon |
| `kaggle_run_simgcd.py` | mới | Chạy phía Kaggle: tìm dữ liệu, DINOv2 offline, dựng lệnh, kiểm cờ |
| `tools/collect_results.py` | mới | Gom `final_metrics.json` thành bảng mean ± std theo seed |
| `tests/test_simgcd_fix.py` | mới | 11 unit test cho các bản sửa |
| `tests/test_kaggle_launcher.py` | mới | 9 test cho launcher Kaggle |
| `tests/smoke_train_cpu.py` | mới | Chạy thật `train.main()` trên ViT tí hon và dữ liệu giả, 8 cấu hình + resume |

### A2. Các lỗi đã sửa

Số dòng là của code cũ (`3b2edaf`).

| # | Lỗi | Chỗ cũ | Sửa | Cờ |
|---|---|---|---|---|
| F1 | Baseline chấm bằng argmax head; ProtoTail chấm bằng K-means trên [CLS ‖ part]. Hai hàng của bảng không cùng thước đo | `train.py` 583–603 | Mỗi epoch log đủ 4 đầu cho mọi run: `head` (argmax đầu ra mô hình), `global` (argmax projector), `km_cls`, `km_concat` (chỉ khi có part). Số tóm tắt dùng `--eval_primary`, mặc định `head` = giao thức SimGCD | `--eval_primary`, `--kmeans_eval_freq` |
| F2 | Chọn checkpoint và early stopping theo **test** | `train.py` 318–358 | Bỏ early stopping theo test (`--early_stop_patience > 0` báo lỗi). Dòng "best" đổi tên thành `[ORACLE-BEST … DO NOT REPORT]`. Số báo cáo là **epoch cuối**, ghi vào `final_metrics.json`, K-means trung bình qua 5 seed | `--final_kmeans_seeds`, `--save_best_ckpt` |
| F3 | Không có thành phần tail-aware (chỉ có loss nhị phân hoá gate) | `part_modules.py` 16 | Port nguyên `compute_target_capacity` + `compute_dist_adaptive_gate_loss` (trọng số 0.05) của BaCon. π̂ lấy từ `dist_est.py` (K-means trên CLS của toàn bộ ảnh train, test transform), ước lượng lúc bắt đầu và mỗi 10 epoch | `--ablate_adaptive_capacity`, `--est_freq`, `--cap_weight` |
| F4 | Aux fused CE đẩy thêm CE có nhãn Known vào head và block 11 qua hai kênh (dlogit, dpatch) | `part_modules.py` 140 | Mặc định giữ hành vi v1 (để đúng bài). Thêm cờ cắt từng kênh, và run đối chứng `XCE` (chỉ thêm CE, không có part) | `--aux_detach_global`, `--aux_detach_patches`, `--xce_weight` |
| F5 | Prototype Known bị đóng băng sau ep60, trái với comment và với BaCon | `train.py` 281–289 | Known cập nhật EMA mọi epoch ≥ 30; chỉ Novel dừng ở ep60 | `--proto_ema_start`, `--novel_ema_end` |
| F6 | Block 11 nằm trong hai optimizer. fp32: cập nhật hai lần (lr 0.1 + 0.01, weight decay cả LayerNorm và bias). fp16: GradScaler chia scale hai lần | `train.py` 77–80 | Block 11 chỉ nằm trong optimizer chính | `--part_late_lr` (mặc định 0; > 0 = hành vi cũ, chỉ dùng để ablation) |
| F7 | Pseudo-label: mẫu lưu **một** tensor đã augment rồi nhân đôi thành hai view; quyết định dựa trên view augment ngẫu nhiên; cửa Novel tạo ma trận N×K×768 và giữ mọi ảnh trong RAM; resume làm mất mẫu pseudo | `pseudo.py` 467–481, 334–335; `train.py` 96 | Quyết định trên ảnh test transform. Mẫu lưu `(uq_idx, nhãn)` và đọc lại ảnh với augment mới mỗi epoch (`ReloadPseudoDataset`). Cửa Novel dùng `KMeans.predict`. Checkpoint lưu đủ trạng thái pseudo, teacher, optimizer part/gate | — |
| F8 | Audit pseudo trên CUB (và Herbarium) so nhãn sai không gian (không qua `target_transform`) | `pseudo.py` 531–535 | Audit dùng đúng nhãn mà `__getitem__` trả về. Cửa Novel có thêm **độ thuần** (head dim của Novel không có thứ tự cố định, nên "pseudo == nhãn thật" vô nghĩa) | — |
| F9 | `--imb_ratio` bị bỏ qua mà không báo với CIFAR, ImageNet, Aircraft, Herbarium | `data/get_datasets.py` 57 | Báo lỗi ngay | — |
| F10 | Các lỗi nhỏ | nhiều chỗ | Xem danh sách dưới bảng | `--exact_log_dir`, `--snapshot_epochs`, `--no_tqdm` |

Các lỗi nhỏ ở F10:
- `--eval_funcs` mặc định `['v2','v2p']` làm crash vì không có `v2p`; nay là `['v2']`.
- Seed được đặt **trước** khi khởi tạo mô hình.
- `--max_hours` tính từ lúc bắt đầu train (trước đây tính từ cuối epoch 0).
- Thư mục log không còn chứa ký tự `|`, nên tải về Windows được.
- Có `effective_config.json` và dòng `[simgcd-fix-v1] commit=…` ở đầu log.
- Chạy được trên CPU để test.

### A3. Thay đổi hành vi so với các run cũ

Số mới **không so được** với số cũ. Mọi hàng SimGCD trong bảng phải chạy lại bằng code này.

- Run cùng `--seed` sẽ khác run cũ, vì seed nay đặt trước khi khởi tạo `DINOHead`.
- Có `--use_parts` thì tail-aware **bật** theo mặc định. Muốn giống code cũ thì thêm `--ablate_adaptive_capacity`.
- Có `--use_parts` thì số chính trên log là `head` (argmax logit fused), không còn là K-means concat. K-means vẫn được log.
- Prototype Known tiếp tục học sau ep60. Block 11 không còn được cập nhật thêm. Mẫu pseudo được augment thật.
- Plain SimGCD (không bật cờ nào): loss giống hệt SimGCD gốc.

### A4. Những gì đã kiểm (trên CPU, không có GPU)

- `tests/test_simgcd_fix.py`, 11 test:
  - map audit khớp `__getitem__` (CUB và kiểu `targets`);
  - mẫu pseudo cho hai view khác nhau và đổi giữa các lần đọc;
  - block 11 chỉ nằm trong optimizer chính;
  - các cờ detach cắt đúng kênh gradient;
  - capacity đơn điệu, nằm trong [1, M];
  - `dist_est` xếp đúng thứ tự kích thước lớp Known;
  - các tổ hợp cờ sai bị chặn;
  - `--imb_ratio` bị chặn với dataset không hỗ trợ;
  - công thức EMA không đổi.
- `tests/test_kaggle_launcher.py`, 9 test:
  - dry-run push cho 4 cấu hình, rồi giải nén bundle và tự kiểm lệnh như phía Kaggle;
  - 4 yêu cầu sai bị từ chối;
  - tìm dữ liệu và tạo shim cho CUB, Cars, Aircraft, CIFAR.
- `tests/smoke_train_cpu.py`:
  - chạy thật `train.main()` 6 epoch cho Base, XCE, Prototype, Prototype_Tailaware, Full_wo_Tail, Full (+teacher), Full_detach (mode 2), Base + pseudo mode 3;
  - resume Full thêm 2 epoch: mang theo mẫu pseudo, teacher và optimizer.
- Trên code DINOv2 thật (`facebookresearch/dinov2`, không có trọng số):
  - đúng 14 tham số của block 11 được mở;
  - cách đọc chỉ số block mới cho kết quả giống hệt cách cũ trên cả 175 tham số;
  - nạp offline với file trọng số khớp chính xác;
  - CLS lấy qua `forward_backbone_tokens` bằng đúng `forward` của hub.

**Chưa kiểm:** chạy trên GPU với dữ liệu thật (cần Kaggle), và thời gian mỗi epoch trên T4/P100.

## Phần B. Việc agent làm

Nguyên tắc:
- **Không sửa code.** Chỉ dùng cờ có sẵn.
- Bước nào báo lỗi hoặc không khớp mục "kỳ vọng" thì **dừng và báo về**, gửi kèm log.
- Không dùng và không báo bất kỳ số nào từ dòng `ORACLE-BEST` hay file `*.oracle_test.pt`.
- Lệnh viết cho PowerShell trên Windows, mỗi lệnh một dòng, chạy từ thư mục gốc repo.

### B1. Áp patch (5 phút)

```powershell
git clone https://github.com/taamnguyeen04/Alo_SimGCD
cd Alo_SimGCD
git checkout -b simgcd-fix-v1 3b2edaf
git am ..\simgcd-fix-v1.patch
git log --oneline -2
```

Kỳ vọng: commit trên cùng là `simgcd-fix-v1: ...`, ngay dưới là `3b2edaf Add RP2k dataloader`.

Nếu `git am` lỗi, chạy `git am --abort`, thử `git -c core.autocrlf=false am ..\simgcd-fix-v1.patch`. Vẫn lỗi thì chạy `git apply --check ..\simgcd-fix-v1.patch` và báo lại nguyên văn lỗi.

### B2. Kiểm tra trên máy (2–5 phút, CPU)

```powershell
pip install pytest loguru scikit-learn scipy pandas tqdm
python -m pytest -q tests/test_simgcd_fix.py tests/test_kaggle_launcher.py
python tests/smoke_train_cpu.py
```

Kỳ vọng:
- `20 passed`.
- Smoke test in 9 dòng `[SMOKE] … ok` và kết thúc bằng `ALL SMOKE CONFIGS PASSED`.

Không đạt thì **dừng**. Chạy lại smoke với `$env:SMOKE_KEEP=1` để giữ log, rồi gửi về.

### B3. Chuẩn bị Kaggle

1. Kiểm tra `kaggle --version` chạy được và `~\.kaggle\kaggle.json` là tài khoản sẽ dùng. Nhiều tài khoản thì đổi bằng `$env:KAGGLE_CONFIG_DIR="D:\kaggle_acc2"`.
2. Dữ liệu mặc định là dataset `nguyntrnminhtm/gcd-data` (giống BaCon). Runner tự tìm CUB (thư mục có `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, `images/`) và Cars (devkit chính thức, bản repack `anno_*.csv`, hoặc file `.mat` nằm rải rác). Không tìm được thì log in cây thư mục và thoát với mã 2: gửi phần đó về.
3. DINOv2:
   - Kernel bật Internet sẵn (`enable_internet: true`), torch.hub tự tải.
   - Nếu tài khoản không có Internet, thêm `--extra-datasets <dataset DINOv2 offline>` (dataset chứa `hubconf.py` và `dinov2_vitb14_pretrain.pth`, ví dụ bản dùng cho BaCon). Runner tự đặt `SIMGCD_DINO_REPO` và `SIMGCD_DINO_WEIGHTS`.

### B4. Run thử (canary), 1 run, khoảng 15–30 phút

```powershell
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 0 --epochs 3 --kmeans-eval-freq 1 --exp-name-suffix canary --dry-run
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 0 --epochs 3 --kmeans-eval-freq 1 --exp-name-suffix canary
```

Lệnh `--dry-run` phải in lệnh `train.py` có `--imb_ratio 10 --seed 0 --use_parts --enable_pseudo_labeling --pseudo_mode 1 --enable_novel_pseudo --exact_log_dir`.

Khi kernel xong, tải output về:

```powershell
kaggle kernels output <user>/simgcd-cub-full-imb10-s0-canary -p .\kaggle_out\canary
```

Mở `kaggle_out\canary\outputs\simgcd\log\simgcd_cub_Full_imb10_s0_canary\log.txt` và kiểm từng dòng:

| Dòng log | Kỳ vọng |
|---|---|
| `[simgcd-fix-v1] commit=` | có, `device=cuda:0` |
| `[DATA] cub imb_ratio=10` | `labelled=867 unlabelled=1456 test=5794 | known=100 novel=100` |
| `[AdaPart] Enabled` | `tail-aware=ON`, `detach_global=False` |
| `[AdaPart] optimizers` | `block-11 extra group: OFF` |
| `[TAIL-AWARE] estimate at start` | có; known max/min > 1 (đuôi dài); `M_target range=[1.00,3.00]` |
| `[EVAL ep0] Test` | có đủ `head`, `global`, `km_cls`, `km_concat` |
| `[FINAL — REPORT] test` | có; file `final_metrics.json` tồn tại |
| `Train Epoch: 0 … | Ns` | **ghi lại N (giây/epoch)** để ước lượng thời gian một run 200 epoch |

Với 3 epoch thì pseudo chưa chạy (bắt đầu từ ep30), nên không cần kiểm phần pseudo ở đây.

Nếu Cars nằm trong kế hoạch, chạy thêm một canary Cars với `--dataset-name cars --imb-ratio 10 --config Base --epochs 2`. Kỳ vọng `[DATA] scars imb_ratio=10 | labelled=1715 unlabelled=2916 test=8041 | known=98 novel=98`.

**Thời gian:** 200 epoch ≈ 200 × N giây, cộng khoảng 10–20% cho K-means. Nếu vượt 8 giờ:
- (a) thêm `--fp16`, phải ghi chú cho mọi hàng của bảng; **hoặc**
- (b) để run dừng ở `--time-budget-hours 8.5` rồi resume (B6).

Phải chọn một cách và dùng **giống nhau** cho mọi run trong cùng bảng.

### B5. Ma trận run

Mọi run 200 epoch, `--imb-ratio 10`. Mỗi dòng là một lệnh `python kaggle_push.py …`.

**Đợt 1: thay Bảng 6 (bắt buộc), 3 seed.** Đầu tiên chạy seed 0 của cả 4 hàng, đọc B7, rồi mới chạy seed 1, 2.

```powershell
python kaggle_push.py --dataset-name cub  --imb-ratio 10 --config Base --seed 0
python kaggle_push.py --dataset-name cub  --imb-ratio 10 --config Full --seed 0
python kaggle_push.py --dataset-name cars --imb-ratio 10 --config Base --seed 0
python kaggle_push.py --dataset-name cars --imb-ratio 10 --config Full --seed 0
```

Sau đó lặp lại với `--seed 1` và `--seed 2`. Tổng 12 run.

**Đợt 2: ablation trên CUB-LT, seed 0** (thêm seed 1, 2 nếu đủ quota).

```powershell
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config XCE --seed 0
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Prototype --seed 0
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Prototype_Tailaware --seed 0
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full_wo_Tail --seed 0
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --aux-detach-global --seed 0
python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Pseudo --seed 0
```

| Cặp so sánh | Trả lời câu hỏi |
|---|---|
| Base → XCE | Riêng việc thêm CE có nhãn Known (cùng liều với aux CE) làm gì |
| XCE → Prototype | Phần đóng góp thật của part, sau khi trừ liều CE |
| Prototype → Prototype_Tailaware | Tail-aware có tác dụng không |
| Full → Full `--aux-detach-global` | Cắt kênh dlogit có giữ hay mất lợi ích không |
| Full_wo_Tail, Pseudo | Phần của pseudo-label |

**Đợt 3 (tuỳ chọn):** thêm `--use-momentum-teacher` vào Base và Full nếu bảng chính có teacher. Hai hàng so với nhau phải cùng có hoặc cùng không có teacher.

Tên kernel tự sinh, ví dụ `simgcd-cub-full-imb10-s0`. Tên run (thư mục log) là `simgcd_cub_Full_imb10_s0`.

### B6. Resume khi hết thời gian

Dấu hiệu: log có `Time budget reached … Run is INCOMPLETE`, không có `final_metrics.json`.

1. Trên trang kernel, mở tab **Output** → **New Dataset**, đặt tên ví dụ `simgcd-cub-full-s0-part1`.
2. Đẩy lại **đúng lệnh cũ**, thêm hai cờ:

   ```powershell
   python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 0 --extra-datasets <user>/simgcd-cub-full-s0-part1 --resume-ckpt /kaggle/input/simgcd-cub-full-s0-part1/outputs/simgcd/log/simgcd_cub_Full_imb10_s0/checkpoints/model.pt
   ```

3. Kiểm log mới:
   - `[RESUME] start_epoch=<số epoch đã chạy>`;
   - `[RESUME] pseudo state restored: <n> samples` (nếu đã qua ep30);
   - `[RESUME] teacher state restored` (nếu có teacher).

### B7. Đọc log một run 200 epoch (chỉ kiểm, không sửa)

| Kiểm | Kỳ vọng / phải báo về nếu |
|---|---|
| `[TAIL-AWARE] after epN` mỗi 10 epoch | Có. Giá trị `corr(gate_sum, M_target)` trong dòng `[AdaPart] gates` theo thời gian: **ghi lại** ở ep0, ep100, ep199. Nếu `frac_open` và `gate_sum` gần như không đổi suốt 200 epoch thì gate trơ, báo về |
| `[MODE 1] Best train class: c (… K classes tied …)` | Ghi lại K. Nếu K lớn và `[D1 known door] n=` gần 0 qua nhiều vòng thì cửa Known gần như không làm gì (hành vi gốc của BaCon). Báo về, không sửa |
| `[D1 known door] Correct` | Nay đúng nghĩa trên CUB. Ghi lại % ở mỗi vòng |
| `[D2 novel door] … Purity` | Ghi lại % độ thuần và số dims |
| `[NOVEL-PSEUDO] Failed` | Không được có. Nếu có thì gửi 30 dòng quanh đó |
| `[FINAL — REPORT] test` / `du` | Có. Đây là các số được phép báo cáo |
| `[ORACLE-BEST …]` | Bỏ qua, không đưa vào bảng |

### B8. Gom kết quả và gửi về

Tải output từng kernel vào `.\kaggle_out\<tên run>\`, rồi chạy:

```powershell
python tools/collect_results.py .\kaggle_out --head head --csv results_head.csv
python tools/collect_results.py .\kaggle_out --head km_cls --csv results_kmcls.csv
```

Gửi về:
1. Hai file CSV và phần bảng in ra màn hình.
2. Với mỗi run: `log.txt`, `final_metrics.json`, `effective_config.json`. **Không** gửi checkpoint.
3. Các ghi chú ở B7: giây/epoch, K bị hoà, % D1, độ thuần D2, `corr` của gate.

## Phần C. Quyết định còn mở (chốt trước khi nhìn số, ghi vào báo cáo)

1. **Thước đo chính** (`--eval_primary`).
   - Mặc định là `head`: argmax đầu ra mô hình. Với ProtoTail là logit fused, với SimGCD là logit global. Đây là giao thức SimGCD.
   - Phương án khác: `km_cls` (K-means trên CLS, cùng nghĩa cho mọi mô hình, gần với giao thức bên BaCon).
   - Cả hai đều có trong `final_metrics.json`. Phải chọn một làm cột chính **trước** khi xem số, và dùng cho mọi hàng.
2. **Kênh của aux CE.** Mặc định giữ đúng v1 (không detach). Nguyên tắc P1 ở v7 nghiêng về cắt kênh. Gợi ý luật đặt trước: nếu `Full --aux-detach-global` ≥ `Full` − 0,5 điểm (test, `head`, trung bình 3 seed) thì dùng bản detach làm phương pháp chính.
3. **Thứ tự π̂ của lớp Novel** trong `dist_est.py`: giữ y như BaCon (kích thước cụm xếp giảm dần rồi gán theo chỉ số). Head dim của Novel không có thứ tự cố định, nên target capacity của từng lớp Novel chưa chắc ứng với đúng lớp đó. Nếu tail-aware không có tác dụng, đây là nghi phạm đầu tiên. Không sửa trong đợt này.
4. **Cửa Known mode 1** chọn lớp có train-acc cao nhất. Trên CUB-LT rất nhiều lớp hoà ở 1.0 nên gần như không làm gì. Giữ nguyên để đúng với bài; log đã in số lớp bị hoà.
5. **fp16:** mặc định tắt (giống SimGCD gốc). Chỉ bật nếu B4 cho thấy không kịp, và khi đó bật cho mọi hàng.
