---
title: Kế hoạch tự xây dựng CNN nhận diện phương tiện
date: 2026-11-30
tags:
  - project
  - machine-learning
  - pytorch
  - planning
status: proposed
---

# Kế hoạch tự xây dựng CNN nhận diện phương tiện (nhóm 4 người)

> [!info] Quyết định gốc
> Xây **CNN phân loại ảnh bằng PyTorch thuần**, **không dùng Ultralytics, không dùng trọng số pretrained**
> (kể cả `torchvision.models(..., weights=...)`). Code YOLOv8 hiện tại trong `src/vehicle_detection/`
> được giữ lại làm **baseline đối chiếu**, không phải thành phần của mô hình tự xây dựng.

## 1. Mục tiêu và tiêu chí chấp nhận

**Mục tiêu học thuật:** tự viết các thành phần cốt lõi (dataset loader, augmentation, kiến trúc, training loop,
metrics, inference) để nhóm hiểu rõ từng khâu thay vì gọi API có sẵn.

**Bài toán:** phân loại ảnh đã crop vào 5 lớp `car`, `truck`, `bus`, `motorbike`, `microbus` (theo `configs/data.yaml`).

| Chỉ tiêu | Mục tiêu tối thiểu | Ghi chú |
| --- | --- | --- |
| Macro-F1 trên tập test (khóa) | ≥ 0.75 | Không tuning trên tập test |
| Accuracy trên tập test | ≥ 0.80 | Báo cáo kèm macro-F1 vì lớp lệch |
| F1 lớp `motorbike` | ≥ 0.80 | Lớp dễ nhất, phải đạt |
| F1 lớp `microbus` | ≥ 0.55 | Lớp khó nhất, báo cáo riêng confusion với `bus` |
| Thời gian train 1 epoch | ≤ 4 phút / CPU | Ảnh 128×128, batch 64 |
| Reproducibility | Cùng seed → cùng kết quả ±1% | Lưu config + seed + commit hash vào checkpoint |

> [!warning] Kỳ vọng thực tế
> CNN tự viết, train từ đầu trên CPU sẽ **không đạt mAP của YOLOv8 COCO**. Đây là kết quả mong đợi:
> đồ án đánh giá quá trình tự xây dựng và phân tích, không phải cạnh tranh SOTA. So sánh công bằng
> ở cùng bài toán phân loại (crop từ YOLO làm "oracle crop").

## 2. Phạm vi làm / không làm

**Làm**

- Tự sinh tập phân loại từ box trong dataset Roboflow đã có sẵn (~9.2k ảnh, 5 lớp).
- Tự định nghĩa mạng CNN (Conv/BN/ReLU, residual block, GAP, head phân loại).
- Tự viết training loop PyTorch: AMP trên CPU không dùng, mixed precision chỉ bật khi có GPU.
- Tự viết augmentation, metrics, confusion matrix, script predict, giao diện Gradio tối giản.
- Baseline: majority class + YOLOv8 hiện tại (chỉ để đối chiếu).

**Không làm (tránh lan rộng đề tài)**

- Không tự viết detector từ đầu (anchor, NMS, FPN, loss IoU...) trong đợt này.
- Không dùng weights COCO/ImageNet cho mô hình mới.
- Không commit ảnh, nhãn, weights, `.env` lên GitHub (đã có trong `.gitignore`).
- Không mở rộng sang nhận diện biển số / đếm xe trong đợt này.

> [!tip] Nếu còn thời gian (stretch goal)
> Thêm **sliding-window inference**: trượt cửa sổ 128×128 qua ảnh, chạy CNN phân loại, lấy điểm cao nhất
> rồi gộp bằng NMS tự viết (~30 dòng). Khi đó có bounding box mà vẫn không cần detector phức tạp.
> Ghi rõ đây là phần mở rộng, không bắt buộc để đạt điểm.

## 3. Dữ liệu: biến nhãn detection thành nhãn phân loại

Không cần gán nhãn lại từ đầu. Dataset Roboflow đã có file `.txt` mỗi ảnh theo định dạng
`class x_center y_center width height` (đã normalize).

Quy trình (`src/vehicle_cnn/data.py`):

1. Đọc `data.yaml`, duyệt từng split `train/valid/test`.
2. Với mỗi dòng nhãn: tính box pixel, mở rộng 5–10% (padding), crop bằng PIL/OpenCV,
   resize **letterbox** về 128×128 (giữ tỉ lệ, viền xám) để tránh méo xe.
3. Ghi manifest `data/cnn_manifest/{train,val,test}.csv`: `image_path,label,source_image,box_id`.
   Lưu `source_image` để kiểm soát rò rỉ dữ liệu.
4. **Chia split theo ảnh gốc**, không chia theo crop: mọi crop của cùng một ảnh phải nằm trong cùng một split.
5. Loại crop quá nhỏ (< 20×20 px) và crop bị cắt quá 50% ra ngoài ảnh.
6. Cân bằng lớp: cap số crop mỗi lớp (ví dụ 6000) + `class_weights` trong loss; không oversample mù quáng.
7. Kiểm tra trùng lặp ảnh gốc (hash perceptual) giữa train và test, logs lại số lượng loại bỏ.

> [!warning] Rò rỉ dữ liệu là lỗi dễ mắc nhất
> 9.2k ảnh có nhiều frame liên tiếp từ cùng video. Nếu crop của frame kế cận rơi vào cả train và test,
> số liệu sẽ bị inflate. Bắt buộc chạy script kiểm tra hash trước khi train và ghi kết quả vào báo cáo.

Augmentation (chỉ trên train): lật ngang `p=0.5`, xoay ±10°, color jitter nhẹ, random erasing `p=0.2`.
Không dùng RandomResizedCrop mạnh vì có thể cắt mất đầu xe buýt/xe tải.

## 4. Kiến trúc và huấn luyện

### 4.1 Mạng đề xuất (~1–3M params, CPU-friendly)

```text
Input 3x128x128
Stem: Conv3x3(32) -> BN -> ReLU -> Conv3x3(32) -> BN -> ReLU -> MaxPool   # 64x64
Stage1: ResidualBlock(32->64) x2         # 64x64
Stage2: ResidualBlock(64->128) x2 + pool # 32x32
Stage3: ResidualBlock(128->256) x2 + pool# 16x16
Head: GlobalAveragePool -> Dropout(0.3) -> Linear(256->128) -> ReLU -> Linear(128->5)
```

`ResidualBlock` tự viết: `conv1(3x3) -> BN -> ReLU -> conv2(3x3) -> BN -> (+skip) -> ReLU`;
dùng `1x1 conv` khi cần đổi kênh. Không gọi `torchvision.models`.

### 4.2 Cấu hình huấn luyện khởi đầu

| Tham số | Giá trị | Lý do |
| --- | --- | --- |
| Optimizer | AdamW, lr=3e-4, weight_decay=1e-4 | ổn định khi train từ đầu |
| Scheduler | CosineAnnealing + 3 epoch warmup | tránh quá khớp sớm |
| Loss | CrossEntropy(label_smoothing=0.1) + class weights | lớp `microbus` ít hơn |
| Batch / epochs | 64 / 30 (early stopping patience=6) | phù hợp CPU |
| Input | 128×128 | tốc độ vs thông tin |
| Seed | 42 (có thể chạy 3 seed để báo cáo độ lệch) | reproducibility |
| Logging | CSV epoch + JSON config + `best.pt` | không cần framework ngoài |

Checkpoint lưu: `state_dict`, `config`, `seed`, `epoch`, `val_f1`, `git_commit`, `class_names`.

### 4.3 Thử nghiệm theo thứ tự ưu tiên (mỗi lần chỉ đổi 1 yếu tố)

1. Baseline đơn giản nhất (stem + 2 stage) → xác nhận pipeline chạy end-to-end.
2. Thêm residual + class weights → đo lại macro-F1.
3. Thêm augmentation → đo lại.
4. Thay GAP bằng AdaptiveAvgPool + dropout cao hơn nếu overfit.
5. (Tuỳ chọn) knowledge-free distillation: dùng xác suất của YOLO làm label mềm — **vẫn không dùng weights YOLO trong model**, nhưng phải ghi rõ trong báo cáo nếu làm.

## 5. Đánh giá

- Chạy eval **1 lần duy nhất** trên test sau khi chốt hyperparameter bằng val.
- Báo cáo: accuracy, macro-F1, per-class precision/recall/F1, confusion matrix (ảnh PNG),
  độ tin cậy (confidence histogram), 20 ảnh predict sai tiêu biểu.
- So sánh 3 cột: `majority`, `YOLOv8 crop oracle` (baseline hiện tại), `CNN tự viết`.
- Ablation tối thiểu: không augmentation, không class weights, có/có residual.
- Lưu toàn bộ kết quả vào `outputs/reports/` (đã bị git ignore; chỉ commit báo cáo tóm tắt trong `docs/`).

## 6. Chia việc cho 4 người

| Vai trò | Người | Trách nhiệm chính | Deliverable |
| --- | --- | --- | --- |
| A — Data lead | điền tên | Roboflow download, crop script, split chống leakage, data card | `src/vehicle_cnn/data.py`, manifest, báo cáo phân bố lớp |
| B — Model engineer | điền tên | Kiến trúc CNN, residual block, training loop, checkpoint | `model.py`, `train.py`, checkpoint tốt nhất |
| C — Eval & experiments | điền tên | Metrics, confusion matrix, ablation, baseline, bảng kết quả | `evaluate.py`, `docs/RESULTS.md` |
| D — Demo & docs | điền tên | CLI predict, Gradio, video demo, README, slides | `predict.py`, `app_cnn.py`, cập nhật `PRESENTATION.md` |

> [!note] Thành viên repo (cập nhật 2026-11-30)
> Chủ repo: `kietbuideptrai` (admin). Đã gửi lời mời **write/push** tới
> `GIaHan411`, `qhuy99999` và `Waanyo1311` (liên lạc: `minhquan131106@gmail.com`).
> Các lời mời đang chờ chấp nhận; danh sách collaborator chính thức sẽ hiện sau khi accept.
> Bảng vai trò phía trên để trống tên theo yêu cầu — nhóm tự điền khi chốt.

**Quy ước nhóm**

- Mỗi người làm trên branch `feature/<vai-trò>-<tên-ngắn>`, mở PR, ít nhất 1 người khác review.
- Người B review code data (A), người C review model (B), người A review eval (C), người B review demo (D).
- Standup 15 phút / tuần: cái gì xong / cái gì block / quyết định cần chốt.
- Không ai được sửa `configs/cnn.yaml` của người khác mà không comment trong PR.

## 7. Lộ trình 6 tuần

| Tuần | Mốc | Việc chính | Ai |
| --- | --- | --- | --- |
| 1 | M0 Setup | Clone repo, `.env` riêng, `make data`, kiểm tra GPU/CPU, chốt schema manifest, viết skeleton package | Cả nhóm (A dẫn) |
| 2 | M1 Data | Crop + split + kiểm tra leakage, histogram lớp, baseline majority | A, C hỗ trợ |
| 3 | M2 Model chạy được | CNN đơn giản train 1 epoch trên subset 300 crop, overfit có chủ đích để test pipeline | B |
| 4 | M3 Full train | Train 30 epoch toàn tập, early stopping, class weights, augmentation; checkpoint tốt nhất | B, A hỗ trợ data |
| 5 | M4 Eval + ablation | Chốt hyperparam bằng val, chạy test 1 lần, confusion matrix, so sánh baseline | C |
| 6 | M5 Demo + báo cáo | Gradio/CLI predict, video demo, `docs/RESULTS.md`, cập nhật slides, dọn repo | D, cả nhóm review |

> Nén trong 3 tuần nếu dataset đã có sẵn: gộp M0+M1, M2+M3, M4+M5; bỏ ablation thứ 3.

## 8. Cấu trúc code đề xuất

```text
src/vehicle_cnn/
  config.py      # dataclass đọc configs/cnn.yaml, seed, paths
  data.py        # YOLO label -> crop, manifest, Dataset, DataLoader, augment
  model.py       # ConvBlock, ResidualBlock, VehicleCNN (tự viết)
  train.py       # train_one_epoch, validate, checkpoint, early stopping
  evaluate.py    # metrics, confusion matrix, so sánh baseline
  predict.py     # predict_image, predict_video (tùy chọn sliding-window)
  app_cnn.py     # Gradio tối giản cho mô hình mới
configs/cnn.yaml # mọi hyperparameter, không hard-code
tests/           # test crop, test split leakage, test shape output model
docs/RESULTS.md  # bảng kết quả cuối kỳ (commit được, không chứa ảnh/weights)
```

Hợp đồng tối thiểu để 4 người làm song song:

```python
VehicleCNN(num_classes: int, width: float = 1.0) -> nn.Module  # forward(x: [B,3,128,128]) -> logits [B,5]
build_manifest(cfg: Config) -> dict[str, Path]                  # trả 3 csv train/val/test
build_loaders(cfg: Config) -> tuple[DataLoader, DataLoader, DataLoader]
train_one_epoch(model, loader, optimizer, loss_fn, cfg) -> dict[str, float]
evaluate(model, loader, cfg) -> dict[str, float]                 # accuracy, macro_f1, per_class_f1
predict_image(model, image: Path | np.ndarray, cfg) -> list[dict]  # {label, score, box?}
```

`src/vehicle_detection/` giữ nguyên làm baseline; **không import ultralytics từ package `vehicle_cnn`**.

## 9. Rủi ro và cách xử lý

| Rủi ro | Tín hiệu sớm | Xử lý |
| --- | --- | --- |
| CPU train quá chậm | > 4 phút/epoch | Giảm 128→96, batch 64→128, subset 1500 crop, fewer epochs |
| Overfit | val loss tăng sau epoch 5 | Dropout, weight decay, early stopping, thêm augmentation |
| `bus` ↔ `microbus` nhầm | ô confusion lớn | Gộp thành 1 lớp "bus_like" **chỉ khi có lý do đề tài cho phép**, ghi rõ trong báo cáo |
| Leakage giữa split | hash ảnh trùng | Chia theo source image, regenerate manifest, chạy lại eval |
| Thiếu API key Roboflow | `make data` lỗi | Dùng ảnh mẫu `assets/` + crop thủ công 100 ảnh để chạy pipeline; xin key trước tuần 1 |
| Kết quả thua YOLO nhiều | macro-F1 < 0.6 | Kiểm tra nhãn crop, lr, class weights; báo cáo trung thực, nhấn mạnh giá trị tự xây dựng |

## 10. Việc cần làm trong 7 ngày tới

- [ ] A: copy `.env.example` → `.env`, điền `ROBOFLOW_API_KEY`, chạy `make data` thành công.
- [ ] A: viết `scripts/build_cnn_manifest.py`, xuất manifest + báo cáo số crop theo lớp.
- [ ] B: tạo `src/vehicle_cnn/` với `model.py` + `train.py`, train 1 epoch trên subset 100 ảnh.
- [ ] C: viết `evaluate.py` và bảng baseline majority + YOLO oracle.
- [ ] D: tạo branch `feature/demo-cnn`, giữ nguyên Gradio cũ, chuẩn bị tab mới cho CNN.
- [ ] Cả nhóm: chốt `configs/cnn.yaml` và điền tên vào bảng phân công mục 6.

---

Xem thêm: [README](../README.md) · [Bài thuyết trình](../PRESENTATION.md)
