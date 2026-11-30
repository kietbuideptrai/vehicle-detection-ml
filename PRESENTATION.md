---
title: Chuẩn bị PPT — Nhận dạng phương tiện
date: 2026-11-25
tags:
  - project
  - presentation
  - machine-learning
  - computer-vision
aliases:
  - Slide outline Vehicle Detection
status: draft
---

# Chuẩn bị PPT — Nhận dạng phương tiện

> [!info] Mục đích file này
> Đây là bản thảo nội dung từng slide cho bài thuyết trình đồ án môn Máy học. Mỗi slide có: nội dung chính, gợi ý hình ảnh và speaker notes. Các ô `{{...}}` là chỗ cần điền số thật sau khi huấn luyện trên dataset Roboflow.

## Pitch 1 phút

> [!abstract] Mở đầu có thể nói luôn
> "Đồ án của chúng em giải bài toán nhận dạng phương tiện từ ảnh và video. Chúng em dùng dataset Roboflow `vehicle-detection-by9xs` với hơn 9.2k ảnh và 5 lớp: car, truck, bus, motorbike, microbus. Mô hình dùng YOLOv8, huấn luyện theo định dạng YOLO và demo bằng giao diện Gradio: tải ảnh, bật webcam hoặc upload video là ra bounding box và số lượng xe theo từng lớp. Hiện máy tính chỉ có CPU nên chúng em chuẩn bị hai chế độ: demo ngay với YOLOv8n COCO, và fine-tune thật trên subset nhỏ khi có API key Roboflow."

## Checklist trước khi trình bày

- [ ] `cd` vào thư mục đồ án.
- [ ] Chạy `make demo` để có ảnh kết quả mẫu.
- [ ] Chạy `make app` và mở `http://127.0.0.1:7860`.
- [ ] Nếu đã có API key: điền `.env`, chạy `make data && make subset && make train`, sau đó điền các ô `{{...}}`.
- [ ] Chuẩn bị sẵn 1 ảnh xe nhiều phương tiện và 1 video ngắn 5–10 giây để demo.
- [ ] Nhớ: nếu chưa fine-tune thì nói rõ đang dùng **COCO fallback**, lớp `microbus` chưa có.

---

## Slide 1 — Tiêu đề

**Nhận dạng phương tiện bằng YOLOv8**

Đồ án cuối kỳ môn Máy học · Nhóm: `{{Tên nhóm}}` · Người trình bày: `{{Tên}}` · Ngày: 25/11/2026

> [!tip] Hình nền
> Ảnh `outputs/images/sample_traffic_detected.jpg` hoặc ảnh đường phố có xe buýt/xe hơi, mờ đi 30% rồi đè chữ.

> [!note]- Speaker notes
> Mở đầu ngắn: "Đồ án của chúng em nhận dạng và đếm phương tiện trong ảnh/video. Đây là bài toán object detection, không chỉ phân loại ảnh."

---

## Slide 2 — Bài toán & động lực

- **Bài toán:** xác định vị trí và lớp của từng phương tiện trong ảnh/video.
- **Đầu ra:** bounding box + nhãn lớp + độ tin cậy + số lượng xe theo lớp.
- **Ứng dụng:** giao thông thông minh, đếm xe, phân tích luồng phương tiện, hỗ trợ xe tự lái.
- **Yêu cầu demo:** chạy được trên ảnh, webcam và video; hiện kết quả trực quan.

> [!tip] Hình minh họa
> Sơ đồ: `Ảnh giao thông → bounding box màu → bảng đếm xe`.

> [!note]- Speaker notes
> Nhấn mạnh khác biệt với image classification: classification chỉ trả lời "ảnh có xe gì", detection trả lời "xe ở đâu và có bao nhiêu".

---

## Slide 3 — Dataset

- Nguồn: Roboflow Universe — [vehicle-detection-by9xs](https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs)
- Workspace: `lynkeus03` · định dạng tải về: YOLOv8
- Quy mô: **> 9.2k ảnh** được gán nhãn bounding box.
- 5 lớp: `car`, `truck`, `bus`, `motorbike`, `microbus`.

| Lớp | Ý nghĩa | Ghi chú |
|---|---|---|
| car | Xe hơi | Lớp phổ biến nhất |
| truck | Xe tải | |
| bus | Xe buýt | Có trong ảnh mẫu demo |
| motorbike | Xe máy | COCO gọi là `motorcycle` |
| microbus | Xe mini-bus | Chỉ có sau khi fine-tune |

> [!warning] Trạng thái hiện tại
> Máy chưa có `ROBOFLOW_API_KEY` nên dataset thật chưa được tải. Demo hiện dùng YOLOv8n COCO và ánh xạ sang 4/5 lớp.

> [!note]- Speaker notes
> Nếu được hỏi về license: dataset là open-source trên Roboflow Universe; cần trích dẫn nguồn trong slide cuối.

---

## Slide 4 — Mục tiêu & phạm vi

- **Mục tiêu 1:** xây dựng pipeline huấn luyện YOLOv8 trên dataset Roboflow.
- **Mục tiêu 2:** đánh giá mô hình bằng precision, recall, mAP@50, mAP@50-95.
- **Mục tiêu 3:** demo thời gian thực trên ảnh, webcam và video.
- **Phạm vi:** nhận dạng 5 lớp phương tiện; có tracking ByteTrack để đếm xe không trùng; chưa đếm theo hướng đi.

> [!note]- Speaker notes
> Phạm vi giúp giới hạn câu hỏi: nếu được hỏi tracking, trả lời "chúng em dùng ByteTrack có sẵn trong Ultralytics để gán ID và đếm không trùng; chưa làm DeepSORT hay đếm theo hướng đi".

---

## Slide 5 — Kiến trúc pipeline

```mermaid
graph LR
    A[Roboflow dataset] --> B[YOLO format: images/labels]
    B --> C[Subset 300 train / 60 val]
    C --> D[YOLOv8n fine-tune]
    D --> E[best.pt]
    E --> F[Detector: predict + vẽ box]
    F --> G[Gradio: ảnh / webcam / video]
    A -. chưa có API key .-> H[YOLOv8n COCO fallback]
    H --> F
```

> [!note]- Speaker notes
> Nhấn mạnh hai nhánh: nhánh trên là quy trình đúng dataset 5 lớp; nhánh dưới là phương án demo ngay không cần API key.

---

## Slide 6 — Mô hình YOLOv8

- One-stage detector: dự đoán box và class cùng lúc, nhanh hơn two-stage như Faster R-CNN.
- Backbone + neck + head; dùng `yolov8n` (nano) phù hợp CPU.
- Ảnh đầu vào resize về `640 × 640` (demo subset có thể dùng `320`).
- Output: `class_id`, `confidence`, `bbox = (x1, y1, x2, y2)`.

| Tham số | Giá trị demo | Ghi chú |
|---|---|---|
| model | `yolov8n.pt` | pretrained COCO |
| epochs | 5 (subset) / `{{30}}` (full) | CPU nên chọn ngắn |
| batch | 8 | tùy RAM |
| imgsz | 640 | 320 cho smoke test |
| device | `cpu` | máy không có GPU NVIDIA |

> [!tip] Hình minh họa
> Sơ đồ YOLOv8 đơn giản từ docs Ultralytics, hoặc ảnh architecture trong `outputs/vehicle_yolov8n/` sau khi train.

> [!note]- Speaker notes
> Giải thích chọn nano: máy chỉ có 16 luồng CPU, không có CUDA; yolov8n vẫn inference ~20–30 ms/ảnh ở 320px.

---

## Slide 7 — Chuẩn bị dữ liệu

- Roboflow tải về cấu trúc: `train/images`, `train/labels`, `valid/images`, `valid/labels`, `test`, `data.yaml`.
- Mỗi ảnh có file `.txt` tương ứng: `class x_center y_center w h` (tọa độ chuẩn hóa 0–1).
- Lệnh tạo subset: `make subset` → `data/subset/data.yaml`.
- Subset mặc định: 300 ảnh train + 60 ảnh val, `seed=42` để tái hiện.

```bash
make data     # cần ROBOFLOW_API_KEY trong .env
make subset   # tạo data/subset/data.yaml
```

> [!note]- Speaker notes
> Nói rõ tại sao subset: train full 9.2k ảnh trên CPU rất lâu; subset để kịp demo và kiểm tra pipeline trước khi train thật.

---

## Slide 8 — Huấn luyện

```bash
make train
# tương đương:
# .venv/bin/python -m vehicle_detection.cli train \
#   --data data/subset/data.yaml --epochs 5
```

- Transfer learning từ `yolov8n.pt` COCO.
- Ultralytics tự override đầu ra từ 80 lớp xuống 5 lớp.
- Kết quả lưu tại `outputs/vehicle_yolov8n/weights/best.pt`.
- Log, curve loss và ảnh augment nằm trong `outputs/vehicle_yolov8n/`.

> [!note]- Speaker notes
> Nếu chạy thử smoke test với 2 ảnh/1 epoch, mAP50 lên tới ~0.995 nhưng **không có nghĩa là model tốt** — chỉ chứng minh pipeline chạy. Không dùng số này làm kết quả đồ án.

---

## Slide 9 — Đánh giá

| Metric | Ý nghĩa ngắn | Giá trị |
|---|---|---|
| Precision | Trong các dự đoán, bao nhiêu là đúng | `{{P}}` |
| Recall | Trong các xe thật, tìm được bao nhiêu | `{{R}}` |
| mAP@50 | mAP khi IoU ≥ 0.5 | `{{mAP50}}` |
| mAP@50-95 | mAP trung bình nhiều ngưỡng IoU | `{{mAP50-95}}` |

Lệnh lấy số:

```bash
make eval
```

> [!warning] Chỗ cần điền
> Thay các ô `{{...}}` bằng số trong bảng kết quả của `make eval` sau khi train thật. Nếu chưa train, ghi "chưa có; demo dùng COCO fallback".

> [!note]- Speaker notes
> Giải thích mAP là trung bình AP trên các lớp; mAP@50-95 khắt khe hơn mAP@50.

---

## Slide 10 — Demo 1: COCO fallback

```bash
make demo
```

Kết quả đã chạy trên máy:

- Ảnh xe buýt: `assets/sample_traffic.jpg` → **1 bus**.
- Ảnh xe máy: `assets/sample_motorbike.jpg` → **1 motorbike** (`make demo-moto`).
- Bbox + confidence được lưu trong `outputs/images/*_detected.json`.

```json
{
  "total": 1,
  "counts": {"car": 0, "truck": 0, "bus": 1, "motorbike": 0, "microbus": 0}
}
```

> [!note]- Speaker notes
> Nói rõ đây là chế độ chưa fine-tune: lọc COCO lấy car/bus/truck/motorcycle (COCO id 3 → `motorbike`), nên `microbus = 0`. Đã test riêng ảnh xe máy: model phát hiện `motorcycle` với confidence ~0.93 và chương trình ghi thành `motorbike`. Đây là phần demo chạy ngay trên máy hiện tại.

---

## Slide 11 — Demo 2: Model fine-tune 5 lớp

> [!todo] Slide này dùng sau khi có weights thật
> Chưa có số liệu; điền ảnh kết quả và bảng đếm xe từ `best.pt`.

```bash
# Sau khi make train xong, app tự dùng best.pt
make app
```

Nội dung cần có:

- Ảnh kết quả với 5 lớp màu khác nhau.
- Bảng counts: `{{car}}`, `{{truck}}`, `{{bus}}`, `{{motorbike}}`, `{{microbus}}`.
- So sánh trước/sau: COCO fallback `1 bus` vs fine-tune `{{...}}`.

> [!note]- Speaker notes
> Nhấn mạnh giá trị của việc fine-tune: có thêm `microbus` và nhãn đúng theo dataset của đề tài, không bị lẫn person/stop sign như COCO gốc.

---

## Slide 12 — Demo giao diện Gradio

```bash
make app
# http://127.0.0.1:7860
```

- Tab **Ảnh / Webcam**: upload ảnh hoặc chụp từ webcam → bấm "Nhận dạng" → hiện ảnh đã vẽ box + JSON detections.
- Tab **Video**: upload video → chọn "Nhận dạng mỗi N frame" → tải video kết quả.
- Checkbox **Bật tracking** dùng ByteTrack: gán `#id` lên box và trả `unique_counts`.
- Video kết quả được mã hóa **H.264 / yuv420p**, phát được trong Gradio và trình duyệt.
- Slider `conf`, `IoU` cho phép chỉnh ngưỡng trực tiếp khi demo.

```bash
make track   # outputs/videos/demo_tracked.mp4
# 120 frames | 120 detections | unique_counts={'bus': 1}
```

> [!tip] Kịch bản demo 60 giây
> 1) Upload ảnh mẫu → 2) Kéo conf xuống 0.15 để hiện thêm xe mờ → 3) Kéo lên 0.5 để loại bỏ nhiễu → 4) Upload video 5 giây → 5) Đọc bảng counts.

> [!note]- Speaker notes
> Nếu mạng/app chậm, nói đã test sẵn ở local; Gradio chạy hoàn toàn trên máy, không gửi ảnh lên cloud.

---

## Slide 13 — Kết quả & so sánh

| Tiêu chí | COCO fallback | Fine-tune Roboflow |
|---|---|---|
| Số lớp | 4/5 | 5/5 |
| Có `microbus` | Không | `{{Có}}` |
| Nguồn weights | `yolov8n.pt` | `outputs/.../best.pt` |
| Demo ngay | Có | Cần train |
| mAP@50 | Không đo | `{{mAP50}}` |

> [!note]- Speaker notes
> Chốt: COCO fallback giúp demo ngay; fine-tune mới là kết quả học thuật của đồ án.

---

## Slide 14 — Khó khăn & hạn chế

- Máy **không có GPU**, huấn luyện full dataset rất chậm → dùng subset CPU.
- Python 3.15: `roboflow` phải cài `--no-deps`; `onnxruntime` chưa có wheel → chưa export ONNX.
- Dataset có lớp `microbus` dễ nhầm với `bus`; cần nhiều dữ liệu và augment.
- Đếm theo khung hình (chế độ thường) vẫn đếm trùng; đã cung cấp chế độ tracking ByteTrack để đếm theo `track_id`. Xe bị che khuất lâu vẫn có thể đổi ID.
- Ánh sạng tối, xe bị che khuất làm giảm recall.

> [!note]- Speaker notes
> Trả lời thẳng các hạn chế sẽ tạo uy tín hơn là giấu đi. Nhấn mạnh đây là đồ án môn học, ưu tiên pipeline chạy được và giải thích được.

---

## Slide 15 — Kết luận & hướng mở rộng

- Đã xây dựng pipeline hoàn chỉnh: tải dataset → huấn luyện → đánh giá → demo.
- Demo chạy được trên ảnh, webcam và video bằng Gradio.
- Hướng mở rộng:
  - Train full 9.2k ảnh với GPU để tăng mAP.
  - Nâng cấp sang DeepSORT/OC-SORT và đếm xe theo vùng/hướng đi.
  - Export ONNX/TensorRT để triển khai edge device.
  - Cloud deployment (Gradio Share / FastAPI).

> [!note]- Speaker notes
> Kết bằng một câu: "Đồ án đã đáp ứng yêu cầu demo; phần còn lại là tối ưu độ chính xác và tốc độ."

---

## Slide 16 — Câu hỏi & tài liệu tham khảo

- Roboflow Universe: <https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs>
- Ultralytics YOLOv8 docs: <https://docs.ultralytics.com/>
- Gradio docs: <https://www.gradio.app/docs/>

**Q&A.** Câu hỏi gợi ý đã chuẩn bị ở phần dưới.

> [!note]- Speaker notes
> Mời giảng viên đặt câu hỏi. Nếu bị hỏi quá sâu về metric, quay lại slide 9.

---

## Phụ lục — Câu hỏi thường gặp

**Vì sao chọn YOLOv8 mà không dùng Faster R-CNN?**
One-stage nhanh hơn, dễ train transfer learning và chạy được trên CPU; đồ án ưu tiên demo thời gian thực.

**Vì sao dùng `yolov8n`?**
Phiên bản nano nhỏ nhất, inference nhanh trên CPU Ryzen 7 8845H; khi có GPU có thể đổi sang `yolov8s/m`.

**Vì sao chỉ train 5 epoch?**
Đây là smoke test trên subset để kịp demo. Khi có GPU/API key thì tăng số epoch và dùng full dataset.

**mAP@50 và mAP@50-95 khác nhau thế nào?**
mAP@50 tính ở IoU ≥ 0.5; mAP@50-95 lấy trung bình từ 0.5 đến 0.95, khắt khe hơn.

**Tại sao lớp `microbus` bằng 0 ở demo hiện tại?**
Vì đang dùng YOLOv8n COCO không có lớp này; chỉ xuất hiện sau khi fine-tune trên dataset Roboflow 5 lớp.

**Có đếm được số xe đang đi qua không?**
Có. Bật checkbox "Bật tracking" trong tab Video hoặc dùng `make track`. Với video mẫu 6 giây: 120 detection nhưng `unique_counts = {'bus': 1}` nhờ ByteTrack.

---

## Phụ lục — Lệnh cheat sheet

```bash
cd "$HOME/Documents/ObsidianVault/30 Projects/ML -Đồ án cuối kỳ"

source .venv/bin/activate          # terminal của bạn (không cần trong Makefile)
make demo                          # ảnh mẫu + JSON
make video                         # video mẫu -> outputs/videos/demo_detected.mp4
make track                         # video + ByteTrack -> outputs/videos/demo_tracked.mp4
make app                           # http://127.0.0.1:7860
make data                          # cần ROBOFLOW_API_KEY
make subset
make train
make eval

# CLI trực tiếp
python -m vehicle_detection.cli detect --source assets/sample_traffic.jpg --save-json
python -m vehicle_detection.cli webcam --source 0
python -m vehicle_detection.cli video --source assets/demo_input.mp4 --save outputs/videos/demo_detected.mp4
python -m vehicle_detection.cli video --source assets/demo_input.mp4 --save outputs/videos/demo_tracked.mp4 --track
python -m vehicle_detection.cli detect --source "path/to/images/*.jpg"
```
