---
title: Nhận dạng phương tiện — Đồ án máy học
date: 2026-11-25
tags:
  - project
  - machine-learning
  - computer-vision
  - yolo
aliases:
  - Vehicle Detection Project
status: in-progress
---

# Nhận dạng phương tiện (Vehicle Detection)

Đồ án môn Máy học dùng dataset Roboflow [vehicle-detection-by9xs](https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs) của `lynkeus03`: >9.2k ảnh, 5 lớp `car`, `truck`, `bus`, `motorbike`, `microbus`.

> [!info] Hai chế độ demo
> **Demo ngay (không cần API key):** dùng YOLOv8n có sẵn của COCO, lọc ra 4 lớp phương tiện (car/bus/truck/motorcycle→motorbike). Chạy `make demo` hoặc lệnh `detect` bên dưới.
> **Demo đúng dataset 5 lớp:** cần `ROBOFLOW_API_KEY`, tải dataset rồi huấn luyện/fine-tune; xem mục [Dùng dataset Roboflow](#dùng-dataset-roboflow).

> [!tip] Hướng đi tiếp theo
> Nhóm đang chuyển sang **tự viết CNN bằng PyTorch thuần** (không Ultralytics, không pretrained weights).
> Xem [kế hoạch 6 tuần cho nhóm 4 người](docs/CNN_FROM_SCRATCH_PLAN.md) và
> [quy trình clone/branch/PR cho cả nhóm](CONTRIBUTING.md).

## Cài đặt

Máy này dùng CPU (không có GPU NVIDIA), Python 3.15. Các lệnh dưới dùng virtualenv ngay trong thư mục đồ án.

```bash
cd "ML -Đồ án cuối kỳ"  # hoặc tên thư mục bạn đã clone
make setup
```

`make setup` tạo `.venv`, cài torch CPU + ultralytics + gradio + roboflow. Nếu tự cài tay, dùng `requirements.txt` và cài riêng roboflow bằng `--no-deps` để tránh lỗi build `pillow-avif-plugin` trên Python 3.15.

## Demo nhanh (chưa cần dataset)

```bash
# Tải ảnh mẫu rồi nhận dạng, lưu kết quả vào outputs/
make demo

# Hoặc chỉ định ảnh/webcam/video bất kỳ
.venv/bin/python -m vehicle_detection.cli detect --source assets/sample_traffic.jpg
.venv/bin/python -m vehicle_detection.cli webcam --source 0

# Demo riêng xe máy (đã test: 1 motorbike)
make demo-moto

# Demo video: tạo video zoom từ ảnh mẫu rồi nhận dạng, xuất outputs/videos/demo_detected.mp4
# Output được tự chuyển sang H.264 (yuv420p + faststart) để phát được trong Gradio/trình duyệt.
make video

# Demo tracking: gán ID cho từng xe, đếm không trùng qua các frame
# Video mẫu 6s có 120 detection nhưng chỉ 1 xe duy nhất.
make track

# Giao diện web (ảnh, webcam, video)
make app
# mở http://127.0.0.1:7860
```

Kết quả in ra số lượng xe theo lớp và file ảnh/video được vẽ bounding box trong `outputs/`.

> [!tip] Nếu chưa có `assets/sample_traffic.jpg`
> Chạy `.venv/bin/python scripts/download_sample.py`. Script tải ảnh xe buýt công khai từ ultralytics.com.

## Dùng dataset Roboflow

1. Tạo API key miễn phí tại <https://app.roboflow.com/> → copy `.env.example` thành `.env` và điền `ROBOFLOW_API_KEY`.
2. Tải dataset (định dạng YOLOv8):

```bash
make data
```

3. Huấn luyện nhanh trên CPU (subset 300 ảnh train / 60 ảnh val) để demo:

```bash
make subset
make train
```

4. Đánh giá:

```bash
make eval
```

> [!warning] Export ONNX trên Python 3.15
> `onnxruntime` hiện chưa có wheel cho `cp315`, nên `make export` sẽ báo lỗi. Nếu cần ONNX, chạy lệnh này trong môi trường Python 3.11/3.12. Demo inference bằng `.pt` không bị ảnh hưởng.

Sau khi có `outputs/vehicle_yolov8n/weights/best.pt`, app và CLI sẽ tự dùng trọng số này thay vì YOLO COCO mặc định.

## Cấu trúc

```text
src/vehicle_detection/
  config.py     # đọc .env, đường dẫn, tên lớp, ánh xạ COCO -> 5 lớp
  detector.py   # load model, predict, vẽ bounding box, đếm xe
  dataset.py    # tải Roboflow, tạo subset để train nhanh
  cli.py        # detect / webcam / video / track / download-data / subset / train / eval / export
  app.py        # giao diện Gradio (ảnh + webcam + video + tracking)
  video_io.py   # chuyển output sang H.264 để phát được trong trình duyệt
configs/        # data.yaml mẫu
scripts/        # tải ảnh mẫu
assets/         # ảnh mẫu (không commit)
outputs/        # kết quả demo, weights (không commit)
```

## Tham khảo

- Dataset: <https://universe.roboflow.com/lynkeus03/vehicle-detection-by9xs>
- YOLOv8 / Ultralytics: <https://docs.ultralytics.com/>
- Gradio: <https://www.gradio.app/docs/>
