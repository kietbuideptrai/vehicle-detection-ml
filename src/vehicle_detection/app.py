"""Giao diện Gradio: ảnh, webcam (snapshot) và video."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import gradio as gr

from .config import CLASS_NAMES, CONFIG
from .detector import VehicleDetector, to_rgb
from .video_io import make_playable

_detectors: dict[str, VehicleDetector] = {}


def _model_choices() -> list[str]:
    choices = ["auto", "yolov8n.pt (COCO)"]
    if CONFIG.output_dir.exists():
        for path in sorted(CONFIG.output_dir.rglob("*.pt")):
            choices.append(str(path))
    if CONFIG.trained_weights.exists() and str(CONFIG.trained_weights) not in choices:
        choices.append(str(CONFIG.trained_weights))
    return choices


def _get_detector(model_choice: str) -> VehicleDetector:
    key = "auto" if not model_choice or model_choice == "auto" else model_choice
    if key == "yolov8n.pt (COCO)":
        key = "yolov8n.pt"
    if key not in _detectors:
        _detectors[key] = VehicleDetector(key)
    return _detectors[key]


def predict_image(image: Any, model_choice: str, conf: float, iou: float) -> tuple[Any, dict[str, Any]]:
    if image is None:
        return None, {"error": "Chưa có ảnh đầu vào"}
    detector = _get_detector(model_choice)
    detector.conf, detector.iou = float(conf), float(iou)
    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = detector.predict(frame_bgr)
    return to_rgb(result.annotated), result.payload()


def detector_to_payload(counts: dict[str, int], seen: dict[str, set[str]]) -> dict[str, Any]:
    unique_counts = {name: len(ids) for name, ids in seen.items() if ids}
    return {
        "total": sum(counts.values()),
        "counts": counts,
        "total_unique": sum(unique_counts.values()),
        "unique_counts": unique_counts,
        "tracking": True,
    }


def predict_video(
    video_path: str | None,
    model_choice: str,
    conf: float,
    iou: float,
    stride: int,
    use_tracking: bool = False,
) -> tuple[str | None, dict[str, Any]]:
    if not video_path:
        return None, {"error": "Chưa có video đầu vào"}

    detector = _get_detector(model_choice)
    detector.conf, detector.iou = float(conf), float(iou)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, {"error": f"Không mở được video: {video_path}"}

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width == 0 or height == 0:
        return None, {"error": "Video không có khung hình hợp lệ"}

    output_dir = CONFIG.output_dir / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"detected_{int(time.time())}.mp4"
    raw_path = out_path.with_name(f"{out_path.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_idx = 0
    counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}
    seen: dict[str, set[str]] = {name: set() for name in CLASS_NAMES}
    last_payload: dict[str, Any] = {"error": "Không xử lý được khung hình nào"}
    stride = max(1, int(stride))

    try:
        if use_tracking:
            for frame, dets in detector.track_stream(video_path, conf=conf, iou=iou):
                writer.write(frame)
                frame_idx += 1
                for order, det in enumerate(dets):
                    counts[det.class_name] = counts.get(det.class_name, 0) + 1
                    key = f"id{det.track_id}" if det.track_id is not None else f"f{frame_idx}_{order}"
                    seen.setdefault(det.class_name, set()).add(key)
                last_payload = detector_to_payload(counts, seen)
        else:
            cap = cv2.VideoCapture(video_path)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    result = detector.predict(frame)
                    last_payload = result.payload()
                    frame = result.annotated
                writer.write(frame)
                frame_idx += 1
            cap.release()
    finally:
        writer.release()

    make_playable(raw_path, out_path)
    last_payload["frames"] = frame_idx
    last_payload["output"] = str(out_path)
    return str(out_path), last_payload


def build_app() -> gr.Blocks:
    choices = _model_choices()
    examples = [[str(CONFIG.sample_image)]] if CONFIG.sample_image.exists() else None

    with gr.Blocks(title="Vehicle Detection Demo") as demo:
        gr.Markdown(
            "# 🚗 Nhận dạng phương tiện\n"
            "YOLOv8 · dataset Roboflow `vehicle-detection-by9xs` · demo cho đồ án Máy học.\n\n"
            "> Chưa có weights huấn luyện? Chọn `yolov8n.pt (COCO)` để demo ngay."
        )

        with gr.Tabs():
            with gr.TabItem("Ảnh / Webcam"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_input = gr.Image(
                            label="Ảnh hoặc webcam", type="numpy", sources=["upload", "webcam"], height=360
                        )
                        model_image = gr.Dropdown(choices=choices, value="auto", label="Model")
                        conf_image = gr.Slider(0.05, 0.9, CONFIG.conf, step=0.05, label="Ngưỡng conf")
                        iou_image = gr.Slider(0.1, 0.9, CONFIG.iou, step=0.05, label="Ngưỡng IoU")
                        btn_image = gr.Button("Nhận dạng", variant="primary")
                    with gr.Column(scale=1):
                        image_output = gr.Image(label="Kết quả", type="numpy", height=360)
                        stats_image = gr.JSON(label="Thống kê & detections")
                if examples:
                    gr.Examples(examples=examples, inputs=image_input, label="Ảnh mẫu")
                btn_image.click(
                    predict_image,
                    inputs=[image_input, model_image, conf_image, iou_image],
                    outputs=[image_output, stats_image],
                )

            with gr.TabItem("Video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(label="Video đầu vào")
                        model_video = gr.Dropdown(choices=choices, value="auto", label="Model")
                        conf_video = gr.Slider(0.05, 0.9, CONFIG.conf, step=0.05, label="Ngưỡng conf")
                        iou_video = gr.Slider(0.1, 0.9, CONFIG.iou, step=0.05, label="Ngưỡng IoU")
                        stride_video = gr.Slider(1, 10, 3, step=1, label="Nhận dạng mỗi N frame")
                        track_video = gr.Checkbox(
                            value=False,
                            label="Bật tracking — đếm xe không trùng (ByteTrack)",
                            info="Bật thì sẽ gán ID cho từng xe và bỏ qua stride.",
                        )
                        btn_video = gr.Button("Xử lý video", variant="primary")
                    with gr.Column(scale=1):
                        video_output = gr.Video(label="Video kết quả")
                        stats_video = gr.JSON(label="Thống kê")
                btn_video.click(
                    predict_video,
                    inputs=[video_input, model_video, conf_video, iou_video, stride_video, track_video],
                    outputs=[video_output, stats_video],
                )

        with gr.Accordion("Thông tin model", open=False):
            gr.JSON(value=_get_detector("auto").info(), label="Config hiện tại")

    return demo


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    app = build_app()
    app.launch(server_name=host, server_port=port, share=share, theme=gr.themes.Soft())


def main() -> None:
    launch()


if __name__ == "__main__":
    main()
