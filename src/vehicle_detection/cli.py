"""CLI cho demo, huấn luyện và export mô hình."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from .config import CLASS_NAMES, CONFIG
from .dataset import download_dataset, make_subset
from .detector import VehicleDetector
from .video_io import make_playable

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", default="auto", help="Đường dẫn weights; 'auto' dùng best.pt nếu có")
    parser.add_argument("--conf", type=float, default=CONFIG.conf)
    parser.add_argument("--iou", type=float, default=CONFIG.iou)
    parser.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    parser.add_argument("--device", default=CONFIG.device)


def _collect_sources(source: str) -> list[str]:
    path = Path(source).expanduser()
    if path.is_file():
        return [str(path)]
    if path.is_dir():
        return [str(p) for p in sorted(path.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    return sorted(glob.glob(source, recursive=True))


def cmd_detect(args: argparse.Namespace) -> None:
    sources = _collect_sources(args.source)
    if not sources:
        raise SystemExit(f"Không tìm thấy ảnh nào từ: {args.source}")

    detector = VehicleDetector(args.weights, args.conf, args.iou, args.imgsz, args.device)
    print("Model:", json.dumps(detector.info(), ensure_ascii=False))

    output_dir = Path(args.output).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    for source in sources:
        try:
            result = detector.predict(source)
        except Exception as exc:
            print(f"[SKIP] {source}: {exc}")
            continue
        suffix = Path(source).suffix or ".jpg"
        out_path = output_dir / f"{Path(source).stem}_detected{suffix}"
        cv2.imwrite(str(out_path), result.annotated)
        payload = result.payload()
        print(f"[OK] {source} -> {out_path} | {payload['total']} xe | {payload['counts']}")
        if args.save_json:
            json_path = out_path.with_suffix(".json")
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"     JSON: {json_path}")


def cmd_webcam(args: argparse.Namespace) -> None:
    detector = VehicleDetector(args.weights, args.conf, args.iou, args.imgsz, args.device)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được camera/video: {args.source}")

    writer = None
    if args.save:
        out_path = Path(args.save).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Nhấn 'q' hoặc ESC để thoát.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = detector.predict(frame)
            image = result.annotated

            if args.save:
                if writer is None:
                    height, width = image.shape[:2]
                    writer = cv2.VideoWriter(
                        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height)
                    )
                writer.write(image)

            cv2.imshow("Vehicle Detection", image)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def cmd_video(args: argparse.Namespace) -> None:
    """Xử lý video headless. Có thể dùng ByteTrack để đếm xe không trùng."""
    detector = VehicleDetector(args.weights, args.conf, args.iou, args.imgsz, args.device)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width == 0 or height == 0:
        raise SystemExit(f"Video không có khung hình hợp lệ: {args.source}")

    out_path = Path(args.save).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_name(f"{out_path.stem}_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    stride = max(1, args.stride)
    counts = {name: 0 for name in CLASS_NAMES}
    seen: dict[str, set[str]] = {name: set() for name in CLASS_NAMES}
    detections = 0
    frame_idx = 0

    mode = "tracking (ByteTrack)" if args.track else f"detect mỗi {stride} frame"
    print(f"Đang xử lý video: {args.source} -> {out_path} ({mode})")
    try:
        if args.track:
            for frame, dets in detector.track_stream(args.source, conf=args.conf, iou=args.iou):
                writer.write(frame)
                frame_idx += 1
                detections += len(dets)
                for order, det in enumerate(dets):
                    counts[det.class_name] = counts.get(det.class_name, 0) + 1
                    key = f"id{det.track_id}" if det.track_id is not None else f"f{frame_idx}_{order}"
                    seen.setdefault(det.class_name, set()).add(key)
        else:
            cap = cv2.VideoCapture(args.source)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    result = detector.predict(frame)
                    frame = result.annotated
                    detections += len(result.detections)
                    for name, count in result.counts.items():
                        counts[name] = counts.get(name, 0) + count
                writer.write(frame)
                frame_idx += 1
            cap.release()
    finally:
        writer.release()

    make_playable(raw_path, out_path)
    print(f"[OK] {frame_idx} frames | {detections} detections | counts={counts}")
    if args.track:
        unique_counts = {name: len(ids) for name, ids in seen.items() if ids}
        print(f"Đếm không trùng (track_id): {unique_counts}")
    print(f"Video kết quả: {out_path}")


def cmd_download_data(args: argparse.Namespace) -> None:
    location = download_dataset(args.api_key, args.version, args.format, args.location)
    print(f"Dataset đã tải về: {location}")


def cmd_subset(args: argparse.Namespace) -> None:
    make_subset(args.source, args.dest, args.train_count, args.val_count, args.seed)


def cmd_train(args: argparse.Namespace) -> None:
    data_yaml = CONFIG.find_data_yaml(args.data)
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(Path(args.project).expanduser()),
        name=args.name,
    )
    print(f"Xong. Weights: {Path(args.project).expanduser() / args.name / 'weights' / 'best.pt'}")


def cmd_eval(args: argparse.Namespace) -> None:
    data_yaml = CONFIG.find_data_yaml(args.data)
    model = YOLO(CONFIG.resolve_weights(args.weights))
    model.val(data=str(data_yaml), split=args.split, imgsz=args.imgsz, device=args.device)


def cmd_export(args: argparse.Namespace) -> None:
    model = YOLO(CONFIG.resolve_weights(args.weights))
    path = model.export(format=args.format, imgsz=args.imgsz)
    print(f"Exported: {path}")


def cmd_serve(args: argparse.Namespace) -> None:
    from .app import launch

    launch(host=args.host, port=args.port, share=args.share)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vehicle-detection",
        description="Đồ án nhận dạng phương tiện — YOLOv8 + Roboflow + Gradio",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("detect", help="Nhận dạng ảnh/thư mục ảnh")
    p.add_argument("--source", required=True)
    p.add_argument("--output", default=str(CONFIG.output_dir / "images"))
    p.add_argument("--save-json", action="store_true")
    _add_inference_args(p)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("webcam", help="Nhận dạng webcam hoặc video")
    p.add_argument("--source", default="0", help="0 = webcam, hoặc đường dẫn video")
    p.add_argument("--save", help="Lưu video đã vẽ bounding box (.mp4)")
    _add_inference_args(p)
    p.set_defaults(func=cmd_webcam)

    p = sub.add_parser("video", help="Nhận dạng file video, xuất video đã vẽ box")
    p.add_argument("--source", required=True, help="Đường dẫn video đầu vào")
    p.add_argument("--save", default=str(CONFIG.output_dir / "videos" / "detected.mp4"))
    p.add_argument("--stride", type=int, default=2, help="Nhận dạng mỗi N frame (CPU nên dùng 2-3)")
    p.add_argument("--track", action="store_true", help="Dùng ByteTrack để đếm xe không trùng")
    _add_inference_args(p)
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("download-data", help="Tải dataset Roboflow (cần API key)")
    p.add_argument("--api-key")
    p.add_argument("--version", type=int, default=CONFIG.version)
    p.add_argument("--format", default="yolov8")
    p.add_argument("--location")
    p.set_defaults(func=cmd_download_data)

    p = sub.add_parser("subset", help="Tạo subset nhỏ để train nhanh")
    p.add_argument("--source")
    p.add_argument("--dest")
    p.add_argument("--train-count", type=int, default=300)
    p.add_argument("--val-count", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_subset)

    p = sub.add_parser("train", help="Huấn luyện / fine-tune YOLOv8")
    p.add_argument("--data")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    p.add_argument("--device", default=CONFIG.device)
    p.add_argument("--project", default=str(CONFIG.output_dir))
    p.add_argument("--name", default="vehicle_yolov8n")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="Đánh giá mô hình")
    p.add_argument("--weights", default="auto")
    p.add_argument("--data")
    p.add_argument("--split", default="test")
    p.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    p.add_argument("--device", default=CONFIG.device)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("export", help="Export sang ONNX")
    p.add_argument("--weights", default="auto")
    p.add_argument("--format", default="onnx")
    p.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("serve", help="Chạy giao diện Gradio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.set_defaults(func=cmd_serve)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
