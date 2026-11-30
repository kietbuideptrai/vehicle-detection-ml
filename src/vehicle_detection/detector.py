"""Lớp nhận dạng phương tiện dùng YOLOv8 (Ultralytics)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .config import CLASS_COLORS, CLASS_NAMES, COCO_TO_PROJECT, CONFIG

# COCO có 80 lớp; nếu model chứa các lớp đặc trưng này thì coi là model COCO,
# dù file .pt đã được tải về máy (tránh lẫn person/stop sign vào kết quả).
COCO_MARKERS = {"person", "bicycle", "stop sign"}


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 (pixel)
    track_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "class": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": list(self.bbox),
        }
        if self.track_id is not None:
            data["track_id"] = self.track_id
        return data


@dataclass
class DetectionResult:
    annotated: np.ndarray  # ảnh BGR đã vẽ bounding box
    detections: list[Detection] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    source: str = ""
    unique_counts: dict[str, int] | None = None

    def payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "source": self.source,
            "total": sum(self.counts.values()),
            "counts": self.counts,
            "detections": [d.to_dict() for d in self.detections],
        }
        if self.unique_counts is not None:
            data["unique_counts"] = self.unique_counts
            data["total_unique"] = sum(self.unique_counts.values())
            data["tracking"] = True
        return data


class VehicleDetector:
    """Load YOLOv8, dự đoán, vẽ box và (tuỳ chọn) tracking bằng ByteTrack."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        device: str | None = None,
    ) -> None:
        self.weights = CONFIG.resolve_weights(weights)
        self.conf = CONFIG.conf if conf is None else conf
        self.iou = CONFIG.iou if iou is None else iou
        self.imgsz = CONFIG.imgsz if imgsz is None else imgsz
        self.device = CONFIG.device if device is None else device
        self.model = YOLO(self.weights)
        self.uses_coco_fallback = self._looks_like_coco(self.model)

    @staticmethod
    def _looks_like_coco(model: YOLO) -> bool:
        names = getattr(model, "names", {}) or {}
        labels = {str(value) for value in names.values()}
        return len(COCO_MARKERS & labels) >= 2

    @property
    def class_names(self) -> list[str]:
        if self.uses_coco_fallback:
            return list(CLASS_NAMES)
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            return [str(names[i]) for i in sorted(names)]
        return list(CLASS_NAMES)

    def info(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "coco_fallback": self.uses_coco_fallback,
            "classes": self.class_names,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "tracking": True,
        }

    def _class_name(self, cls_id: int) -> str | None:
        if self.uses_coco_fallback:
            return COCO_TO_PROJECT.get(cls_id)
        names = getattr(self.model, "names", {}) or {}
        return str(names.get(cls_id, cls_id))

    def detections_from_result(self, result: Any) -> list[Detection]:
        """Lấy các box phương tiện từ một Results, kể cả track_id nếu có."""
        detections: list[Detection] = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = self._class_name(cls_id)
            if class_name is None:
                continue
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
            track_id = None
            if box.id is not None and len(box.id) > 0:
                try:
                    track_id = int(box.id[0])
                except (TypeError, ValueError):
                    track_id = None
            detections.append(Detection(class_name, confidence, (x1, y1, x2, y2), track_id))
        return detections

    def predict(self, source: Any, conf: float | None = None, iou: float | None = None) -> DetectionResult:
        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou

        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results:
            raise ValueError(f"Không đọc được ảnh/video từ nguồn: {source}")
        result = results[0]
        image = result.orig_img.copy() if result.orig_img is not None else None
        if image is None:
            raise ValueError(f"Không đọc được ảnh/video từ nguồn: {source}")

        detections = self.detections_from_result(result)
        counts = {name: 0 for name in CLASS_NAMES}
        for detection in detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        self.draw_detections(image, detections)

        source_name = source if isinstance(source, str) else "camera"
        return DetectionResult(annotated=image, detections=detections, counts=counts, source=source_name)

    def track_stream(
        self, source: Any, conf: float | None = None, iou: float | None = None
    ) -> Iterator[tuple[np.ndarray, list[Detection]]]:
        """Duyệt từng frame với ByteTrack, yield (ảnh đã vẽ, detections có track_id)."""
        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou
        results = self.model.track(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=self.imgsz,
            device=self.device,
            tracker="bytetrack.yaml",
            persist=True,
            stream=True,
            verbose=False,
        )
        for result in results:
            image = result.orig_img.copy() if result.orig_img is not None else None
            if image is None:
                continue
            detections = self.detections_from_result(result)
            self.draw_detections(image, detections)
            yield image, detections

    def draw_detections(self, image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        for detection in detections:
            self._draw(image, detection)
        return image

    @staticmethod
    def _draw(image: np.ndarray, detection: Detection) -> None:
        x1, y1, x2, y2 = detection.bbox
        height, width = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        color = CLASS_COLORS.get(detection.class_name, (0, 255, 255))

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        if detection.track_id is not None:
            label = f"#{detection.track_id} " + label
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(text_h + baseline + 4, y1)
        cv2.rectangle(image, (x1, label_y - text_h - baseline - 4), (x1 + text_w + 6, label_y + 2), color, -1)
        cv2.putText(
            image,
            label,
            (x1 + 3, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR (OpenCV) sang RGB để hiển thị trong Gradio."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
