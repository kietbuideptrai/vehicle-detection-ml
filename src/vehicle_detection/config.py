"""Cấu hình dùng chung cho demo nhận dạng phương tiện."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

# Thứ tự lớp theo Roboflow Universe vehicle-detection-by9xs.
CLASS_NAMES: tuple[str, ...] = ("car", "truck", "bus", "motorbike", "microbus")

# Ánh xạ COCO -> 5 lớp của đề tài khi dùng YOLOv8n có sẵn (chưa có weights huấn luyện).
COCO_TO_PROJECT: dict[int, str] = {
    2: "car",
    3: "motorbike",  # COCO gọi là motorcycle (id 3; id 4 là airplane)
    5: "bus",
    7: "truck",
}

# Màu BGR cho bounding box.
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (255, 179, 0),
    "truck": (0, 165, 255),
    "bus": (255, 0, 0),
    "motorbike": (0, 255, 0),
    "microbus": (255, 0, 255),
}


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser() if raw else default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Thông số mặc định, có thể ghi đè qua biến môi trường trong .env."""

    api_key: str = os.getenv("ROBOFLOW_API_KEY", "")
    workspace: str = os.getenv("ROBOFLOW_WORKSPACE", "lynkeus03")
    dataset: str = os.getenv("ROBOFLOW_DATASET", "vehicle-detection-by9xs")
    version: int = _env_int("ROBOFLOW_VERSION", 1)

    conf: float = _env_float("CONF_THRESHOLD", 0.25)
    iou: float = _env_float("IOU_THRESHOLD", 0.45)
    imgsz: int = _env_int("IMG_SIZE", 640)
    device: str = os.getenv("DEVICE", "cpu")

    data_dir: Path = _env_path("DATA_DIR", PROJECT_ROOT / "data")
    output_dir: Path = _env_path("OUTPUT_DIR", PROJECT_ROOT / "outputs")
    sample_image: Path = _env_path("SAMPLE_IMAGE", PROJECT_ROOT / "assets" / "sample_traffic.jpg")

    @property
    def trained_weights(self) -> Path:
        return self.output_dir / "vehicle_yolov8n" / "weights" / "best.pt"

    @property
    def fallback_weights(self) -> str:
        # Ultralytics tự tải yolov8n.pt về ~/.cache nếu chưa có.
        return "yolov8n.pt"

    def resolve_weights(self, preferred: str | Path | None = None) -> str:
        """Ưu tiên weights truyền vào, rồi weights đã train, rồi YOLO COCO."""
        candidates: list[Path | str] = []
        if preferred and str(preferred) != "auto":
            candidates.append(Path(preferred).expanduser())
        candidates.append(self.trained_weights)
        for candidate in candidates:
            if isinstance(candidate, Path) and candidate.exists():
                return str(candidate)
        return str(preferred) if preferred and str(preferred) != "auto" else self.fallback_weights

    def find_data_yaml(self, preferred: str | Path | None = None) -> Path:
        """Tìm data.yaml do Roboflow tạo ra, hoặc dùng configs/data.yaml."""
        if preferred:
            path = Path(preferred).expanduser()
            if path.is_dir():
                path = path / "data.yaml"
            if path.exists():
                return path
            raise FileNotFoundError(f"Không tìm thấy data.yaml: {path}")

        if self.data_dir.exists():
            candidates = sorted(self.data_dir.rglob("data.yaml"))
            if candidates:
                return candidates[-1]
        fallback = PROJECT_ROOT / "configs" / "data.yaml"
        if fallback.exists():
            return fallback
        raise FileNotFoundError("Không tìm thấy data.yaml. Hãy chạy `make data` trước.")

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "Chưa có ROBOFLOW_API_KEY. Copy .env.example -> .env rồi điền key, "
                "hoặc truyền --api-key cho lệnh download-data."
            )
        return self.api_key


CONFIG = Config()
