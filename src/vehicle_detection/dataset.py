"""Tải dataset Roboflow và tạo subset nhỏ để huấn luyện demo trên CPU."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

from .config import CLASS_NAMES, CONFIG

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_dataset(
    api_key: str | None = None,
    version: int | None = None,
    fmt: str = "yolov8",
    location: str | Path | None = None,
) -> Path:
    """Tải dataset từ Roboflow Universe về thư mục data/."""
    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Chưa cài roboflow. Xem README để cài với --no-deps.") from exc

    key = api_key or CONFIG.require_api_key()
    target = Path(location).expanduser() if location else CONFIG.data_dir
    target.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=key)
    project = rf.workspace(CONFIG.workspace).project(CONFIG.dataset)
    dataset = project.version(version or CONFIG.version).download(fmt, location=str(target))
    return Path(getattr(dataset, "location", str(target)))


def _find_source_dir(source: str | Path | None) -> Path:
    if source:
        path = Path(source).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {path}")
        return path

    expected = CONFIG.data_dir / f"{CONFIG.dataset}-{CONFIG.version}"
    if expected.is_dir():
        return expected
    candidates = [p for p in CONFIG.data_dir.iterdir() if p.is_dir() and (p / "data.yaml").exists()]
    if not candidates:
        raise FileNotFoundError(
            "Chưa có dataset trong data/. Chạy `make data` (cần ROBOFLOW_API_KEY) trước."
        )
    return sorted(candidates)[-1]


def _copy_split(source_dir: Path, dest_dir: Path, split: str, count: int, rng: random.Random) -> int:
    image_dir = source_dir / split / "images"
    label_dir = source_dir / split / "labels"
    if not image_dir.exists():
        alt = "valid" if split == "val" else "val"
        image_dir = source_dir / alt / "images"
        label_dir = source_dir / alt / "labels"
    if not image_dir.exists():
        return 0

    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if count > 0 and len(images) > count:
        images = rng.sample(images, count)

    out_images = dest_dir / split / "images"
    out_labels = dest_dir / split / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    for image in images:
        label = label_dir / f"{image.stem}.txt"
        if not label.exists():
            continue
        shutil.copy2(image, out_images / image.name)
        shutil.copy2(label, out_labels / label.name)
        copied += 1
    return copied


def make_subset(
    source: str | Path | None = None,
    dest: str | Path | None = None,
    train_count: int = 300,
    val_count: int = 60,
    seed: int = 42,
) -> Path:
    """Tạo dataset con theo định dạng YOLO để train nhanh, trả về đường dẫn data.yaml."""
    source_dir = _find_source_dir(source)
    dest_dir = Path(dest).expanduser() if dest else CONFIG.data_dir / "subset"
    if dest_dir.exists():
        shutil.rmtree(dest_dir)

    rng = random.Random(seed)
    n_train = _copy_split(source_dir, dest_dir, "train", train_count, rng)
    n_val = _copy_split(source_dir, dest_dir, "val", val_count, rng)
    if n_train == 0:
        raise RuntimeError(f"Không copy được ảnh train từ {source_dir}")

    data_yaml = {
        "path": str(dest_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "val/images",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    out_file = dest_dir / "data.yaml"
    out_file.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    print(f"Subset: {n_train} ảnh train, {n_val} ảnh val -> {out_file}")
    return out_file
