"""Tải ảnh mẫu công khai để demo ngay không cần API key."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

SAMPLES = {
    "sample_traffic.jpg": "https://ultralytics.com/images/bus.jpg",
    "sample_motorbike.jpg": (
        "https://images.unsplash.com/photo-1558981806-ec527fa84c39"
        "?auto=format&fit=crop&w=800&q=80"
    ),
}


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, url in SAMPLES.items():
        dest = ASSETS / name
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"Đã có ảnh mẫu: {dest}")
            continue
        print(f"Đang tải {url} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"Đã lưu: {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main())
