"""Tiện ích ghi video có khả năng phát trong trình duyệt/gradio.

OpenCV chỉ ghi được mp4v trong MP4, nhiều player/browser không hỗ trợ.
Hàm ở đây chuyển sang H.264 (yuv420p + faststart) khi có ffmpeg.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def make_playable(src: Path, dst: Path) -> Path:
    """Chuyển file tạm sang H.264; trả về file cuối cùng."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        for encoder in ("libx264", "libopenh264"):
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-c:v",
                encoder,
                "-b:v",
                "2M",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dst),
            ]
            try:
                result = subprocess.run(cmd, capture_output=True, text=True)
            except OSError:
                break
            if result.returncode == 0:
                src.unlink(missing_ok=True)
                return dst
    # Không có ffmpeg / encoder H.264: giữ nguyên file mp4v.
    if src.resolve() != dst.resolve():
        shutil.move(str(src), str(dst))
    return dst
