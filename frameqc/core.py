"""Core helpers: probe a video, extract frames, build contact sheets.

Everything shells out to ffprobe/ffmpeg (no video decoding in Python) and
uses Pillow only for tiling stills, so it stays fast and dependency-light.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass

from PIL import Image, ImageDraw


@dataclass
class VideoInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float


def probe(path: str) -> VideoInfo:
    """Return duration/size/fps of the first video stream via ffprobe."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate",
            "-show_entries", "format=duration",
            "-of", "json", path,
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    num, _, den = stream["avg_frame_rate"].partition("/")
    fps = float(num) / float(den or 1)
    return VideoInfo(
        path=path,
        duration=float(data["format"]["duration"]),
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
    )


def sample_times(duration: float, count: int) -> list[float]:
    """Evenly spaced timestamps, inset from both ends to avoid black frames."""
    if count < 1:
        raise ValueError("count must be >= 1")
    if count == 1:
        return [duration / 2]
    margin = min(0.3, duration * 0.05)
    start, end = margin, max(margin, duration - margin)
    step = (end - start) / (count - 1)
    return [start + i * step for i in range(count)]


def extract_frame(path: str, t: float, out_path: str) -> str:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", path,
         "-frames:v", "1", "-vf", "format=yuvj420p", "-q:v", "2", out_path],
        check=True,
    )
    return out_path


def _tile(images: list[Image.Image], cols: int, labels: list[str] | None,
          label_h: int = 22) -> Image.Image:
    rows = math.ceil(len(images) / cols)
    w = max(im.width for im in images)
    h = max(im.height for im in images)
    sheet = Image.new("RGB", (cols * w, rows * (h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(images):
        x, y = (i % cols) * w, (i // cols) * (h + label_h)
        sheet.paste(im, (x + (w - im.width) // 2, y))
        if labels:
            draw.text((x + 4, y + h + 4), labels[i], fill="black")
    return sheet


def contact_sheet(path: str, count: int = 12, cols: int = 4,
                  thumb_w: int = 320) -> Image.Image:
    """Grid of evenly sampled frames, each labelled with its timestamp."""
    info = probe(path)
    times = sample_times(info.duration, count)
    frames, labels = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(times):
            fp = extract_frame(path, t, os.path.join(td, f"{i}.jpg"))
            im = Image.open(fp).convert("RGB")
            im.thumbnail((thumb_w, thumb_w * 4))
            frames.append(im.copy())
            labels.append(f"{t:.2f}s")
    return _tile(frames, cols, labels)


def compare_sheet(path_a: str, path_b: str, count: int = 6,
                  thumb_w: int = 320) -> Image.Image:
    """Two videos side by side at matched relative timestamps (A left, B right)."""
    info_a, info_b = probe(path_a), probe(path_b)
    times_a = sample_times(info_a.duration, count)
    times_b = sample_times(info_b.duration, count)
    frames, labels = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, (ta, tb) in enumerate(zip(times_a, times_b)):
            for tag, path, t in (("A", path_a, ta), ("B", path_b, tb)):
                fp = extract_frame(path, t, os.path.join(td, f"{i}{tag}.jpg"))
                im = Image.open(fp).convert("RGB")
                im.thumbnail((thumb_w, thumb_w * 4))
                frames.append(im.copy())
                labels.append(f"{tag} {t:.2f}s")
    return _tile(frames, 2, labels)
