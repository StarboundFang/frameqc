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


def parse_crop_spec(spec: str) -> tuple[float, float, float, float]:
    """Parse ``x,y,w,h`` relative crop (each 0..1, box inside the frame)."""
    try:
        values = tuple(float(v) for v in spec.split(","))
    except ValueError:
        raise ValueError("crop must be x,y,w,h numbers, e.g. 0.25,0.1,0.5,0.5") from None
    if len(values) != 4:
        raise ValueError("crop must be x,y,w,h, e.g. 0.25,0.1,0.5,0.5")
    x, y, w, h = values
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
            and x + w <= 1 and y + h <= 1):
        raise ValueError("crop box must lie inside the frame (x+w<=1, y+h<=1)")
    return values  # type: ignore[return-value]


def apply_relative_crop(image: Image.Image,
                        crop: tuple[float, float, float, float]) -> Image.Image:
    """Crop the same relative region from any image size (face-drift checks)."""
    x, y, w, h = crop
    box = (round(x * image.width), round(y * image.height),
           round((x + w) * image.width), round((y + h) * image.height))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("crop region is empty at this image size")
    return image.crop(box)


def reference_sheet(path: str, reference: str, count: int = 12, cols: int = 4,
                    thumb_w: int = 320,
                    crop: tuple[float, float, float, float] | None = None
                    ) -> Image.Image:
    """Locked reference image first, then sampled frames, in one grid.

    Identity/wardrobe drift is easiest to see against the approved still
    rather than frame-to-frame. ``crop`` (relative x,y,w,h) applies the same
    region to the reference and every frame — e.g. a face box — so small
    drift is not lost at thumbnail size.
    """
    if cols < 1:
        raise ValueError("cols must be >= 1")
    if thumb_w < 1:
        raise ValueError("thumb_w must be >= 1")
    info = probe(path)
    times = sample_times(info.duration, count)
    frames: list[Image.Image] = []
    labels = ["reference"]
    with Image.open(reference) as ref_im:
        ref = ref_im.convert("RGB")
    if crop:
        ref = apply_relative_crop(ref, crop)
    ref.thumbnail((thumb_w, thumb_w * 4))
    frames.append(ref.copy())
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(times):
            fp = extract_frame(path, t, os.path.join(td, f"{i}.jpg"))
            with Image.open(fp) as frame_im:
                im = frame_im.convert("RGB")
            if crop:
                im = apply_relative_crop(im, crop)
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


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class BatchResult:
    source: str
    sheet: str | None
    error: str | None = None


def find_videos(input_dir: str, recursive: bool = False) -> list[str]:
    """Video files in a folder, sorted by name (case-insensitive extension)."""
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(input_dir)
    found = []
    if recursive:
        for root, _dirs, files in os.walk(input_dir):
            for name in files:
                if os.path.splitext(name)[1].lower() in VIDEO_EXTENSIONS:
                    found.append(os.path.join(root, name))
    else:
        for name in os.listdir(input_dir):
            path = os.path.join(input_dir, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in VIDEO_EXTENSIONS:
                found.append(path)
    return sorted(found)


def batch_sheets(input_dir: str, out_dir: str, count: int = 12, cols: int = 4,
                 thumb_w: int = 320, recursive: bool = False) -> list[BatchResult]:
    """One contact sheet per clip in a folder, plus an index.html to scan them.

    A clip that fails to probe/extract is recorded in the results and the
    index instead of aborting the whole batch. Sheet filenames mirror the
    relative path (``sub/clip.mp4`` -> ``sub__clip.jpg``) so recursive
    batches cannot collide.
    """
    import html as _html

    videos = find_videos(input_dir, recursive=recursive)
    if not videos:
        raise ValueError(f"no video files found in {input_dir}")
    os.makedirs(out_dir, exist_ok=True)
    results: list[BatchResult] = []
    for path in videos:
        rel = os.path.relpath(path, input_dir)
        stem = os.path.splitext(rel)[0].replace(os.sep, "__")
        sheet_name = f"{stem}.jpg"
        sheet_path = os.path.join(out_dir, sheet_name)
        try:
            contact_sheet(path, count=count, cols=cols, thumb_w=thumb_w).save(
                sheet_path, quality=88)
            results.append(BatchResult(source=rel, sheet=sheet_name))
        except Exception as exc:  # keep going: one bad clip must not kill a batch
            results.append(BatchResult(source=rel, sheet=None, error=str(exc)))
    rows = []
    for r in results:
        if r.sheet:
            rows.append(
                f'<figure><figcaption>{_html.escape(r.source)}</figcaption>'
                f'<img src="{_html.escape(r.sheet)}" loading="lazy"></figure>')
        else:
            rows.append(
                f'<figure><figcaption>{_html.escape(r.source)} — failed: '
                f'{_html.escape(r.error or "")}</figcaption></figure>')
    index = ("<!doctype html><meta charset=utf-8><title>frameqc batch</title>"
             "<style>body{font-family:sans-serif}img{max-width:100%}</style>"
             "<h1>frameqc batch</h1>" + "\n".join(rows))
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as fh:
        fh.write(index)
    return results
