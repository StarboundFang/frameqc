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


def image_difference(a: Image.Image, b: Image.Image) -> float:
    """Mean per-pixel difference between two images, 0.0 (same) .. 1.0.

    Both images are reduced to the same small grayscale grid first, so the
    score measures overall content/colour drift, not resolution or fine
    texture. Good enough to rank frames by how far they moved from a
    reference; it is not a perceptual identity metric.
    """
    size = (64, 64)
    ga = a.convert("L").resize(size)
    gb = b.convert("L").resize(size)
    pa, pb = ga.tobytes(), gb.tobytes()
    return sum(abs(x - y) for x, y in zip(pa, pb)) / (len(pa) * 255)


def image_ssim(a: Image.Image, b: Image.Image) -> float:
    """Global SSIM-style structural similarity, 0.0 (unrelated) .. 1.0.

    Both images are reduced to the same small grayscale grid first, then a
    single-window SSIM is computed from the grid's mean, variance and
    covariance (standard constants K1=0.01, K2=0.03, L=255). Unlike the
    mean difference, SSIM punishes structural change — edges and shapes
    moving — more than a uniform brightness shift, so it ranks face /
    composition drift differently. It is still a global statistic on a
    downscaled grid, not a sliding-window perceptual metric and not an
    identity metric.
    """
    size = (64, 64)
    pa = a.convert("L").resize(size).tobytes()
    pb = b.convert("L").resize(size).tobytes()
    n = len(pa)
    ma = sum(pa) / n
    mb = sum(pb) / n
    va = sum((x - ma) ** 2 for x in pa) / n
    vb = sum((x - mb) ** 2 for x in pb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(pa, pb)) / n
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return max(0.0, min(1.0, ssim))


def _window_ssim(pa: bytes, pb: bytes) -> float:
    n = len(pa)
    ma = sum(pa) / n
    mb = sum(pb) / n
    va = sum((x - ma) ** 2 for x in pa) / n
    vb = sum((x - mb) ** 2 for x in pb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(pa, pb)) / n
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return max(0.0, min(1.0, ssim))


def image_windowed_ssim(a: Image.Image, b: Image.Image, windows: int = 8) -> float:
    """Windowed SSIM: mean SSIM over a ``windows`` x ``windows`` grid, 0..1.

    The global :func:`image_ssim` pools the whole frame into one set of
    statistics, which over-reacts to a local change: one quadrant flipping
    black-to-white drags the global score to ~0 even though three quarters
    of the frame are pixel-identical. This splits the same 64x64 grayscale
    grid into local windows, scores each window with the standard SSIM
    formula, and returns the mean, so the score tracks the *share* of the
    frame that held up (that quadrant case scores ~0.75) and frames rank
    by how much of them drifted. ``windows`` must divide 64 and lie in
    1..64; ``windows=1`` reproduces the global score. Still a structural
    statistic on a downscaled grid, not an identity metric.
    """
    if windows < 1 or windows > 64 or 64 % windows:
        raise ValueError("windows must divide 64 and lie in 1..64")
    size = (64, 64)
    ga = a.convert("L").resize(size).tobytes()
    gb = b.convert("L").resize(size).tobytes()
    cell = 64 // windows
    scores = []
    for wy in range(windows):
        for wx in range(windows):
            wa, wb = [], []
            for row in range(wy * cell, (wy + 1) * cell):
                start = row * 64 + wx * cell
                wa.extend(ga[start:start + cell])
                wb.extend(gb[start:start + cell])
            scores.append(_window_ssim(bytes(wa), bytes(wb)))
    return sum(scores) / len(scores)


def _score_value(ref: Image.Image, im: Image.Image, metric: str) -> float:
    if metric == "diff":
        return image_difference(ref, im)
    if metric == "ssim":
        return image_ssim(ref, im)
    if metric == "wssim":
        return image_windowed_ssim(ref, im)
    raise ValueError("metric must be 'diff', 'ssim' or 'wssim'")


def _drift(value: float, metric: str) -> float:
    """Drift amount 0..1 for either metric (for ssim, drift = 1 - ssim)."""
    return value if metric == "diff" else 1.0 - value


def _score_label(ref: Image.Image, im: Image.Image, t: float, metric: str,
                 flag_threshold: float) -> tuple[str, float]:
    value = _score_value(ref, im, metric)
    flag = "!" if _drift(value, metric) >= flag_threshold else ""
    tag = {"diff": "d", "ssim": "s", "wssim": "w"}[metric]
    return f"{flag}{t:.2f}s {tag}={value * 100:.0f}%", value


def _sampled_frames(path: str, count: int,
                    crop: tuple[float, float, float, float] | None = None
                    ) -> tuple[list[float], list[Image.Image]]:
    info = probe(path)
    times = sample_times(info.duration, count)
    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(times):
            fp = extract_frame(path, t, os.path.join(td, f"{i}.jpg"))
            with Image.open(fp) as frame_im:
                im = frame_im.convert("RGB")
            if crop:
                im = apply_relative_crop(im, crop)
            frames.append(im.copy())
    return times, frames


def reference_scores(path: str, reference: str, count: int = 12,
                     crop: tuple[float, float, float, float] | None = None,
                     metric: str = "diff"
                     ) -> list[tuple[float, float]]:
    """(timestamp, score-vs-reference) for each sampled frame.

    With ``metric="diff"`` (default) scores are mean differences 0..1 (see
    :func:`image_difference`); higher means the frame drifted further from
    the approved still. With ``metric="ssim"`` scores are structural
    similarities 0..1 (see :func:`image_ssim`); *lower* means more drift,
    so drift is ``1 - ssim``. With ``crop`` set, both the reference and the
    frames are scored on that region only — e.g. a face box, where drift
    is a face-drift alarm.
    """
    if metric not in ("diff", "ssim", "wssim"):
        raise ValueError("metric must be 'diff', 'ssim' or 'wssim'")
    with Image.open(reference) as ref_im:
        ref = ref_im.convert("RGB")
    if crop:
        ref = apply_relative_crop(ref, crop)
    times, frames = _sampled_frames(path, count, crop=crop)
    return [(t, _score_value(ref, im, metric)) for t, im in zip(times, frames)]


def reference_ssim_scores(path: str, reference: str, count: int = 12,
                          crop: tuple[float, float, float, float] | None = None
                          ) -> list[tuple[float, float]]:
    """(timestamp, SSIM-vs-reference) per sampled frame; 1.0 = identical."""
    return reference_scores(path, reference, count=count, crop=crop, metric="ssim")


def reference_windowed_ssim_scores(path: str, reference: str, count: int = 12,
                                   crop: tuple[float, float, float, float] | None = None
                                   ) -> list[tuple[float, float]]:
    """(timestamp, windowed-SSIM-vs-reference) per sampled frame; 1.0 = identical."""
    return reference_scores(path, reference, count=count, crop=crop, metric="wssim")


def summarize_scores(scores: list[tuple[float, float]], metric: str = "diff",
                     flag_threshold: float = 0.35) -> dict:
    """Summarize per-frame scores into a JSON-ready QC verdict.

    ``scores`` are ``(timestamp, score)`` pairs as returned by
    :func:`reference_scores`. Drift is unified across metrics (for the
    SSIM variants drift is ``1 - score``), so one ``flag_threshold``
    decides pass/fail for every metric. The result carries the per-frame
    rows plus the aggregates a pipeline actually gates on: mean and max
    drift, the worst frame's timestamp, and the flagged timestamps.
    ``passed`` is True only when no frame is flagged.
    """
    if metric not in ("diff", "ssim", "wssim"):
        raise ValueError("metric must be 'diff', 'ssim' or 'wssim'")
    if not 0 < flag_threshold <= 1:
        raise ValueError("flag_threshold must be in (0, 1]")
    if not scores:
        raise ValueError("scores must not be empty")
    frames = []
    for t, value in scores:
        drift = _drift(value, metric)
        frames.append({"time": round(float(t), 3), "score": round(float(value), 6),
                       "drift": round(float(drift), 6),
                       "flagged": drift >= flag_threshold})
    drifts = [f["drift"] for f in frames]
    worst = max(frames, key=lambda f: f["drift"])
    flagged = [f for f in frames if f["flagged"]]
    return {
        "metric": metric,
        "flag_threshold": flag_threshold,
        "count": len(frames),
        "mean_drift": round(sum(drifts) / len(drifts), 6),
        "max_drift": worst["drift"],
        "worst_time": worst["time"],
        "flagged_count": len(flagged),
        "flagged_times": [f["time"] for f in flagged],
        "passed": not flagged,
        "frames": frames,
    }


def qc_report(path: str, reference: str, count: int = 12,
              crop: tuple[float, float, float, float] | None = None,
              metric: str = "diff", flag_threshold: float = 0.35) -> dict:
    """Full QC report for one clip against an approved reference still.

    Combines :func:`probe` metadata with :func:`summarize_scores` over
    :func:`reference_scores`, so a publishing pipeline can store one JSON
    file per take and gate on ``report["passed"]`` instead of parsing
    sheet labels or console text.
    """
    info = probe(path)
    scores = reference_scores(path, reference, count=count, crop=crop,
                              metric=metric)
    report = summarize_scores(scores, metric=metric,
                              flag_threshold=flag_threshold)
    report.update({
        "video": path,
        "reference": reference,
        "duration": round(info.duration, 3),
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "crop": list(crop) if crop else None,
    })
    return report


def temporal_scores(path: str, count: int = 12,
                    crop: tuple[float, float, float, float] | None = None,
                    metric: str = "diff"
                    ) -> list[tuple[float, float | None]]:
    """(timestamp, drift-vs-previous-sampled-frame) for each sampled frame.

    Reference scoring needs an approved still; many takes have none, yet
    their worst defect is temporal: flicker, a one-frame flash, a face or
    background that jumps between frames while each frame alone looks
    plausible. This scores every sampled frame against the *previous*
    sampled frame instead, using the same metrics as
    :func:`reference_scores`, unified to drift (for ``diff`` the score
    itself, for the SSIM variants ``1 - score``). The first frame has no
    predecessor, so its drift is ``None``. A smooth clip stays near 0;
    a hard jump spikes toward 1 at the frame where it happens. Note the
    sampling interval sets the timescale: drift between samples seconds
    apart also includes legitimate motion, so compare takes at the same
    ``count`` and treat the ranking — not an absolute — as the signal.
    """
    if metric not in ("diff", "ssim", "wssim"):
        raise ValueError("metric must be 'diff', 'ssim' or 'wssim'")
    if count < 2:
        raise ValueError("count must be >= 2 for temporal scoring")
    times, frames = _sampled_frames(path, count, crop=crop)
    out: list[tuple[float, float | None]] = [(times[0], None)]
    for t, prev, cur in zip(times[1:], frames, frames[1:]):
        out.append((t, _drift(_score_value(prev, cur, metric), metric)))
    return out


def summarize_temporal(scores: list[tuple[float, float | None]],
                       flag_threshold: float = 0.35) -> dict:
    """Summarize :func:`temporal_scores` into a JSON-ready verdict.

    Frames whose drift from their predecessor is at/above
    ``flag_threshold`` are flagged jumps. ``passed`` is True only when
    no frame is flagged. The first frame (drift ``None``) is counted in
    ``count`` but never flagged and excluded from the drift aggregates.
    """
    if not 0 < flag_threshold <= 1:
        raise ValueError("flag_threshold must be in (0, 1]")
    if len(scores) < 2:
        raise ValueError("scores must contain at least 2 frames")
    frames = []
    for t, drift in scores:
        frames.append({"time": round(float(t), 3),
                       "drift": None if drift is None else round(float(drift), 6),
                       "flagged": drift is not None and drift >= flag_threshold})
    drifts = [f["drift"] for f in frames if f["drift"] is not None]
    worst = max((f for f in frames if f["drift"] is not None),
                key=lambda f: f["drift"])
    flagged = [f for f in frames if f["flagged"]]
    return {
        "flag_threshold": flag_threshold,
        "count": len(frames),
        "mean_drift": round(sum(drifts) / len(drifts), 6),
        "max_drift": worst["drift"],
        "worst_time": worst["time"],
        "flagged_count": len(flagged),
        "flagged_times": [f["time"] for f in flagged],
        "passed": not flagged,
        "frames": frames,
    }


def temporal_report(path: str, count: int = 12,
                    crop: tuple[float, float, float, float] | None = None,
                    metric: str = "diff", flag_threshold: float = 0.35) -> dict:
    """Machine-readable temporal QC report for one clip, no reference needed.

    Combines :func:`probe` metadata with :func:`summarize_temporal` over
    :func:`temporal_scores`, so a pipeline can gate a take on flicker /
    jump defects (``report["passed"]``) before spending a human review
    or a reference comparison on it.
    """
    info = probe(path)
    scores = temporal_scores(path, count=count, crop=crop, metric=metric)
    report = summarize_temporal(scores, flag_threshold=flag_threshold)
    report.update({
        "video": path,
        "metric": metric,
        "duration": round(info.duration, 3),
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "crop": list(crop) if crop else None,
    })
    return report


def reference_sheet(path: str, reference: str, count: int = 12, cols: int = 4,
                    thumb_w: int = 320,
                    crop: tuple[float, float, float, float] | None = None,
                    score: bool = False, flag_threshold: float = 0.35,
                    score_metric: str = "diff"
                    ) -> Image.Image:
    """Locked reference image first, then sampled frames, in one grid.

    Identity/wardrobe drift is easiest to see against the approved still
    rather than frame-to-frame. ``crop`` (relative x,y,w,h) applies the same
    region to the reference and every frame — e.g. a face box — so small
    drift is not lost at thumbnail size.

    With ``score=True`` each frame label also carries its score against the
    reference (as a percentage), and frames whose drift is at or above
    ``flag_threshold`` are prefixed with ``!`` so drift suspects stand out
    when scanning the sheet. ``score_metric`` is ``"diff"`` (mean difference,
    label ``d=``) or ``"ssim"`` (structural similarity, label ``s=``; drift
    is ``1 - ssim`` so the same threshold works for both).
    """
    if cols < 1:
        raise ValueError("cols must be >= 1")
    if thumb_w < 1:
        raise ValueError("thumb_w must be >= 1")
    if not 0 < flag_threshold <= 1:
        raise ValueError("flag_threshold must be in (0, 1]")
    if score_metric not in ("diff", "ssim", "wssim"):
        raise ValueError("score_metric must be 'diff', 'ssim' or 'wssim'")
    with Image.open(reference) as ref_im:
        ref_full = ref_im.convert("RGB")
    if crop:
        ref_full = apply_relative_crop(ref_full, crop)
    times, raw_frames = _sampled_frames(path, count, crop=crop)
    frames: list[Image.Image] = []
    labels = ["reference"]
    ref = ref_full.copy()
    ref.thumbnail((thumb_w, thumb_w * 4))
    frames.append(ref.copy())
    for t, im in zip(times, raw_frames):
        label = f"{t:.2f}s"
        if score:
            label, _value = _score_label(ref_full, im, t, score_metric,
                                         flag_threshold)
        im.thumbnail((thumb_w, thumb_w * 4))
        frames.append(im.copy())
        labels.append(label)
    return _tile(frames, cols, labels)


#: Default face region for portrait/talking-head framing (relative x,y,w,h):
#: centred horizontally, starting near the top, covering roughly the upper
#: two fifths of the frame. It is a starting preset, not a detection result —
#: pass an explicit ``crop`` when the subject is framed differently.
DEFAULT_FACE_CROP = (0.30, 0.02, 0.40, 0.38)


def face_sheet(path: str, count: int = 12, cols: int = 4, thumb_w: int = 480,
               crop: tuple[float, float, float, float] | None = None,
               reference: str | None = None,
               score: bool = False, flag_threshold: float = 0.35,
               score_metric: str = "diff"
               ) -> Image.Image:
    """Zoomed sheet of one face region across the clip, for drift checks.

    A full-frame contact sheet shrinks the face to a postage stamp, so drift
    (different eyes, melting features, a slowly changing face shape) hides.
    This crops the same relative region from every sampled frame and tiles
    the crops at a larger thumbnail width so the face stays readable.

    ``crop`` defaults to :data:`DEFAULT_FACE_CROP`, a preset for centred
    portrait framing. With ``reference`` (an approved still), its crop of the
    same region is tiled first, labelled ``reference``; with ``score=True``
    each frame label also carries its difference score against that
    reference crop and frames at/above ``flag_threshold`` are flagged.
    Scoring requires a reference.
    """
    if cols < 1:
        raise ValueError("cols must be >= 1")
    if thumb_w < 1:
        raise ValueError("thumb_w must be >= 1")
    if not 0 < flag_threshold <= 1:
        raise ValueError("flag_threshold must be in (0, 1]")
    if score and reference is None:
        raise ValueError("score=True requires a reference image")
    if score_metric not in ("diff", "ssim", "wssim"):
        raise ValueError("score_metric must be 'diff', 'ssim' or 'wssim'")
    region = crop if crop is not None else DEFAULT_FACE_CROP
    ref_full = None
    frames: list[Image.Image] = []
    labels: list[str] = []
    if reference is not None:
        with Image.open(reference) as ref_im:
            ref_full = apply_relative_crop(ref_im.convert("RGB"), region)
        ref = ref_full.copy()
        ref.thumbnail((thumb_w, thumb_w * 4))
        frames.append(ref.copy())
        labels.append("reference")
    times, raw_frames = _sampled_frames(path, count, crop=region)
    for t, im in zip(times, raw_frames):
        label = f"{t:.2f}s"
        if score:
            label, _value = _score_label(ref_full, im, t, score_metric,
                                         flag_threshold)
        im.thumbnail((thumb_w, thumb_w * 4))
        frames.append(im.copy())
        labels.append(label)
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
