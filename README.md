# frameqc

Frame-level QC sheets for AI-generated video.

AI video generators fail in specific frames: a face drifts at 4s, hands melt
at 7s, the camera pushes in when it shouldn't. Scrubbing a timeline to find
those frames is slow. `frameqc` samples frames evenly across a clip and tiles
them into one labelled contact sheet you can judge at a glance — and can put
two takes side by side at matched timestamps so you can see exactly which
take held up.

![Contact sheet demo](docs/demo-sheet.jpg)

Built while running a daily AI-video publishing pipeline, where every clip
gets a frame check before it ships.

## Install

Requires Python 3.9+, Pillow, and `ffmpeg`/`ffprobe` on your PATH.

```bash
pip install frameqc        # once published
# or from source:
git clone <this repo> && cd frameqc && pip install .
```

## Usage

```bash
# Contact sheet: 12 frames, 4 columns
frameqc sheet clip.mp4 -n 12 --cols 4 -o qc.jpg

# Compare two takes side by side at matched relative timestamps
frameqc compare take-a.mp4 take-b.mp4 -n 6 -o compare.jpg

# Reference: locked approved still first, then sampled frames.
# --crop applies the same relative region to both (face box = drift check)
frameqc reference clip.mp4 approved.png -n 12 --cols 4 -o qc-ref.jpg
frameqc reference clip.mp4 approved.png --crop 0.25,0.05,0.5,0.5 -o qc-face.jpg

# --score labels every frame with its difference score vs the reference
# (0% = identical, 100% = inverted) and flags frames at/above the
# threshold with "!" on the sheet and in the printed list.
frameqc reference clip.mp4 approved.png --crop 0.25,0.05,0.5,0.5 \
    --score --flag-threshold 0.35 -o qc-face.jpg
# qc-face.jpg
#   0.30s  diff=12%
#   2.51s  diff=41%  <-- flagged

# Face sheet: the face region only, zoomed, across the whole clip.
# Full-frame sheets shrink the face to a stamp and drift hides; this crops
# the same relative region from every frame and tiles it large. The default
# region is a preset for centred portrait framing; override with --crop.
frameqc faces clip.mp4 -n 12 --cols 4 -o qc-faces.jpg
# With an approved still, its crop of the same region leads the sheet, and
# --score labels each frame with its difference vs that reference crop.
frameqc faces clip.mp4 --reference approved.png --score -o qc-faces.jpg

# Scoring metric: --metric ssim (reference and faces) uses structural
# similarity instead of the mean difference. SSIM punishes structural
# change (edges/shapes moving) more than a uniform brightness shift, so
# the two metrics rank drift differently — run both when a take is
# borderline. Labels read s=NN%; drift is 1-ssim, so --flag-threshold
# means the same thing for both metrics.
frameqc reference clip.mp4 approved.png --score --metric ssim -o qc-ssim.jpg
#   0.30s  ssim=98%
#   2.51s  ssim=41%  <-- flagged (drift 59% >= 35%)

# --metric wssim is windowed SSIM (8x8 grid, mean of per-window SSIM).
# Global SSIM pools the whole frame, so one flipped quadrant drags it to
# ~0 although 3/4 of the frame is identical; the windowed mean tracks the
# share of the frame that held up (that case scores ~75%), so frames rank
# by how much of them drifted. Same drift meaning: 1 - score.
frameqc reference clip.mp4 approved.png --score --metric wssim -o qc-wssim.jpg

# Temporal: no reference needed — each sampled frame is scored against
# the previous sampled frame, so flicker, one-frame flashes and hard
# jumps spike at the frame where they happen. Same JSON shape and exit
# codes as `report` (0 pass / 1 flagged / 2 bad input).
frameqc temporal clip.mp4 --metric diff -o qc-temporal.json
# FAIL: 1/12 frames flagged, max jump 97% at 5.03s -> qc-temporal.json

# Report: machine-readable JSON verdict vs the reference. A pipeline can
# gate on "passed" instead of eyeballing sheets; exit code is 0 on pass,
# 1 when any frame is flagged, 2 on bad input.
frameqc report clip.mp4 approved.png --metric wssim -o qc-report.json
# FAIL: 3/12 frames flagged, max drift 58% at 4.02s -> qc-report.json
# {"passed": false, "mean_drift": 0.21, "max_drift": 0.58,
#  "worst_time": 4.02, "flagged_times": [2.51, 4.02, 6.20], "frames": [...]}

# Batch: one sheet per clip in a folder, plus index.html to scan them all
frameqc batch ./takes -n 12 --cols 4 -o qc-batch
frameqc batch ./takes --recursive -o qc-batch   # include subfolders

# Quick probe
frameqc info clip.mp4
# clip.mp4: 1080x1920 10.04s 24.00fps
```

Each frame is labelled with its timestamp, so when you spot a bad frame you
know exactly where in the clip it lives.

## Python API

```python
from frameqc.core import (batch_sheets, contact_sheet, compare_sheet,
                          face_sheet, image_ssim, image_windowed_ssim, probe,
                          qc_report, reference_scores, reference_sheet,
                          reference_ssim_scores, reference_windowed_ssim_scores,
                          summarize_scores, summarize_temporal,
                          temporal_report, temporal_scores)

probe("clip.mp4")                       # VideoInfo(duration, width, height, fps)
contact_sheet("clip.mp4", count=12).save("qc.jpg")
compare_sheet("a.mp4", "b.mp4").save("compare.jpg")
batch_sheets("./takes", "qc-batch", recursive=True)  # sheets + index.html
reference_sheet("clip.mp4", "approved.png", crop=(0.25, 0.05, 0.5, 0.5)).save("qc-face.jpg")
reference_scores("clip.mp4", "approved.png", crop=(0.25, 0.05, 0.5, 0.5))
# [(0.30, 0.12), (2.51, 0.41), ...]  # (timestamp, difference 0..1)
reference_ssim_scores("clip.mp4", "approved.png", crop=(0.25, 0.05, 0.5, 0.5))
# [(0.30, 0.98), (2.51, 0.41), ...]  # (timestamp, SSIM 0..1; 1 = identical)
reference_windowed_ssim_scores("clip.mp4", "approved.png")
# [(0.30, 0.98), ...]  # windowed SSIM 0..1: share-of-frame-weighted similarity
face_sheet("clip.mp4", reference="approved.png", score=True,
           score_metric="ssim").save("qc-faces.jpg")
report = qc_report("clip.mp4", "approved.png", metric="wssim")
report["passed"]        # False when any frame drifts >= the threshold
report["flagged_times"] # [2.51, 4.02, ...]  # where to look first
temporal_scores("clip.mp4", count=12)
# [(0.30, None), (2.51, 0.04), (5.03, 0.97), ...]  # drift vs previous frame
treport = temporal_report("clip.mp4")
treport["flagged_times"] # [5.03]  # the jump, no reference still needed
```

## How it works

- Frame extraction shells out to `ffmpeg` (accurate seek, one still per
  timestamp); Pillow only tiles the stills. No video decoding in Python.
- Timestamps are evenly spaced and inset from both ends, so you don't get
  black first/last frames.
- `compare` matches by relative position, so takes of slightly different
  lengths still line up.

## Roadmap

- Automatic face detection to place the crop box, instead of the current
  preset / manual relative region.
- A perceptual / identity metric: both SSIM variants are structural
  statistics on a downscaled grid, which rank drift but do not judge
  identity.

## License

MIT
