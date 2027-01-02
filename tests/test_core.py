import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from frameqc.core import contact_sheet, probe, sample_times


def test_sample_times_even_and_inset():
    times = sample_times(10.0, 5)
    assert len(times) == 5
    assert 0 < times[0] < times[-1] < 10.0
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert max(gaps) - min(gaps) < 1e-9


def test_sample_times_single():
    assert sample_times(8.0, 1) == [4.0]


def _make_clip(path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=2:size=160x284:rate=24",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", path],
        check=True,
    )


def test_probe_and_sheet(tmp_path):
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)
    info = probe(clip)
    assert (info.width, info.height) == (160, 284)
    assert abs(info.duration - 2.0) < 0.2
    sheet = contact_sheet(clip, count=6, cols=3, thumb_w=160)
    assert sheet.width == 3 * 160
    assert sheet.height > 284  # two rows plus labels


def test_batch_sheets_and_index(tmp_path):
    from frameqc.core import batch_sheets, find_videos
    src = tmp_path / "clips"; (src / "sub").mkdir(parents=True)
    _make_clip(str(src / "a.mp4")); _make_clip(str(src / "sub" / "a.mp4"))
    (src / "notes.txt").write_text("not a video")
    (src / "broken.mp4").write_bytes(b"not really mp4")
    assert len(find_videos(str(src))) == 2          # a.mp4 + broken, txt ignored
    out = tmp_path / "out"
    results = batch_sheets(str(src), str(out), count=4, cols=2, thumb_w=80,
                           recursive=True)
    sheets = sorted(r.sheet for r in results if r.sheet)
    assert sheets == ["a.jpg", "sub__a.jpg"]         # no collision in recursion
    failed = [r for r in results if not r.sheet]
    assert len(failed) == 1 and failed[0].source == "broken.mp4" and failed[0].error
    index = (out / "index.html").read_text(encoding="utf-8")
    assert "sub__a.jpg" in index and "broken.mp4" in index


def test_batch_empty_folder_raises(tmp_path):
    import pytest
    from frameqc.core import batch_sheets
    with pytest.raises(ValueError):
        batch_sheets(str(tmp_path), str(tmp_path / "out"))


def test_parse_crop_spec():
    import pytest
    from frameqc.core import parse_crop_spec
    assert parse_crop_spec("0.25,0.1,0.5,0.5") == (0.25, 0.1, 0.5, 0.5)
    for bad in ("0.5,0.5,0.6,0.4", "1,2,3", "a,b,c,d", "0,0,0,1"):
        with pytest.raises(ValueError):
            parse_crop_spec(bad)


def test_image_difference_bounds():
    from PIL import Image
    from frameqc.core import image_difference
    black = Image.new("RGB", (32, 32), "black")
    white = Image.new("RGB", (32, 32), "white")
    assert image_difference(black, black) == 0.0
    assert image_difference(black, white) == 1.0
    grey = Image.new("RGB", (32, 32), (128, 128, 128))
    assert 0.4 < image_difference(black, grey) < 0.6


def test_reference_scores_and_scored_sheet(tmp_path):
    from PIL import Image
    from frameqc.core import reference_scores, reference_sheet
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)
    ref_path = str(tmp_path / "ref.png")
    Image.new("RGB", (200, 200), "red").save(ref_path)
    scores = reference_scores(clip, ref_path, count=4)
    assert len(scores) == 4
    assert all(0.0 <= s <= 1.0 for _t, s in scores)
    assert [t for t, _s in scores] == sorted(t for t, _s in scores)
    # Scored sheet keeps the same geometry as an unscored one.
    plain = reference_sheet(clip, ref_path, count=4, cols=3, thumb_w=80)
    scored = reference_sheet(clip, ref_path, count=4, cols=3, thumb_w=80,
                             score=True, flag_threshold=0.99)
    assert scored.size == plain.size
    import pytest
    with pytest.raises(ValueError):
        reference_sheet(clip, ref_path, flag_threshold=0)


def test_face_sheet_default_crop_and_reference(tmp_path):
    import pytest
    from PIL import Image
    from frameqc.core import DEFAULT_FACE_CROP, face_sheet
    # The preset must be a valid in-frame box.
    x, y, w, h = DEFAULT_FACE_CROP
    assert 0 <= x < 1 and 0 <= y < 1 and x + w <= 1 and y + h <= 1
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)  # 160x284 -> face crop is 64x108 px
    sheet = face_sheet(clip, count=6, cols=3, thumb_w=64)
    # 6 tiles of the cropped region, not full frames: tile width is the
    # crop width (64), and rows are shorter than a full-frame sheet's.
    assert sheet.width == 3 * 64
    assert sheet.height < 284
    # With a reference, its crop is tiled first (red still, top-left).
    ref_path = str(tmp_path / "ref.png")
    Image.new("RGB", (200, 200), "red").save(ref_path)
    with_ref = face_sheet(clip, count=6, cols=4, thumb_w=64,
                          reference=ref_path)
    assert with_ref.width == 4 * 64          # 1 reference + 6 frames, 2 rows
    assert with_ref.getpixel((32, 20))[0] > 200
    # Scored geometry matches unscored; scoring without a reference fails.
    scored = face_sheet(clip, count=6, cols=4, thumb_w=64,
                        reference=ref_path, score=True, flag_threshold=0.99)
    assert scored.size == with_ref.size
    with pytest.raises(ValueError):
        face_sheet(clip, score=True)
    with pytest.raises(ValueError):
        face_sheet(clip, flag_threshold=0)


def test_image_ssim_bounds_and_structure():
    from PIL import Image, ImageDraw
    from frameqc.core import image_ssim
    black = Image.new("RGB", (32, 32), "black")
    white = Image.new("RGB", (32, 32), "white")
    assert image_ssim(black, black) == 1.0
    assert image_ssim(black, white) < 0.05
    # A uniform brightness shift keeps structure: SSIM stays well above
    # the black-vs-white floor even though the mean difference is large.
    grey = Image.new("RGB", (32, 32), (128, 128, 128))
    assert image_ssim(black, grey) > image_ssim(black, white)
    # Same mean, different structure (half/half vs uniform) scores low.
    half = Image.new("RGB", (32, 32), "black")
    ImageDraw.Draw(half).rectangle([16, 0, 31, 31], fill="white")
    assert image_ssim(half, grey) < 0.5


def test_reference_ssim_scores_and_sheet(tmp_path):
    import pytest
    from PIL import Image
    from frameqc.core import reference_scores, reference_sheet, reference_ssim_scores
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)
    ref_path = str(tmp_path / "ref.png")
    Image.new("RGB", (200, 200), "red").save(ref_path)
    scores = reference_ssim_scores(clip, ref_path, count=4)
    assert len(scores) == 4
    assert all(0.0 <= s <= 1.0 for _t, s in scores)
    assert scores == reference_scores(clip, ref_path, count=4, metric="ssim")
    with pytest.raises(ValueError):
        reference_scores(clip, ref_path, metric="nope")
    plain = reference_sheet(clip, ref_path, count=4, cols=3, thumb_w=80)
    scored = reference_sheet(clip, ref_path, count=4, cols=3, thumb_w=80,
                             score=True, score_metric="ssim",
                             flag_threshold=0.99)
    assert scored.size == plain.size
    with pytest.raises(ValueError):
        reference_sheet(clip, ref_path, score_metric="nope")


def test_reference_sheet_with_crop(tmp_path):
    from PIL import Image
    from frameqc.core import apply_relative_crop, reference_sheet
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)  # 160x284
    ref_path = str(tmp_path / "ref.png")
    Image.new("RGB", (200, 200), "red").save(ref_path)
    # Same relative box from different sizes.
    assert apply_relative_crop(Image.new("RGB", (200, 100)),
                               (0.25, 0.1, 0.5, 0.5)).size == (100, 50)
    sheet = reference_sheet(clip, ref_path, count=6, cols=4, thumb_w=80,
                            crop=(0.25, 0.1, 0.5, 0.5))
    # 1 reference + 6 frames = 7 tiles -> 2 rows of 4.
    assert sheet.width == 4 * 80
    assert sheet.height > 80
    # Reference tile (top-left) is the red still, not a video frame.
    assert sheet.getpixel((40, 20))[0] > 200


def test_image_windowed_ssim_bounds_and_locality():
    import pytest
    from PIL import Image, ImageDraw
    from frameqc.core import image_ssim, image_windowed_ssim
    black = Image.new("RGB", (64, 64), "black")
    white = Image.new("RGB", (64, 64), "white")
    assert image_windowed_ssim(black, black) == 1.0
    assert image_windowed_ssim(black, white) < 0.05
    # windows=1 reproduces the global statistic.
    grey = Image.new("RGB", (64, 64), (128, 128, 128))
    assert image_windowed_ssim(black, grey, windows=1) == image_ssim(black, grey)
    # The global statistic over-reacts to a local change: one flipped
    # quadrant drags it to ~0 although 3/4 of the frame is identical.
    # The windowed mean tracks the share that held up (~0.75 here).
    quadrant = black.copy()
    ImageDraw.Draw(quadrant).rectangle([0, 0, 31, 31], fill="white")
    assert image_ssim(black, quadrant) < 0.05
    assert 0.70 < image_windowed_ssim(black, quadrant) < 0.80
    # Changing more of the frame lowers the score monotonically.
    half = black.copy()
    ImageDraw.Draw(half).rectangle([0, 0, 63, 31], fill="white")
    assert image_windowed_ssim(black, half) < image_windowed_ssim(black, quadrant)
    for bad in (0, 3, 65):
        with pytest.raises(ValueError):
            image_windowed_ssim(black, white, windows=bad)


def test_reference_windowed_ssim_scores_and_sheet(tmp_path):
    import pytest
    from PIL import Image
    from frameqc.core import (reference_scores, reference_sheet,
                              reference_windowed_ssim_scores)
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)
    ref_path = str(tmp_path / "ref.png")
    Image.new("RGB", (200, 200), "red").save(ref_path)
    scores = reference_windowed_ssim_scores(clip, ref_path, count=4)
    assert len(scores) == 4
    assert all(0.0 <= s <= 1.0 for _t, s in scores)
    assert scores == reference_scores(clip, ref_path, count=4, metric="wssim")
    plain = reference_sheet(clip, ref_path, count=4, cols=3, thumb_w=80)
    scored = reference_sheet(clip, ref_path, count=4, cols=3, thumb_w=80,
                             score=True, score_metric="wssim",
                             flag_threshold=0.99)
    assert scored.size == plain.size
    with pytest.raises(ValueError):
        reference_sheet(clip, ref_path, score_metric="nope")


def test_summarize_scores_unifies_metrics():
    import pytest
    from frameqc.core import summarize_scores
    # diff: score IS drift. Two of three frames at/above 0.35.
    rep = summarize_scores([(0.3, 0.10), (1.0, 0.40), (2.0, 0.90)],
                           metric="diff", flag_threshold=0.35)
    assert rep["count"] == 3 and rep["passed"] is False
    assert rep["flagged_times"] == [1.0, 2.0]
    assert rep["max_drift"] == 0.90 and rep["worst_time"] == 2.0
    assert abs(rep["mean_drift"] - (0.10 + 0.40 + 0.90) / 3) < 1e-6
    # ssim: drift = 1 - score, so a high score is a PASS.
    rep2 = summarize_scores([(0.3, 0.98), (1.0, 0.97)], metric="ssim",
                            flag_threshold=0.35)
    assert rep2["passed"] is True and rep2["flagged_count"] == 0
    assert rep2["max_drift"] == 0.03
    with pytest.raises(ValueError):
        summarize_scores([], metric="diff")
    with pytest.raises(ValueError):
        summarize_scores([(0.0, 0.1)], metric="nope")
    with pytest.raises(ValueError):
        summarize_scores([(0.0, 0.1)], flag_threshold=0)


def test_qc_report_and_cli_json(tmp_path):
    import json
    from PIL import Image
    from frameqc.cli import main
    from frameqc.core import qc_report
    clip = str(tmp_path / "clip.mp4")
    _make_clip(clip)
    ref_path = str(tmp_path / "ref.png")
    Image.new("RGB", (200, 200), "red").save(ref_path)
    report = qc_report(clip, ref_path, count=4)
    assert report["width"] == 160 and report["height"] == 284
    assert report["count"] == 4 and len(report["frames"]) == 4
    assert set(report) >= {"passed", "mean_drift", "max_drift", "worst_time",
                           "flagged_times", "duration", "fps", "crop"}
    # CLI writes parseable JSON and its exit code follows the verdict:
    # threshold 1.0 can only flag a fully inverted frame, so this passes.
    out = tmp_path / "report.json"
    assert main(["report", clip, ref_path, "-n", "4",
                 "--flag-threshold", "1.0", "-o", str(out)]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["passed"] is True and saved["count"] == 4
    # A near-zero threshold flags everything -> exit 1.
    assert main(["report", clip, ref_path, "-n", "4",
                 "--flag-threshold", "0.01", "-o", str(out)]) == 1


def test_summarize_temporal_pure():
    import pytest
    from frameqc.core import summarize_temporal
    rep = summarize_temporal([(0.3, None), (1.0, 0.05), (2.0, 0.80)],
                             flag_threshold=0.35)
    assert rep["count"] == 3 and rep["passed"] is False
    assert rep["flagged_times"] == [2.0]
    assert rep["max_drift"] == 0.80 and rep["worst_time"] == 2.0
    assert abs(rep["mean_drift"] - (0.05 + 0.80) / 2) < 1e-6
    assert rep["frames"][0]["drift"] is None and rep["frames"][0]["flagged"] is False
    with pytest.raises(ValueError):
        summarize_temporal([(0.0, None)])
    with pytest.raises(ValueError):
        summarize_temporal([(0.0, None), (1.0, 0.1)], flag_threshold=0)


def _make_spliced_clip(path):
    # 1s solid black, then 1s solid white: exactly one hard jump.
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:size=64x64:duration=1:rate=10",
         "-f", "lavfi", "-i", "color=c=white:size=64x64:duration=1:rate=10",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[out]",
         "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", path],
        check=True,
    )


def test_temporal_scores_detect_splice(tmp_path):
    import pytest
    from frameqc.core import temporal_scores
    clip = str(tmp_path / "splice.mp4")
    _make_spliced_clip(clip)
    scores = temporal_scores(clip, count=8)
    assert len(scores) == 8 and scores[0][1] is None
    drifts = [d for _t, d in scores[1:]]
    assert max(drifts) > 0.9            # the black->white jump
    assert sum(1 for d in drifts if d > 0.5) == 1  # exactly one jump
    # SSIM variant unifies to the same drift meaning.
    ssim_scores = temporal_scores(clip, count=8, metric="ssim")
    assert max(d for _t, d in ssim_scores[1:]) > 0.9
    with pytest.raises(ValueError):
        temporal_scores(clip, count=1)
    with pytest.raises(ValueError):
        temporal_scores(clip, metric="nope")


def test_temporal_report_and_cli(tmp_path):
    import json
    from frameqc.cli import main
    from frameqc.core import temporal_report
    clip = str(tmp_path / "splice.mp4")
    _make_spliced_clip(clip)
    report = temporal_report(clip, count=8, flag_threshold=0.35)
    assert report["passed"] is False and report["flagged_count"] == 1
    assert report["width"] == 64 and "reference" not in report
    out = tmp_path / "temporal.json"
    assert main(["temporal", clip, "-n", "8", "-o", str(out)]) == 1
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["flagged_count"] == 1 and saved["count"] == 8
    # Threshold 1.0 still flags a fully inverted jump (drift >= threshold,
    # same semantics as summarize_scores); a bad count exits 2.
    assert main(["temporal", clip, "-n", "8", "--flag-threshold", "1.0",
                 "-o", str(out)]) == 1
    assert main(["temporal", clip, "-n", "1", "-o", str(out)]) == 2
    # A smooth clip passes at the default threshold.
    smooth = str(tmp_path / "smooth.mp4")
    _make_clip(smooth)
    assert temporal_report(smooth, count=6, flag_threshold=0.99)["passed"] is True
