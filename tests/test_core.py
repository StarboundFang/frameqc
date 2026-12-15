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
