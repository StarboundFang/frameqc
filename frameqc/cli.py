"""Command line interface: `frameqc sheet|compare|info`."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .core import compare_sheet, contact_sheet, probe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="frameqc",
        description="Frame-level QC sheets for AI-generated video: "
                    "sample frames, tile them, compare two takes.",
    )
    parser.add_argument("--version", action="version",
                        version=f"frameqc {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sheet", help="contact sheet of one video")
    p.add_argument("video")
    p.add_argument("-n", "--count", type=int, default=12, help="frames to sample")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--thumb-w", type=int, default=320)
    p.add_argument("-o", "--out", default="qc-sheet.jpg")

    p = sub.add_parser("compare", help="two takes side by side")
    p.add_argument("video_a")
    p.add_argument("video_b")
    p.add_argument("-n", "--count", type=int, default=6)
    p.add_argument("--thumb-w", type=int, default=320)
    p.add_argument("-o", "--out", default="qc-compare.jpg")

    p = sub.add_parser("info", help="duration, size, fps")
    p.add_argument("video")

    args = parser.parse_args(argv)
    if args.cmd == "info":
        info = probe(args.video)
        print(f"{info.path}: {info.width}x{info.height} "
              f"{info.duration:.2f}s {info.fps:.2f}fps")
    elif args.cmd == "sheet":
        contact_sheet(args.video, args.count, args.cols,
                      args.thumb_w).save(args.out, quality=88)
        print(args.out)
    elif args.cmd == "compare":
        compare_sheet(args.video_a, args.video_b, args.count,
                      args.thumb_w).save(args.out, quality=88)
        print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
