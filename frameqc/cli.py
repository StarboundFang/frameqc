"""Command line interface: `frameqc sheet|compare|reference|batch|info`."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .core import (DEFAULT_FACE_CROP, batch_sheets, compare_sheet,
                   contact_sheet, face_sheet, parse_crop_spec, probe,
                   qc_report, reference_scores, reference_sheet,
                   temporal_report)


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

    p = sub.add_parser("reference",
                       help="locked reference image + sampled frames in one grid")
    p.add_argument("video")
    p.add_argument("reference", help="approved still to compare against")
    p.add_argument("-n", "--count", type=int, default=12, help="frames to sample")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--thumb-w", type=int, default=320)
    p.add_argument("--crop", metavar="X,Y,W,H",
                   help="relative region applied to reference and frames, "
                        "e.g. 0.25,0.05,0.5,0.5 for a face box")
    p.add_argument("--score", action="store_true",
                   help="label each frame with its difference score vs the "
                        "reference and print the scores")
    p.add_argument("--metric", choices=["diff", "ssim", "wssim"], default="diff",
                   help="scoring metric with --score: diff = mean difference "
                        "(default), ssim = structural similarity, wssim = windowed SSIM (drift = 1-score)")
    p.add_argument("--flag-threshold", type=float, default=0.35,
                   help="drift at/above which a frame is flagged with ! "
                        "(default 0.35)")
    p.add_argument("-o", "--out", default="qc-reference.jpg")

    p = sub.add_parser("faces",
                       help="zoomed sheet of the face region across the clip")
    p.add_argument("video")
    p.add_argument("--reference", help="approved still; its crop of the same "
                                       "region is tiled first")
    p.add_argument("-n", "--count", type=int, default=12, help="frames to sample")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--thumb-w", type=int, default=480,
                   help="crop tile width (default 480: faces stay readable)")
    p.add_argument("--crop", metavar="X,Y,W,H",
                   help="relative face region; default is a preset for "
                        "centred portrait framing (0.30,0.02,0.40,0.38)")
    p.add_argument("--score", action="store_true",
                   help="with --reference: label each frame with its "
                        "difference score vs the reference and print them")
    p.add_argument("--metric", choices=["diff", "ssim", "wssim"], default="diff",
                   help="scoring metric with --score: diff (default), ssim or wssim")
    p.add_argument("--flag-threshold", type=float, default=0.35,
                   help="drift at/above which a frame is flagged with ! "
                        "(default 0.35)")
    p.add_argument("-o", "--out", default="qc-faces.jpg")

    p = sub.add_parser("batch", help="one sheet per clip in a folder + index.html")
    p.add_argument("folder")
    p.add_argument("-n", "--count", type=int, default=12, help="frames per clip")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--thumb-w", type=int, default=320)
    p.add_argument("--recursive", action="store_true", help="include subfolders")
    p.add_argument("-o", "--out", default="qc-batch", help="output folder")

    p = sub.add_parser("report",
                       help="machine-readable JSON QC report vs a reference; "
                            "exit 1 when any frame is flagged")
    p.add_argument("video")
    p.add_argument("reference", help="approved still to compare against")
    p.add_argument("-n", "--count", type=int, default=12, help="frames to sample")
    p.add_argument("--crop", metavar="X,Y,W,H",
                   help="relative region applied to reference and frames")
    p.add_argument("--metric", choices=["diff", "ssim", "wssim"], default="diff")
    p.add_argument("--flag-threshold", type=float, default=0.35,
                   help="drift at/above which a frame is flagged (default 0.35)")
    p.add_argument("-o", "--out", help="write JSON here instead of stdout")

    p = sub.add_parser("temporal",
                       help="JSON flicker/jump report vs the previous sampled "
                            "frame (no reference needed); exit 1 when flagged")
    p.add_argument("video")
    p.add_argument("-n", "--count", type=int, default=12, help="frames to sample")
    p.add_argument("--crop", metavar="X,Y,W,H",
                   help="relative region applied to every frame")
    p.add_argument("--metric", choices=["diff", "ssim", "wssim"], default="diff")
    p.add_argument("--flag-threshold", type=float, default=0.35,
                   help="drift vs previous frame at/above which a frame is "
                        "flagged (default 0.35)")
    p.add_argument("-o", "--out", help="write JSON here instead of stdout")

    p = sub.add_parser("info", help="duration, size, fps")
    p.add_argument("video")

    args = parser.parse_args(argv)
    if args.cmd == "temporal":
        try:
            crop = parse_crop_spec(args.crop) if args.crop else None
            report = temporal_report(args.video, args.count, crop=crop,
                                     metric=args.metric,
                                     flag_threshold=args.flag_threshold)
        except (ValueError, FileNotFoundError) as exc:
            print(f"frameqc: {exc}", file=sys.stderr)
            return 2
        text = json.dumps(report, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
            verdict = "PASS" if report["passed"] else "FAIL"
            print(f"{verdict}: {report['flagged_count']}/{report['count']} "
                  f"frames flagged, max jump {report['max_drift'] * 100:.0f}% "
                  f"at {report['worst_time']:.2f}s -> {args.out}")
        else:
            print(text)
        return 0 if report["passed"] else 1
    if args.cmd == "report":
        try:
            crop = parse_crop_spec(args.crop) if args.crop else None
            report = qc_report(args.video, args.reference, args.count,
                               crop=crop, metric=args.metric,
                               flag_threshold=args.flag_threshold)
        except (ValueError, FileNotFoundError) as exc:
            print(f"frameqc: {exc}", file=sys.stderr)
            return 2
        text = json.dumps(report, indent=2)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
            verdict = "PASS" if report["passed"] else "FAIL"
            print(f"{verdict}: {report['flagged_count']}/{report['count']} "
                  f"frames flagged, max drift {report['max_drift'] * 100:.0f}% "
                  f"at {report['worst_time']:.2f}s -> {args.out}")
        else:
            print(text)
        return 0 if report["passed"] else 1
    if args.cmd == "info":
        info = probe(args.video)
        print(f"{info.path}: {info.width}x{info.height} "
              f"{info.duration:.2f}s {info.fps:.2f}fps")
    elif args.cmd == "sheet":
        contact_sheet(args.video, args.count, args.cols,
                      args.thumb_w).save(args.out, quality=88)
        print(args.out)
    elif args.cmd == "batch":
        try:
            results = batch_sheets(args.folder, args.out, args.count, args.cols,
                                   args.thumb_w, recursive=args.recursive)
        except (NotADirectoryError, ValueError) as exc:
            print(f"frameqc: {exc}", file=sys.stderr)
            return 2
        ok = sum(1 for r in results if r.sheet)
        for r in results:
            if not r.sheet:
                print(f"failed: {r.source}: {r.error}", file=sys.stderr)
        print(f"{ok}/{len(results)} sheets -> {args.out}/index.html")
        return 0 if ok else 1
    elif args.cmd == "reference":
        try:
            crop = parse_crop_spec(args.crop) if args.crop else None
            sheet = reference_sheet(args.video, args.reference, args.count,
                                    args.cols, args.thumb_w, crop=crop,
                                    score=args.score,
                                    flag_threshold=args.flag_threshold,
                                    score_metric=args.metric)
            scores = (reference_scores(args.video, args.reference, args.count,
                                       crop=crop, metric=args.metric)
                      if args.score else [])
        except (ValueError, FileNotFoundError) as exc:
            print(f"frameqc: {exc}", file=sys.stderr)
            return 2
        sheet.save(args.out, quality=88)
        print(args.out)
        for t, value in scores:
            drift = value if args.metric == "diff" else 1.0 - value
            flag = "  <-- flagged" if drift >= args.flag_threshold else ""
            print(f"  {t:.2f}s  {args.metric}={value * 100:.0f}%{flag}")
    elif args.cmd == "faces":
        try:
            crop = parse_crop_spec(args.crop) if args.crop else None
            sheet = face_sheet(args.video, args.count, args.cols, args.thumb_w,
                               crop=crop, reference=args.reference,
                               score=args.score,
                               flag_threshold=args.flag_threshold,
                               score_metric=args.metric)
            scores = (reference_scores(args.video, args.reference, args.count,
                                       crop=crop or DEFAULT_FACE_CROP,
                                       metric=args.metric)
                      if args.score else [])
        except (ValueError, FileNotFoundError) as exc:
            print(f"frameqc: {exc}", file=sys.stderr)
            return 2
        sheet.save(args.out, quality=88)
        print(args.out)
        for t, value in scores:
            drift = value if args.metric == "diff" else 1.0 - value
            flag = "  <-- flagged" if drift >= args.flag_threshold else ""
            print(f"  {t:.2f}s  {args.metric}={value * 100:.0f}%{flag}")
    elif args.cmd == "compare":
        compare_sheet(args.video_a, args.video_b, args.count,
                      args.thumb_w).save(args.out, quality=88)
        print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
