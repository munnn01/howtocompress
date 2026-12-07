from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from src.utils.image_ops import build_libx264_rc_args
from src.utils.paths import VISDRONE_VAL_SEQS, get_data_dir, get_system_ffmpeg


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pack VisDrone VAQ frames into MP4 chunks")
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--qp", type=int, default=30)
    parser.add_argument("--aq-mode", type=int, default=1)
    parser.add_argument("--aq-crf", type=float, default=None, help="CRF for AQ (defaults to --qp)")
    parser.add_argument("--frames", type=int, default=25)
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    src_root = data_root / f"VisDroneH264VAQ{args.aq_mode}"
    dest = data_root / "VisDrone-VAQ-MP4"
    dest.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = get_system_ffmpeg()
    rc_args = build_libx264_rc_args(qp=args.qp, aq_mode=args.aq_mode, crf=args.aq_crf)

    for dataset in args.seqs:
        dataset_resized = f"{dataset}_resized"
        src_path = src_root / dataset_resized
        if not src_path.is_dir():
            continue
        out_dir = dest / dataset_resized
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in os.listdir(src_path) if f.endswith(".h264"))
        num_chunks = math.ceil(len(files) / args.frames)
        for i in tqdm(range(num_chunks), desc=f"Converting {dataset_resized}"):
            start_frame = i * args.frames + 1
            num_frames = min(args.frames, len(files) - i * args.frames)
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-start_number",
                    str(start_frame),
                    "-framerate",
                    str(args.frames),
                    "-i",
                    str(src_path / "%07d.h264"),
                    "-vframes",
                    str(num_frames),
                    "-c:v",
                    "libx264",
                    *rc_args,
                    "-pix_fmt",
                    "yuv420p",
                    str(out_dir / f"{i + 1:06d}.mp4"),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )


if __name__ == "__main__":
    main()
