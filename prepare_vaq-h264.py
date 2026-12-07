from __future__ import annotations

import argparse
import math
import os
import subprocess
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from src.utils.image_ops import build_libx264_rc_args
from src.utils.paths import MOT17_SEQS, get_data_dir, get_system_ffmpeg


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode MOT17 chunks via libx264")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--qp", type=int, default=30)
    parser.add_argument("--aq-mode", type=int, default=0)
    parser.add_argument("--aq-crf", type=float, default=None, help="CRF for AQ (defaults to --qp)")
    parser.add_argument("--frames", type=int, default=25)
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    mot_root = data_root / "MOT17Det" / "train"
    dest = data_root / "MOT17-VAQ-H264"
    ffmpeg_bin = get_system_ffmpeg()
    rc_args = build_libx264_rc_args(
        qp=args.qp,
        aq_mode=args.aq_mode,
        crf=args.aq_crf,
        ipratio=1.0 if args.aq_mode == 0 else None,
        pbratio=1.0 if args.aq_mode == 0 else None,
    )

    for dataset in args.seqs:
        out_dir = dest / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        src_path = mot_root / dataset / "img1"
        num = len([f for f in os.listdir(src_path) if f.lower().endswith(".jpg")])
        num_chunks = math.ceil(num / args.frames)

        for i in tqdm(range(num_chunks), desc=f"vaq-h264 {dataset}"):
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-framerate",
                    str(args.frames),
                    "-start_number",
                    str(i * args.frames + 1),
                    "-i",
                    str(src_path / "%06d.jpg"),
                    "-vframes",
                    str(args.frames),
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
