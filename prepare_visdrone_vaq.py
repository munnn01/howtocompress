from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from src.utils import image_ops
from src.utils.paths import VISDRONE_VAL_SEQS, get_data_dir


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode VisDrone YUV frames with libx264/AQ")
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--qp", type=int, default=30)
    parser.add_argument("--aq-mode", type=int, default=1)
    parser.add_argument("--aq-crf", type=float, default=None, help="CRF for AQ (defaults to --qp)")
    parser.add_argument("--encoder", type=str, default="auto")
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    yuv_root = data_root / "VisDroneYUV"
    target = data_root / f"VisDroneH264VAQ{args.aq_mode}"
    target.mkdir(parents=True, exist_ok=True)
    width, height = 1920, 1080

    for dataset in args.seqs:
        path = yuv_root / f"{dataset}_resized"
        if not path.is_dir():
            continue
        yuv_frames = sorted(str(path / f) for f in os.listdir(path) if f.endswith(".yuv"))
        tgt_root = target / f"{dataset}_resized"
        tgt_root.mkdir(parents=True, exist_ok=True)
        for i, yuv_frame in tqdm(
            enumerate(yuv_frames), total=len(yuv_frames), desc=f"Converting {dataset}"
        ):
            save_file = str(tgt_root / f"{i + 1:07d}.h264")
            image_ops.yuv2h264(
                yuv_frame,
                save_file,
                (height, width),
                args.qp,
                45,
                args.aq_mode,
                backend=args.encoder,
                aq_crf=args.aq_crf,
            )


if __name__ == "__main__":
    main()
