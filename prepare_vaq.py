from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from src.dataset.mot_utils import parse_seqinfo
from src.utils import image_ops
from src.utils.paths import MOT17_SEQS, get_data_dir


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode MOT17 YUV frames with libx264/AQ")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--qp", type=int, default=30)
    parser.add_argument("--aq-mode", type=int, default=1)
    parser.add_argument("--aq-crf", type=float, default=None, help="CRF for AQ (defaults to --qp)")
    parser.add_argument("--encoder", type=str, default="auto")
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    mot_root = data_root / "MOT17Det" / "train"
    yuv_root = data_root / "MOT17DetYUV"
    target = data_root / f"MOT17H264VAQ{args.aq_mode}"
    target.mkdir(parents=True, exist_ok=True)

    for dataset in args.seqs:
        path = yuv_root / dataset
        yuv_frames = sorted(str(path / f) for f in os.listdir(path) if f.endswith(".yuv"))
        seq_info = parse_seqinfo(str(mot_root / dataset))
        width, height = int(seq_info["imWidth"]), int(seq_info["imHeight"])
        tgt_root = target / dataset
        tgt_root.mkdir(parents=True, exist_ok=True)
        for i, yuv_frame in tqdm(
            enumerate(yuv_frames), total=len(yuv_frames), desc=f"Converting {dataset}"
        ):
            save_file = str(tgt_root / f"{i + 1:06d}.h264")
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
