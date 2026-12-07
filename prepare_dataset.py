from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
from tqdm import tqdm

from src.dataset import mot_utils, process
from src.utils.cals import make_even
from src.utils.paths import MOT17_SEQS, VISDRONE_VAL_SEQS, get_data_dir

CONST_QP = [30, 45]
FRAME_PER_CHUNK = 1


def prepare_MOT(
    src_dir: str,
    yuv_dest_dir: str,
    h264_dest_dir: Optional[str] = None,
    dec_dest_dir: Optional[str] = None,
    frames_per_chunk: int = 1,
    seqs: Optional[Sequence[str]] = None,
    qps: Optional[Sequence[int]] = None,
    backend: str = "auto",
    overwrite_h264: bool = False,
) -> None:
    """Convert MOT17 sequences to YUV (and optionally single-frame H.264 per QP)."""
    train_root = os.path.join(src_dir, "train")
    sequences = list(seqs) if seqs is not None else sorted(
        d
        for d in os.listdir(train_root)
        if os.path.isdir(os.path.join(train_root, d)) and not d.endswith("_resized")
    )
    for sequence in tqdm(sequences, desc="prepare_MOT_yuv"):
        sequence_path = os.path.join(train_root, sequence)
        seq_info = mot_utils.parse_seqinfo(sequence_path)
        source_folder = os.path.join(sequence_path, "img1")

        yuv_dest_folder = os.path.join(yuv_dest_dir, sequence)
        os.makedirs(yuv_dest_folder, exist_ok=True)
        process.convert2yuv(source_folder, yuv_dest_folder, frames_per_chunk)

        if h264_dest_dir and qps:
            width = make_even(int(seq_info["imWidth"]))
            height = make_even(int(seq_info["imHeight"]))
            for base_qp in qps:
                h264_dest_folder = os.path.join(h264_dest_dir, sequence, str(base_qp))
                os.makedirs(h264_dest_folder, exist_ok=True)
                process.encode_chunks(
                    yuv_dest_folder,
                    h264_dest_folder,
                    width,
                    height,
                    int(base_qp),
                    int(base_qp),
                    None,
                    backend=backend,
                    overwrite=overwrite_h264,
                )
                if dec_dest_dir:
                    dec_folder = os.path.join(dec_dest_dir, sequence, str(base_qp))
                    process.decode_chunks(h264_dest_folder, dec_folder)


def prepare_VisDrone(
    src_dir: str,
    yuv_dest_dir: str,
    h264_dest_dir: Optional[str] = None,
    dec_dest_dir: Optional[str] = None,
    frames_per_chunk: int = 1,
    seqs: Optional[Sequence[str]] = None,
    qps: Optional[Sequence[int]] = None,
    target_size: tuple = (1920, 1080),
    backend: str = "auto",
    overwrite_h264: bool = False,
) -> None:
    """Resize VisDrone sequences to 1920x1080 and convert to YUV (and optional H.264)."""
    target_seqs = list(seqs) if seqs is not None else list(VISDRONE_VAL_SEQS)
    for seq in tqdm(target_seqs, desc="prepare_VisDrone"):
        orig_dir = os.path.join(src_dir, seq)
        resized_dir = os.path.join(src_dir, f"{seq}_resized")
        if not os.path.isdir(resized_dir) and os.path.isdir(orig_dir):
            os.makedirs(resized_dir, exist_ok=True)
            for fname in sorted(f for f in os.listdir(orig_dir) if f.lower().endswith(".jpg")):
                img = cv2.imread(os.path.join(orig_dir, fname))
                if img is not None:
                    img_rs = cv2.resize(img, target_size)
                    cv2.imwrite(os.path.join(resized_dir, fname), img_rs)

        source_folder = resized_dir if os.path.isdir(resized_dir) else orig_dir
        yuv_dest_folder = os.path.join(yuv_dest_dir, f"{seq}_resized")
        os.makedirs(yuv_dest_folder, exist_ok=True)
        process.convert2yuv(
            source_folder, yuv_dest_folder, frames_per_chunk, num_zeros=7, target_size=target_size
        )

        if h264_dest_dir and qps:
            for base_qp in qps:
                h264_dest_folder = os.path.join(h264_dest_dir, f"{seq}_resized", str(base_qp))
                os.makedirs(h264_dest_folder, exist_ok=True)
                process.encode_chunks(
                    yuv_dest_folder,
                    h264_dest_folder,
                    make_even(target_size[0]),
                    make_even(target_size[1]),
                    int(base_qp),
                    int(base_qp),
                    None,
                    backend=backend,
                    overwrite=overwrite_h264,
                )
                if dec_dest_dir:
                    dec_folder = os.path.join(dec_dest_dir, f"{seq}_resized", str(base_qp))
                    process.decode_chunks(h264_dest_folder, dec_folder)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare MOT17 / VisDrone YUV & H.264 data")
    parser.add_argument("--dataset", choices=["mot17", "visdrone"], default="mot17")
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--frames-per-chunk", type=int, default=1)
    parser.add_argument("--qps", nargs="*", type=int, default=[])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--encoder", type=str, default="auto")
    parser.add_argument("--overwrite-h264", action="store_true")
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    if args.dataset == "mot17":
        seqs = args.seqs or list(MOT17_SEQS)
        yuv_name = "MOT17DetYUV" if args.frames_per_chunk == 1 else f"MOT17YUVCHUNK{args.frames_per_chunk}"
        prepare_MOT(
            src_dir=str(data_root / "MOT17Det"),
            yuv_dest_dir=str(data_root / yuv_name),
            h264_dest_dir=str(data_root / "MOT17DetH264") if args.qps else None,
            frames_per_chunk=args.frames_per_chunk,
            seqs=seqs,
            qps=args.qps,
            backend=args.encoder,
            overwrite_h264=args.overwrite_h264,
        )
    else:
        seqs = args.seqs or list(VISDRONE_VAL_SEQS)
        yuv_name = "VisDroneYUV" if args.frames_per_chunk == 1 else f"VisDroneYUV{args.frames_per_chunk}"
        prepare_VisDrone(
            src_dir=str(data_root / "VisDrone2019-VID-val" / "sequences"),
            yuv_dest_dir=str(data_root / yuv_name),
            h264_dest_dir=str(data_root / "VisDroneH264") if args.qps else None,
            frames_per_chunk=args.frames_per_chunk,
            seqs=seqs,
            qps=args.qps,
            backend=args.encoder,
            overwrite_h264=args.overwrite_h264,
        )


if __name__ == "__main__":
    main()
