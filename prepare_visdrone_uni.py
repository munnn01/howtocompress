from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
from tqdm import tqdm

from src.utils.image_ops import build_libx264_rc_args
from src.utils.paths import VISDRONE_VAL_SEQS, get_data_dir, get_scratch_dir, get_system_ffmpeg


def prepare_visdrone_chunks(
    seqs: Sequence[str] = VISDRONE_VAL_SEQS,
    data_root: Optional[Path] = None,
    frames_per_chunk: int = 25,
    qp25: int = 25,
    qp30: int = 30,
    aq_mode: int = 1,
    aq_crf: Optional[float] = None,
    target_size: tuple = (1920, 1080),
    overwrite_uni: bool = False,
    overwrite_aq: bool = False,
) -> tuple[Path, Path]:
    """Resize VisDrone sequences to 1920x1080 and encode QP25, QP30 Uniform, and Codec AQ chunks.

    Uniform QP uses flat CQP (``-qp <qp> -x264-params aq-mode=0:ipratio=1.0:pbratio=1.0``);
    Codec AQ (``aq_mode > 0``) uses ``-crf <aq_crf or qp30> -x264-params aq-mode=<aq_mode>``.
    """
    root_dir = Path(data_root) if data_root else get_data_dir()
    src_root = root_dir / "VisDrone2019-VID-val" / "sequences"
    dest_qp25 = root_dir / "VisDrone-UNI25-MP4"
    dest_qp30 = root_dir / "VisDrone-UNI30-MP4"
    dest_qp25.mkdir(parents=True, exist_ok=True)
    dest_qp30.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = get_system_ffmpeg()

    for dataset in seqs:
        dataset_resized = f"{dataset}_resized"
        orig_path = src_root / dataset
        src_path = src_root / dataset_resized
        if not src_path.is_dir() and orig_path.is_dir():
            src_path.mkdir(parents=True, exist_ok=True)
            for fname in sorted(f for f in os.listdir(orig_path) if f.lower().endswith(".jpg")):
                img = cv2.imread(str(orig_path / fname))
                if img is not None:
                    cv2.imwrite(str(src_path / fname), cv2.resize(img, target_size))

        if not src_path.is_dir():
            print(f"[prepare_visdrone_uni] missing sequence dir: {src_path}, skipping")
            continue

        (dest_qp25 / dataset_resized).mkdir(parents=True, exist_ok=True)
        (dest_qp30 / dataset_resized).mkdir(parents=True, exist_ok=True)

        files = sorted(f for f in os.listdir(src_path) if f.lower().endswith(".jpg"))
        num_frames = len(files)
        num_chunks = math.ceil(num_frames / frames_per_chunk)

        for i in tqdm(range(num_chunks), desc=f"VisDrone UNI/AQ {dataset}"):
            chunk_files = files[i * frames_per_chunk : (i + 1) * frames_per_chunk]
            if not chunk_files:
                continue
            out25 = dest_qp25 / dataset_resized / f"uni-{(i + 1):02d}.mp4"
            out30 = dest_qp30 / dataset_resized / f"uni-{(i + 1):02d}.mp4"
            outaq = dest_qp30 / dataset_resized / f"aq-{aq_mode}-{(i + 1):02d}.mp4"
            need25 = not (out25.exists() and out25.stat().st_size > 0)
            need30 = overwrite_uni or not (out30.exists() and out30.stat().st_size > 0)
            needaq = overwrite_aq or not (outaq.exists() and outaq.stat().st_size > 0)
            if not (need25 or need30 or needaq):
                continue

            with tempfile.TemporaryDirectory(dir=get_scratch_dir()) as tmpdirname:
                for j, fname in enumerate(chunk_files):
                    shutil.copyfile(src_path / fname, Path(tmpdirname) / f"{j:06d}.jpg")

                for need, rc_args, out_path in (
                    (need25, build_libx264_rc_args(qp=qp25, aq_mode=0, ipratio=1.0, pbratio=1.0), out25),
                    (need30, build_libx264_rc_args(qp=qp30, aq_mode=0, ipratio=1.0, pbratio=1.0), out30),
                    (needaq, build_libx264_rc_args(qp=qp30, aq_mode=aq_mode, crf=aq_crf), outaq),
                ):
                    if not need:
                        continue
                    subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-framerate",
                            str(frames_per_chunk),
                            "-start_number",
                            "0",
                            "-i",
                            f"{tmpdirname}/%06d.jpg",
                            "-vframes",
                            str(len(chunk_files)),
                            "-c:v",
                            "libx264",
                            *rc_args,
                            "-pix_fmt",
                            "yuv420p",
                            "-threads",
                            "1",
                            str(out_path),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        check=True,
                    )
    return dest_qp25, dest_qp30


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode VisDrone Uniform QP & Codec AQ chunks")
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--frames-per-chunk", type=int, default=25)
    parser.add_argument("--aq-mode", type=int, default=1)
    parser.add_argument("--aq-crf", type=float, default=None, help="CRF for AQ (defaults to 30)")
    parser.add_argument("--overwrite-uni", action="store_true")
    parser.add_argument("--overwrite-aq", action="store_true")
    args = parser.parse_args(argv)

    prepare_visdrone_chunks(
        seqs=args.seqs,
        data_root=Path(args.data_dir) if args.data_dir else None,
        frames_per_chunk=args.frames_per_chunk,
        aq_mode=args.aq_mode,
        aq_crf=args.aq_crf,
        overwrite_uni=args.overwrite_uni,
        overwrite_aq=args.overwrite_aq,
    )


if __name__ == "__main__":
    main()
