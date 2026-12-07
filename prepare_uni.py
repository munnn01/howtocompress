from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

from tqdm import tqdm

from src.utils.image_ops import build_libx264_rc_args
from src.utils.paths import MOT17_SEQS, get_data_dir, get_scratch_dir, get_system_ffmpeg


def prepare_uniform_and_aq_chunks(
    seqs: Sequence[str] = MOT17_SEQS,
    data_root: Optional[Path] = None,
    qp: int = 30,
    aq_mode: int = 1,
    aq_crf: Optional[float] = None,
    frames_per_chunk: int = 25,
    dest_dirname: Optional[str] = None,
    encode_aq: bool = True,
    overwrite_uni: bool = False,
    overwrite_aq: bool = False,
) -> Path:
    """Encode MOT17 sequences into 25-frame MP4 chunks with Uniform QP (aq-mode=0) & Codec AQ.

    Uniform QP uses flat CQP (``-qp <qp> -x264-params aq-mode=0:ipratio=1.0:pbratio=1.0``)
    matching ``myh264`` mode 20 and Paper Table 3. Codec AQ (``aq_mode > 0``) uses CRF
    (``-crf <aq_crf or qp> -x264-params aq-mode=<aq_mode>``) because libx264 disables AQ under CQP.
    """
    root_dir = Path(data_root) if data_root else get_data_dir()
    dest_base = root_dir / (dest_dirname or f"UNI{qp}CHUNK")
    ffmpeg_bin = get_system_ffmpeg()
    uni_rc_args = build_libx264_rc_args(qp=qp, aq_mode=0, ipratio=1.0, pbratio=1.0)
    aq_rc_args = build_libx264_rc_args(qp=qp, aq_mode=aq_mode, crf=aq_crf)

    for seq in seqs:
        dest = dest_base / seq
        src = root_dir / "MOT17Det" / "train" / seq / "img1"
        jpgs = sorted(f for f in os.listdir(src) if f.lower().endswith(".jpg"))
        num_frames = len(jpgs)
        dest.mkdir(parents=True, exist_ok=True)
        num_chunks = math.ceil(num_frames / frames_per_chunk)

        for i in tqdm(range(num_chunks), desc=f"UNI/AQ qp={qp} {seq}"):
            start_idx = i * frames_per_chunk
            chunk_jpgs = jpgs[start_idx : start_idx + frames_per_chunk]
            if not chunk_jpgs:
                continue
            uni_out = dest / f"uni-{(i + 1):02d}.mp4"
            aq_out = dest / f"aq-{aq_mode}-{(i + 1):02d}.mp4"
            need_uni = overwrite_uni or not (uni_out.exists() and uni_out.stat().st_size > 0)
            need_aq = encode_aq and (
                overwrite_aq or not (aq_out.exists() and aq_out.stat().st_size > 0)
            )
            if not need_uni and not need_aq:
                continue

            with tempfile.TemporaryDirectory(dir=get_scratch_dir()) as tmpdirname:
                for j, fname in enumerate(chunk_jpgs):
                    shutil.copyfile(src / fname, Path(tmpdirname) / f"{j:06d}.jpg")

                if need_uni:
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
                            str(len(chunk_jpgs)),
                            "-c:v",
                            "libx264",
                            *uni_rc_args,
                            "-pix_fmt",
                            "yuv420p",
                            "-threads",
                            "1",
                            str(uni_out),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        check=True,
                    )

                if need_aq:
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
                            str(len(chunk_jpgs)),
                            "-c:v",
                            "libx264",
                            *aq_rc_args,
                            "-pix_fmt",
                            "yuv420p",
                            "-threads",
                            "1",
                            str(aq_out),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        check=True,
                    )
    return dest_base


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode MOT17 Uniform QP & Codec AQ chunks")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--qp", type=int, default=30)
    parser.add_argument("--aq-mode", type=int, default=1)
    parser.add_argument("--aq-crf", type=float, default=None, help="CRF for AQ (defaults to --qp)")
    parser.add_argument("--frames-per-chunk", type=int, default=25)
    parser.add_argument("--dest-dirname", type=str, default=None)
    parser.add_argument("--no-aq", action="store_true")
    parser.add_argument("--overwrite-uni", action="store_true")
    parser.add_argument("--overwrite-aq", action="store_true")
    args = parser.parse_args(argv)

    prepare_uniform_and_aq_chunks(
        seqs=args.seqs,
        data_root=Path(args.data_dir) if args.data_dir else None,
        qp=args.qp,
        aq_mode=args.aq_mode,
        aq_crf=args.aq_crf,
        frames_per_chunk=args.frames_per_chunk,
        dest_dirname=args.dest_dirname,
        encode_aq=not args.no_aq,
        overwrite_uni=args.overwrite_uni,
        overwrite_aq=args.overwrite_aq,
    )


if __name__ == "__main__":
    main()
