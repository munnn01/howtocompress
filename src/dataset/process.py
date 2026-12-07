from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.cals import make_even
from src.utils.image_ops import _myh264_env, build_libx264_rc_args
from src.utils.load import load_video
from src.utils.paths import (
    get_encoder_workers,
    get_myh264_ffmpeg,
    get_repo_root,
    get_scratch_dir,
    get_system_ffmpeg,
    resolve_encoder_backend,
)

RESOLUTION = [(1920, 1080), (1600, 900), (1280, 720), (960, 540), (640, 480)]
QP = [30, 34, 37, 43, 45]
DATASET = ["1702YUV", "1704YUV", "1713YUV"]
MOT = {"1702YUV": "MOT1702", "1704YUV": "MOT1704", "1713YUV": "MOT1713"}


def frames_tmp_dir(
    src_dir: str, frames_idxs: List[int], num_zeros: int = 6
) -> tempfile.TemporaryDirectory:
    """Copy corresponding frames to a temporary directory and return its context manager."""
    tmp = tempfile.TemporaryDirectory(dir=get_scratch_dir())
    tmp_dir = tmp.name
    for idx, frame_idx in enumerate(frames_idxs):
        source = os.path.join(src_dir, f"{frame_idx:0{num_zeros}d}.jpg")
        dest = os.path.join(tmp_dir, f"{idx:0{num_zeros}d}.jpg")
        shutil.copy(source, dest)
    return tmp


def convert2yuv(
    src_dir: str,
    des_dir: str,
    frames_per_chunk: int = 30,
    num_zeros: int = 6,
    target_size: Optional[tuple] = None,
) -> int:
    """Convert JPG frames to raw YUV420p (I420) files in chunks.

    Args:
        src_dir: directory containing sorted .jpg frames
        des_dir: output directory for .yuv files
        frames_per_chunk: frames per YUV file (1 for training, 25/30 for video chunks)
        num_zeros: zero-padding width in output filenames
        target_size: optional (width, height) resize target before YUV conversion

    Returns:
        number of chunks written
    """
    jpg_files = sorted(
        f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    num_frames = len(jpg_files)
    num_chunks = num_frames // frames_per_chunk
    os.makedirs(des_dir, exist_ok=True)

    for i in tqdm(range(num_chunks), desc=f"convert2yuv:{os.path.basename(des_dir)}"):
        dest = os.path.join(des_dir, f"{(i + 1):0{num_zeros}d}.yuv")
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        chunk_files = jpg_files[i * frames_per_chunk : (i + 1) * frames_per_chunk]
        with open(dest, "wb") as f:
            for fname in chunk_files:
                frame = cv2.imread(os.path.join(src_dir, fname))
                if frame is None:
                    raise ValueError(f"Failed to read frame: {os.path.join(src_dir, fname)}")
                if target_size is not None:
                    frame = cv2.resize(frame, (int(target_size[0]), int(target_size[1])))
                else:
                    h, w = frame.shape[:2]
                    if h % 2 != 0 or w % 2 != 0:
                        frame = cv2.resize(frame, (make_even(w), make_even(h)))
                yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
                f.write(yuv_frame.tobytes())
    return num_chunks


def encode_chunk(
    filename: str,
    dest_path: str,
    width: int,
    height: int,
    base_qp: int,
    qmin: int,
    mb_qp_file: Optional[str],
    aq_mode: int = 0,
    framerate: int = 25,
    backend: str = "auto",
) -> None:
    """Encode a raw YUV chunk to an H.264 bitstream using libx264/myh264 (A100) or NVENC."""
    resolved = resolve_encoder_backend(backend)

    if resolved == "myh264":
        if mb_qp_file is None:
            ffmpeg_bin = get_system_ffmpeg()
            out_fmt = ["-f", "h264"] if dest_path.lower().endswith(".h264") else []
            rc_args = build_libx264_rc_args(
                qp=base_qp, aq_mode=aq_mode, ipratio=1.0 if aq_mode == 0 else None
            )
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s",
                f"{width}x{height}",
                "-r",
                str(framerate),
                "-i",
                filename,
                "-c:v",
                "libx264",
                *rc_args,
                "-threads",
                "1",
                *out_fmt,
                dest_path,
            ]
            result = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
        else:
            ffmpeg_bin = get_myh264_ffmpeg()
            out_fmt = ["-f", "h264"] if dest_path.lower().endswith(".h264") else []
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s",
                f"{width}x{height}",
                "-r",
                str(framerate),
                "-i",
                filename,
                "-c:v",
                "libx264",
                "-qp",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                *out_fmt,
                dest_path,
            ]
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=_myh264_env(qp_file=mb_qp_file),
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"Error encoding video chunk {filename} -> {dest_path}:\n{result.stderr}"
            )
        return

    # Legacy NVENC path
    tools_dir = get_repo_root() / "src" / "tools"
    if mb_qp_file is None:
        exe = str(tools_dir / "AppEncCudaNoEM")
        cmd = [
            exe,
            "-i",
            filename,
            "-o",
            dest_path,
            "-s",
            f"{width}x{height}",
            "-qmin",
            str(qmin),
            "-qmax",
            str(base_qp),
            "-constqp",
            str(base_qp),
            "-tuninginfo",
            "ultralowlatency",
            "-rc",
            "constqp",
        ]
    else:
        exe = str(tools_dir / "AppEncCudaEM")
        cmd = [
            exe,
            "-i",
            filename,
            "-o",
            dest_path,
            "-s",
            f"{width}x{height}",
            "-e",
            mb_qp_file,
            "-qmin",
            str(qmin),
            "-qmax",
            str(base_qp),
            "-constqp",
            str(base_qp),
            "-tuninginfo",
            "ultralowlatency",
            "-rc",
            "constqp",
        ]
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Error encoding video chunk: {result.stderr}")


def encode_chunks(
    source_folder: str,
    dest_folder: str,
    width: int,
    height: int,
    base_qp: int,
    qmin: int,
    mb_qp_file: Optional[str],
    aq_mode: int = 0,
    backend: str = "auto",
    max_workers: Optional[int] = None,
    overwrite: bool = False,
) -> None:
    """Encode all .yuv chunks in source_folder to .h264 in dest_folder (parallel on CPU)."""
    chunks = sorted(f for f in os.listdir(source_folder) if f.endswith(".yuv"))
    os.makedirs(dest_folder, exist_ok=True)
    workers = max_workers or get_encoder_workers()
    resolved = resolve_encoder_backend(backend)

    def _one(chunk: str) -> None:
        filename = os.path.join(source_folder, chunk)
        dest_filename = os.path.join(dest_folder, os.path.splitext(chunk)[0] + ".h264")
        if (not overwrite) and os.path.exists(dest_filename) and os.path.getsize(dest_filename) > 0:
            return
        encode_chunk(
            filename,
            dest_filename,
            width,
            height,
            base_qp,
            qmin,
            mb_qp_file,
            aq_mode=aq_mode,
            backend=resolved,
        )

    if resolved == "myh264" and workers > 1 and mb_qp_file is None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(
                tqdm(
                    pool.map(_one, chunks),
                    total=len(chunks),
                    desc=f"{os.path.basename(source_folder)}|qp{base_qp}",
                )
            )
    else:
        for chunk in tqdm(chunks, desc=f"{os.path.basename(source_folder)}|qp{base_qp}"):
            _one(chunk)


def decode_chunks(src_dir: str, dest_dir: str) -> int:
    """Decode raw .h264 chunks to sequentially numbered .jpg frames."""
    chunks = sorted(os.listdir(src_dir))
    os.makedirs(dest_dir, exist_ok=True)

    index = 0
    for chunk in tqdm(chunks, desc=f"decode:{os.path.basename(src_dir)}"):
        filename = os.path.join(src_dir, chunk)
        frames, _, _ = load_video(filename)
        for frame in frames:
            index += 1
            dest_filename = os.path.join(dest_dir, f"{index:06d}.jpg")
            cv2.imwrite(dest_filename, frame)
    return index
