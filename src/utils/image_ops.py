from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from filelock import FileLock
from PIL import Image
from torchvision import transforms

from src.utils.cals import closest_of_i, macroblocks_wh
from src.utils.paths import (
    PAPER_QP_MAPPING,
    get_encoder_workers,
    get_myh264_dir,
    get_myh264_ffmpeg,
    get_repo_root,
    get_scratch_dir,
    get_system_ffmpeg,
    parse_gpu_index,
    resolve_encoder_backend,
)

# Paper Sec. 6.1 & Appendix A.2: 5 emphasis levels aligned to libx264 QPs.
QP_MAPPING: Dict[int, int] = dict(PAPER_QP_MAPPING)


def _myh264_env(qp_file: Optional[str] = None) -> Dict[str, str]:
    """Build subprocess environment for custom myh264 ffmpeg binary."""
    env = os.environ.copy()
    myh264_dir = str(get_myh264_dir())
    lib_dirs = [
        os.path.join(myh264_dir, "lib"),
        os.path.join(myh264_dir, "x264"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libavcodec"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libavdevice"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libavfilter"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libavformat"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libavutil"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libpostproc"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libswresample"),
        os.path.join(myh264_dir, "ffmpeg-3.4.8", "libswscale"),
    ]
    existing = [d for d in lib_dirs if os.path.isdir(d)]
    if existing:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(existing + ([cur] if cur else []))
    if qp_file is not None:
        env["MYH264_QP_FILE"] = qp_file
    return env


def wrap_img(img: cv2.typing.MatLike, macroblock_size: int = 16) -> cv2.typing.MatLike:
    """Pad the image to be divisible by macroblock size."""
    h, w = img.shape[0], img.shape[1]
    h_prime = closest_of_i(h, macroblock_size)
    w_prime = closest_of_i(w, macroblock_size)
    if h != h_prime or w != w_prime:
        img = cv2.copyMakeBorder(
            img,
            0,
            h_prime - h,
            0,
            w_prime - w,
            borderType=cv2.BORDER_CONSTANT,
            value=[0, 0, 0],
        )
    return img


def retrieve_mb_img(
    img: cv2.typing.MatLike, index: int, macroblock_size: int = 16
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Retrieve the image of the specific macroblock in raster scan order."""
    h, w = img.shape[0], img.shape[1]
    mb_w, _ = macroblocks_wh(w, h)
    mb_x = index % mb_w
    mb_y = index // mb_w
    xtl, ytl = mb_x * macroblock_size, mb_y * macroblock_size
    block = img[ytl : ytl + macroblock_size, xtl : xtl + macroblock_size]
    return block, (xtl, ytl)


def compose_img(
    img: cv2.typing.MatLike,
    index: int,
    selections: List[Tuple[int, int]],
    imageset: Dict[int, Tuple[List[np.ndarray], Tuple[int, int]]],
    macroblock_size: int = 16,
) -> cv2.typing.MatLike:
    """Compose an image from macroblocks across pre-encoded uniform-QP frames."""
    composed_img = img
    for mb_idx, qp in selections:
        imgs_of_qp, _ = imageset[qp]
        block, (xtl, ytl) = retrieve_mb_img(imgs_of_qp[index], mb_idx, macroblock_size)
        assert block.shape == (
            macroblock_size,
            macroblock_size,
            3,
        ), f"{block.shape} is not correct"
        composed_img[ytl : ytl + macroblock_size, xtl : xtl + macroblock_size] = block
    return composed_img


def resize_img_tensor(size: Tuple[int, int]) -> transforms.Compose:
    return transforms.Compose([transforms.Resize(size)])


def vit_transform_fn() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor()])


def detr_transform_fn() -> transforms.Compose:
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=image_mean, std=image_std),
        ]
    )


def format_qp_matrix_lines(
    selection: Sequence[Union[Tuple[int, int], int]],
    mb_h: int,
    mb_w: int,
    qp_mapping: Optional[Dict[int, int]] = None,
) -> str:
    """Format a per-frame macroblock selection into myh264 space-separated rows."""
    mapping = qp_mapping or QP_MAPPING
    if len(selection) > 0 and isinstance(selection[0], (tuple, list)):
        qps = [mapping[int(level)] for _, level in selection]
    else:
        qps = [mapping[int(level)] for level in selection]
    matrix = np.asarray(qps, dtype=np.int32).reshape(mb_h, mb_w)
    return "\n".join(" ".join(map(str, row)) for row in matrix) + "\n"


def write_qp_matrix_file(
    qp_file_path: str,
    selections_per_frame: Sequence[Sequence[Union[Tuple[int, int], int]]],
    mb_h: int,
    mb_w: int,
    qp_mapping: Optional[Dict[int, int]] = None,
) -> None:
    """Write one or more frames' QP matrices sequentially into a myh264 QP file."""
    with open(qp_file_path, "w") as f:
        for sel in selections_per_frame:
            f.write(format_qp_matrix_lines(sel, mb_h, mb_w, qp_mapping=qp_mapping))


def encode_chunk_myh264(
    input_source: str,
    output_path: str,
    selections_per_frame: Sequence[Sequence[Union[Tuple[int, int], int]]],
    resolution: Tuple[int, int],
    framerate: int = 25,
    start_number: Optional[int] = None,
    vframes: Optional[int] = None,
    qp_mapping: Optional[Dict[int, int]] = None,
    placeholder_qp: int = 30,
    is_raw_yuv: bool = False,
    extra_output_args: Optional[List[str]] = None,
) -> None:
    """Encode a video chunk (or single frame) with custom myh264 using MYH264_QP_FILE.

    Args:
        input_source: path to .yuv, single image, or ffmpeg image pattern (e.g. %06d.jpg)
        output_path: destination .mp4 or .h264 file
        selections_per_frame: list of per-frame macroblock selections (emphasis levels 0..4)
        resolution: (height, width)
        framerate: video framerate
        start_number: optional ffmpeg -start_number for image sequences
        vframes: optional frame count
        qp_mapping: level->QP dict (defaults to paper mapping {0:45,1:43,2:37,3:34,4:30})
        placeholder_qp: placeholder -qp passed to myh264 (must stay >15 so x264 keeps
            in-loop deblocking enabled; overridden per-MB by qp_matrix_file)
        is_raw_yuv: set True if input_source is raw yuv420p
        extra_output_args: optional additional ffmpeg output flags
    """
    height, width = int(resolution[0]), int(resolution[1])
    mb_w, mb_h = macroblocks_wh(width, height)
    use_filelock = os.environ.get("MYH264_USE_FILELOCK", "0") == "1"
    ffmpeg_bin = get_myh264_ffmpeg()

    def _run_with_qp_file(qp_file: str, pass_env: bool) -> None:
        cmd: List[str] = [ffmpeg_bin, "-y"]
        if is_raw_yuv:
            cmd.extend(
                [
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(framerate),
                ]
            )
        else:
            if start_number is not None:
                cmd.extend(["-start_number", str(start_number)])
            if framerate is not None:
                cmd.extend(["-framerate", str(framerate)])
        cmd.extend(["-i", input_source])
        if vframes is not None:
            cmd.extend(["-vframes", str(vframes)])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-qp",
                str(placeholder_qp),
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
            ]
        )
        if extra_output_args:
            cmd.extend(extra_output_args)
        cmd.append(output_path)

        env = _myh264_env(qp_file=qp_file if pass_env else None)
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        if result.returncode != 0:
            raise ValueError(
                f"myh264 encoding failed (rc={result.returncode}):\n"
                f"cmd={' '.join(cmd)}\nstderr={result.stderr}"
            )

    if use_filelock:
        myh264_dir = str(get_myh264_dir())
        lock = FileLock(os.path.join(myh264_dir, "qp_matrix_file.lock"))
        qp_file = os.path.join(myh264_dir, "qp_matrix_file")
        with lock:
            write_qp_matrix_file(
                qp_file, selections_per_frame, mb_h, mb_w, qp_mapping=qp_mapping
            )
            _run_with_qp_file(qp_file, pass_env=False)
    else:
        scratch = get_scratch_dir()
        fd, qp_file = tempfile.mkstemp(
            prefix=f"h2c_qp_{os.getpid()}_{threading.get_ident()}_",
            suffix=".txt",
            dir=scratch,
        )
        os.close(fd)
        try:
            write_qp_matrix_file(
                qp_file, selections_per_frame, mb_h, mb_w, qp_mapping=qp_mapping
            )
            _run_with_qp_file(qp_file, pass_env=True)
        finally:
            try:
                os.remove(qp_file)
            except OSError:
                pass


def encode_batch_h(
    frames_path: List[str],
    indices: List[int],
    selections: List[List[Tuple[int, int]]],
    enc_tempdir: tempfile.TemporaryDirectory,
    resolutions: List[Tuple[int, int]],
    device_id: int | str = 0,
    qmin: int = 30,
    qmax: int = 45,
    dataset_path: Optional[str] = None,
    num_zeros: int = 6,
    qp_mapping: Optional[Dict[int, int]] = None,
    max_workers: Optional[int] = None,
    output_ext: str = "h264",
) -> None:
    """Encode a batch of single frames via parallel CPU myh264 (lock-free via MYH264_QP_FILE)."""
    enc_tempdir_name = enc_tempdir.name
    os.makedirs(enc_tempdir_name, exist_ok=True)
    workers = max_workers or get_encoder_workers()
    workers = max(1, min(workers, len(indices)))

    def _encode_one(args):
        idx, path, selection, rs = args
        fmt_idx = f"{idx:06d}" if num_zeros == 6 else f"{idx:0{num_zeros}d}"
        dest_path = os.path.join(enc_tempdir_name, f"{fmt_idx}.{output_ext}")
        is_yuv = path.lower().endswith(".yuv")
        src = path if (dataset_path is None or is_yuv) else dataset_path
        start_num = None if (dataset_path is None or is_yuv) else (idx + 1)
        extra_args = ["-f", "h264"] if output_ext == "h264" else None
        encode_chunk_myh264(
            input_source=src,
            output_path=dest_path,
            selections_per_frame=[selection],
            resolution=rs,
            framerate=25,
            start_number=start_num,
            vframes=1,
            qp_mapping=qp_mapping,
            placeholder_qp=30,
            is_raw_yuv=is_yuv,
            extra_output_args=extra_args,
        )

    items = list(zip(indices, frames_path, selections, resolutions))
    if workers == 1 or os.environ.get("MYH264_USE_FILELOCK", "0") == "1":
        for item in items:
            _encode_one(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_encode_one, items))


def encode_batch(
    frames_path: List[str],
    indices: List[int],
    selections: List[List[Tuple[int, int]]],
    enc_tempdir: tempfile.TemporaryDirectory,
    resolutions: List[Tuple[int, int]],
    device_id: int | str = 0,
    qmin: int = 30,
    qmax: int = 45,
    num_zeros: int = 6,
    backend: str = "auto",
    qp_mapping: Optional[Dict[int, int]] = None,
    max_workers: Optional[int] = None,
) -> None:
    """Encode a batch of frames into single-frame H.264 streams.

    Automatically uses parallel CPU myh264 on GPUs without NVENC (such as A100),
    or NVENC AppEncCudaEM when explicitly available and selected.
    """
    resolved = resolve_encoder_backend(backend)
    if resolved == "myh264":
        encode_batch_h(
            frames_path=frames_path,
            indices=indices,
            selections=selections,
            enc_tempdir=enc_tempdir,
            resolutions=resolutions,
            device_id=device_id,
            qmin=qmin,
            qmax=qmax,
            num_zeros=num_zeros,
            qp_mapping=qp_mapping,
            max_workers=max_workers,
            output_ext="h264",
        )
        return

    # Legacy NVENC path (RTX 3090 / GPUs with NVENC hardware)
    enc_temdir_name = enc_tempdir.name
    os.makedirs(enc_temdir_name, exist_ok=True)
    gpu_idx = parse_gpu_index(device_id)
    exe = str(get_repo_root() / "src" / "tools" / "AppEncCudaEM")

    for idx, path, selection, rs in zip(indices, frames_path, selections, resolutions):
        with tempfile.NamedTemporaryFile(mode="w", delete=False, dir=get_scratch_dir()) as tmp_sel_file:
            tem_sel_filename = tmp_sel_file.name
            tmp_sel_file.write(",".join([str(level) for _, level in selection]) + "\n")
        try:
            height, width = rs[0], rs[1]
            fmt_idx = f"{idx:06d}" if num_zeros == 6 else f"{idx:0{num_zeros}d}"
            dest_path = os.path.join(enc_temdir_name, f"{fmt_idx}.h264")
            cmd = [
                exe,
                "-i",
                path,
                "-o",
                dest_path,
                "-s",
                f"{width}x{height}",
                "-gpu",
                str(gpu_idx),
                "-e",
                tem_sel_filename,
                "-qmin",
                str(qmin),
                "-constqp",
                str(qmax),
                "-tuninginfo",
                "ultralowlatency",
                "-rc",
                "constqp",
            ]
            try:
                subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                    text=True,
                )
            except subprocess.CalledProcessError as e:
                raise ValueError(
                    f"NVENC encoding failed (rc={e.returncode}): {' '.join(e.cmd)}\n"
                    f"stdout: {e.stdout}\nstderr: {e.stderr}"
                ) from e
        finally:
            try:
                os.remove(tem_sel_filename)
            except OSError:
                pass


def cv2pil(images: cv2.typing.MatLike) -> Image.Image:
    """Convert BGR OpenCV image to RGB PIL Image."""
    return Image.fromarray(cv2.cvtColor(images, cv2.COLOR_BGR2RGB))


def _fmt_x264_ratio(val: float) -> str:
    fval = float(val)
    return f"{fval:.1f}" if fval.is_integer() else f"{fval:g}"


def build_libx264_rc_args(
    qp: int,
    aq_mode: int = 0,
    crf: Optional[float] = None,
    qpmin: Optional[int] = None,
    qpmax: Optional[int] = None,
    ipratio: Optional[float] = None,
    pbratio: Optional[float] = None,
) -> List[str]:
    """Build rate-control and x264-params flags for system ffmpeg libx264.

    In upstream libx264 (``x264_validate_parameters``), ``-qp <N>`` selects
    ``X264_RC_CQP``, which unconditionally forces ``aq-mode=0``. Therefore:
    - Uniform QP (``aq_mode <= 0``): use ``-qp <qp> -x264-params aq-mode=0[:ipratio=...][:pbratio=...]``.
      Passing ``ipratio=1.0`` ensures 1-frame I-frames use exact ``qp`` (instead of x264's
      default ``1.4`` which encodes QP30 at QP27); adding ``pbratio=1.0`` gives exact flat QP
      across I/P/B frames matching ``myh264`` mode 20 and Paper Table 3.
    - Codec AQ (``aq_mode > 0``): use ``-crf <crf> -x264-params aq-mode=<aq_mode>``
      (defaulting ``crf`` to ``qp``) so variance AQ actively modulates MB QPs.
    """
    mode = max(0, int(aq_mode))
    if mode == 0:
        params = ["aq-mode=0"]
        if ipratio is not None:
            params.append(f"ipratio={_fmt_x264_ratio(ipratio)}")
        if pbratio is not None:
            params.append(f"pbratio={_fmt_x264_ratio(pbratio)}")
        return ["-qp", str(int(qp)), "-x264-params", ":".join(params)]

    crf_val = float(qp if crf is None else crf)
    crf_str = str(int(crf_val)) if crf_val.is_integer() else f"{crf_val:g}"
    params = [f"aq-mode={mode}"]
    if qpmin is not None:
        params.append(f"qpmin={int(qpmin)}")
    if qpmax is not None:
        params.append(f"qpmax={int(qpmax)}")
    return ["-crf", crf_str, "-x264-params", ":".join(params)]


def yuv2h264(
    yuv_frame: str,
    target_path: str,
    resolution: Tuple[int, int],
    qmin: int,
    qmax: int,
    aq_level: int,
    backend: str = "auto",
    aq_crf: Optional[float] = None,
) -> None:
    """Encode a YUV frame to H.264 using libx264 (default on A100) or NVENC."""
    height, width = int(resolution[0]), int(resolution[1])
    resolved = resolve_encoder_backend(backend)

    if resolved == "myh264":
        ffmpeg_bin = get_system_ffmpeg()
        aq_mode = max(0, int(aq_level))
        rc_args = build_libx264_rc_args(
            qp=qmin,
            aq_mode=aq_mode,
            crf=aq_crf,
            qpmin=qmin if aq_mode > 0 else None,
            qpmax=qmax if aq_mode > 0 else None,
            ipratio=1.0 if aq_mode == 0 else None,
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
            "25",
            "-i",
            yuv_frame,
            "-c:v",
            "libx264",
            *rc_args,
            "-threads",
            "1",
            "-f",
            "h264",
            target_path,
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return

    exe = str(get_repo_root() / "src" / "tools" / "AppEncCudaNoEM")
    subprocess.run(
        [
            exe,
            "-i",
            yuv_frame,
            "-o",
            target_path,
            "-s",
            f"{width}x{height}",
            "-qmin",
            str(qmin),
            "-qmax",
            str(qmax),
            "-aq",
            str(aq_level),
            "-initqp",
            str(qmax),
            "-gpu",
            "0",
            "-tuninginfo",
            "ultralowlatency",
            "-rc",
            "cbr",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
