from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.model.am_model import AccMpeg
from src.model.hgmodel import MobileVitV2
from src.utils import cals, image_ops
from src.utils.paths import (
    PAPER_QP_MAPPING,
    VISDRONE_VAL_SEQS,
    get_data_dir,
    get_device,
    get_output_dir,
    get_scratch_dir,
)


def encode_visdrone_chunks_myh264(
    seqs: List[str],
    ours_model_path: Optional[str],
    accmpeg_model_path: Optional[str],
    data_root: Path,
    results_root: Path,
    device: str,
    frames_per_chunk: int = 25,
    resize_factor: int = 4,
) -> Dict[str, Dict[str, List[float]]]:
    """Encode VisDrone sequences into 25-frame MP4 chunks using myh264 (zero-shot EA)."""
    width, height = 1920, 1080
    mb_w, mb_h = cals.macroblocks_wh(width, height)
    transform = image_ops.vit_transform_fn()
    resizer = image_ops.resize_img_tensor((mb_h * resize_factor, mb_w * resize_factor))

    model1 = None
    if accmpeg_model_path and os.path.exists(accmpeg_model_path):
        model1 = AccMpeg(mb_h, mb_w, choices=2)
        model1.load_state_dict(torch.load(accmpeg_model_path, map_location=device, weights_only=True))
        model1.to(device).eval()

    model2 = None
    if ours_model_path and os.path.exists(ours_model_path):
        model2 = MobileVitV2()
        model2.load_state_dict(torch.load(ours_model_path, map_location=device, weights_only=True))
        model2.to(device).eval()
        model2.set_output_size((mb_h, mb_w))

    results_root.mkdir(parents=True, exist_ok=True)
    seq_base = data_root / "VisDrone2019-VID-val" / "sequences"
    all_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for seq in seqs:
        src_dir = seq_base / f"{seq}_resized"
        if not src_dir.is_dir():
            src_dir = seq_base / seq
        if not src_dir.is_dir():
            print(f"[test_bitrate_visdrone] missing sequence {src_dir}, skipping")
            continue

        seq_dir = results_root / seq
        seq_dir.mkdir(parents=True, exist_ok=True)
        jpgs = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".jpg"))
        num_chunks = (len(jpgs) + frames_per_chunk - 1) // frames_per_chunk

        for chunk_id in tqdm(range(num_chunks), desc=f"VisDrone encode {seq}"):
            chunk_jpgs = jpgs[chunk_id * frames_per_chunk : (chunk_id + 1) * frames_per_chunk]
            with tempfile.TemporaryDirectory(dir=get_scratch_dir()) as tmpdirname:
                loaded_imgs = []
                for i, fname in enumerate(chunk_jpgs):
                    src_file = src_dir / fname
                    dst_file = Path(tmpdirname) / f"{i:07d}.jpg"
                    img = cv2.imread(str(src_file))
                    if img.shape[1] != width or img.shape[0] != height:
                        img = cv2.resize(img, (width, height))
                        cv2.imwrite(str(dst_file), img)
                    else:
                        shutil.copyfile(src_file, dst_file)
                    loaded_imgs.append(img)

                if model1 is not None:
                    sels1 = []
                    for img in loaded_imgs:
                        t = transform(image_ops.wrap_img(img)).unsqueeze(0).to(device)
                        with torch.no_grad():
                            _, _, sel = model1(resizer(t))
                        sels1.append(sel[0])
                    out1 = seq_dir / f"accmpeg_chunk_{chunk_id:07d}.mp4"
                    image_ops.encode_chunk_myh264(
                        input_source=f"{tmpdirname}/%07d.jpg",
                        output_path=str(out1),
                        selections_per_frame=sels1,
                        resolution=(height, width),
                        framerate=frames_per_chunk,
                        start_number=0,
                        vframes=len(loaded_imgs),
                        qp_mapping=PAPER_QP_MAPPING,
                        placeholder_qp=30,
                    )
                    mbps = (out1.stat().st_size * 8 * frames_per_chunk) / (len(loaded_imgs) * 1e6)
                    all_stats[seq]["accmpeg"].append(mbps)

                if model2 is not None:
                    sels2 = []
                    for img in loaded_imgs:
                        t = transform(image_ops.wrap_img(img)).unsqueeze(0).to(device)
                        with torch.no_grad():
                            _, _, sel = model2(resizer(t))
                        sels2.append(sel[0])
                    out2 = seq_dir / f"ours_chunk_{chunk_id:07d}.mp4"
                    image_ops.encode_chunk_myh264(
                        input_source=f"{tmpdirname}/%07d.jpg",
                        output_path=str(out2),
                        selections_per_frame=sels2,
                        resolution=(height, width),
                        framerate=frames_per_chunk,
                        start_number=0,
                        vframes=len(loaded_imgs),
                        qp_mapping=PAPER_QP_MAPPING,
                        placeholder_qp=30,
                    )
                    mbps = (out2.stat().st_size * 8 * frames_per_chunk) / (len(loaded_imgs) * 1e6)
                    all_stats[seq]["ours"].append(mbps)

    return all_stats


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode VisDrone chunks for bitrate evaluation")
    parser.add_argument("--ours-model", type=str, default=None)
    parser.add_argument("--accmpeg-model", type=str, default=None)
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_root = Path(args.output_dir) if args.output_dir else (get_output_dir() / "results" / "visdrone")
    stats = encode_visdrone_chunks_myh264(
        seqs=args.seqs,
        ours_model_path=args.ours_model,
        accmpeg_model_path=args.accmpeg_model,
        data_root=data_root,
        results_root=out_root,
        device=get_device(args.device),
    )
    for seq, mdict in stats.items():
        for m, vals in mdict.items():
            print(f"[{seq}][{m}] avg={np.mean(vals):.3f} Mbps ({len(vals)} chunks)")


if __name__ == "__main__":
    main()
