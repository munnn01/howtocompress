from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

from src.model.am_model import AccMpeg
from src.model.hgmodel import MobileVitV2, SegformerEA
from src.utils import cals, image_ops
from src.utils.paths import (
    PAPER_QP_MAPPING,
    get_data_dir,
    get_device,
    get_output_dir,
    get_scratch_dir,
)


def encode_sequence_chunks_myh264(
    seq: str,
    model: torch.nn.Module,
    method_tag: str,
    raw_dir: Path,
    out_dir: Path,
    device: str,
    frames_per_chunk: int = 25,
    resize_factor: int = 4,
    qp_mapping: Optional[Dict[int, int]] = None,
    exec_interval: int = 1,
) -> List[Path]:
    """Encode a sequence's frames into 25-frame MP4 chunks using myh264 + EA model."""
    mapping = qp_mapping or PAPER_QP_MAPPING
    jpgs = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".jpg"))
    assert jpgs, f"No JPG frames found in {raw_dir}"
    first = cv2.imread(str(raw_dir / jpgs[0]))
    height, width = first.shape[:2]
    mb_w, mb_h = cals.macroblocks_wh(width, height)
    transform = image_ops.vit_transform_fn()
    resizer = image_ops.resize_img_tensor((mb_h * resize_factor, mb_w * resize_factor))

    if hasattr(model, "set_output_size"):
        model.set_output_size((mb_h, mb_w))
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    num_chunks = (len(jpgs) + frames_per_chunk - 1) // frames_per_chunk
    outputs: List[Path] = []
    last_selection = None
    global_idx = 0
    for idx in tqdm(range(num_chunks), desc=f"encode {method_tag} {seq}"):
        chunk_jpgs = jpgs[idx * frames_per_chunk : (idx + 1) * frames_per_chunk]
        if not chunk_jpgs:
            continue
        out_mp4 = out_dir / f"h264-{method_tag}-{(idx + 1):02d}.mp4"
        selections_per_frame = []

        with tempfile.TemporaryDirectory(dir=get_scratch_dir()) as tmpdirname:
            for j, fname in enumerate(chunk_jpgs):
                src_path = raw_dir / fname
                shutil.copyfile(src_path, Path(tmpdirname) / f"{j:06d}.jpg")
                if exec_interval <= 1 or (global_idx % exec_interval == 0) or last_selection is None:
                    img = cv2.imread(str(src_path))
                    img = image_ops.wrap_img(img)
                    img_t = transform(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        _, _, selections = model(resizer(img_t))
                    last_selection = selections[0]
                selections_per_frame.append(last_selection)
                global_idx += 1

            image_ops.encode_chunk_myh264(
                input_source=f"{tmpdirname}/%06d.jpg",
                output_path=str(out_mp4),
                selections_per_frame=selections_per_frame,
                resolution=(height, width),
                framerate=frames_per_chunk,
                start_number=0,
                vframes=len(chunk_jpgs),
                qp_mapping=mapping,
                placeholder_qp=30,
                is_raw_yuv=False,
            )
        outputs.append(out_mp4)
    return outputs


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Encode MOT17 chunks with myh264 for bitrate eval")
    parser.add_argument("--dataset", type=str, default="MOT17-02")
    parser.add_argument("--ours-model", type=str, default=None)
    parser.add_argument("--accmpeg-model", type=str, default=None)
    parser.add_argument("--backbone", type=str, default="mobilevitv2", choices=["mobilevitv2", "segformer"])
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--frames-per-chunk", type=int, default=25)
    parser.add_argument("--exec-interval", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = get_device(args.device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_root = Path(args.output_dir) if args.output_dir else (get_output_dir() / "video-result")
    raw_dir = data_root / "MOT17Det" / "train" / args.dataset / "img1"
    out_dir = out_root / args.dataset

    first = cv2.imread(str(sorted(raw_dir.glob("*.jpg"))[0]))
    mb_w, mb_h = cals.macroblocks_wh(first.shape[1], first.shape[0])

    if args.accmpeg_model:
        m1 = AccMpeg(mb_h, mb_w, choices=2)
        m1.load_state_dict(torch.load(args.accmpeg_model, map_location=device, weights_only=True))
        m1.to(device)
        encode_sequence_chunks_myh264(
            args.dataset, m1, "accmpeg", raw_dir, out_dir, device,
            frames_per_chunk=args.frames_per_chunk, exec_interval=args.exec_interval
        )

    if args.ours_model:
        m2 = SegformerEA() if args.backbone == "segformer" else MobileVitV2()
        m2.load_state_dict(torch.load(args.ours_model, map_location=device, weights_only=True))
        m2.to(device)
        encode_sequence_chunks_myh264(
            args.dataset, m2, "ours", raw_dir, out_dir, device,
            frames_per_chunk=args.frames_per_chunk, exec_interval=args.exec_interval
        )


if __name__ == "__main__":
    main()
