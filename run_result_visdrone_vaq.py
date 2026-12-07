from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from tabulate import tabulate
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics import YOLO

from src.dataset.dataloader import VisDroneDataset, collate_fn
from src.utils import image_ops, metrics
from src.utils.paths import (
    VISDRONE_VAL_SEQS,
    get_data_dir,
    get_device,
    get_output_dir,
    get_scratch_dir,
    get_system_ffmpeg,
)


def decode_h264_frame(h264_path: str, frame_number: int, transform_fn):
    temp_file = os.path.join(get_scratch_dir(), f"h2c_vd_frame_{os.getpid()}_{frame_number}.jpg")
    cmd = [
        get_system_ffmpeg(),
        "-y",
        "-i",
        h264_path,
        "-vf",
        f"select=eq(n\\,{frame_number - 1})",
        "-vframes",
        "1",
        "-f",
        "image2",
        "-q:v",
        "2",
        "-pix_fmt",
        "rgb24",
        temp_file,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 or not os.path.exists(temp_file):
        raise RuntimeError(f"Failed to decode frame {frame_number} from {h264_path}: {result.stderr}")
    frame = cv2.imread(temp_file)
    try:
        os.remove(temp_file)
    except OSError:
        pass
    frame = cv2.resize(frame, (1920, 1088))
    frame = image_ops.wrap_img(frame)
    return transform_fn(frame)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate VisDrone VAQ vs Uniform QP")
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--detector", type=str, default="yolov8m.pt")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = get_device(args.device)
    inferencer = YOLO(args.detector, verbose=False).to(device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    results_root = (
        Path(args.output_dir) if args.output_dir else (get_output_dir() / "results" / "visdrone_vaq")
    )
    results_root.mkdir(parents=True, exist_ok=True)

    dataset = VisDroneDataset(
        dataset_dir=str(data_root / "VisDrone2019-VID-val"),
        reference_dir=str(data_root / "VisDroneH264"),
        yuv_dir=str(data_root / "VisDroneYUV"),
        seq_names=args.seqs,
    )

    for seq in args.seqs:
        dataset.load_sequence(seq)
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn, shuffle=False)
        mAPs_vaq, mAPs_uni, sz_vaq, sz_uni = [], [], [], []
        for images, labels, indices in tqdm(dataloader, desc=f"{seq} vaq val"):
            images = images.to(device)
            targets = [
                metrics.normalize_detections(d, (1920, 1088))
                for d in metrics.yolo2sv(inferencer.predict(images.flip(1), classes=[0, 2], verbose=False))
            ]
            frame_idx = indices[0] + 1
            uni_path = str(data_root / "VisDroneH264" / f"{seq}_resized" / "30" / f"{frame_idx:07d}.h264")
            vaq_path = str(data_root / "VisDroneH264VAQ1" / f"{seq}_resized" / f"{frame_idx:07d}.h264")
            uni_t = decode_h264_frame(uni_path, 1, dataset.transform_fn).unsqueeze(0).to(device)
            vaq_t = decode_h264_frame(vaq_path, 1, dataset.transform_fn).unsqueeze(0).to(device)

            p_uni = [
                metrics.normalize_detections(d, (1920, 1088))
                for d in metrics.yolo2sv(inferencer.predict(uni_t.flip(1), classes=[0, 2], verbose=False))
            ]
            p_vaq = [
                metrics.normalize_detections(d, (1920, 1088))
                for d in metrics.yolo2sv(inferencer.predict(vaq_t.flip(1), classes=[0, 2], verbose=False))
            ]
            mAPs_uni.append(metrics.compute_map_result(p_uni, targets))
            mAPs_vaq.append(metrics.compute_map_result(p_vaq, targets))
            sz_uni.append(os.path.getsize(uni_path))
            sz_vaq.append(os.path.getsize(vaq_path))

        table = [
            ["Metric", "Uniform", "VAQ1"],
            ["mAP@0.5:0.95", f"{np.mean([m.map50_95 for m in mAPs_uni]):.4f}", f"{np.mean([m.map50_95 for m in mAPs_vaq]):.4f}"],
            ["mAP@0.5", f"{np.mean([m.map50 for m in mAPs_uni]):.4f}", f"{np.mean([m.map50 for m in mAPs_vaq]):.4f}"],
            ["Avg Frame Bytes", f"{np.mean(sz_uni):.0f}", f"{np.mean(sz_vaq):.0f}"],
        ]
        print(f"\nSummary for {seq}:\n" + tabulate(table, headers="firstrow", tablefmt="grid"))


if __name__ == "__main__":
    main()
