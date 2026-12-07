from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from src.dataset.mot_utils import get_MOT_GT
from src.utils import image_ops, load, metrics
from src.utils.paths import (
    MOT17_SEQS,
    detect_person_class_id,
    get_data_dir,
    get_device,
    get_output_dir,
    resolve_mot_detector,
)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate VAQ H.264 frames on MOT17")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--detector", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--vaq-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = get_device(args.device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    root = Path(args.vaq_dir) if args.vaq_dir else (data_root / "MOT17H264VAQ1")
    results_root = Path(args.output_dir) if args.output_dir else (get_output_dir() / "results")
    results_root.mkdir(parents=True, exist_ok=True)
    r = results_root / "eval-MOT17-VAQ.txt"

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)

    gt = get_MOT_GT(
        str(data_root / "MOT17Det" / "train"),
        [1],
        seq_names=args.seqs,
        remap_class_id=person_cls,
    )
    transform = image_ops.vit_transform_fn()

    for dataset in args.seqs:
        path = root / dataset
        if not path.is_dir():
            print(f"[eval_vaq] missing dir {path}, skipping")
            continue
        frames = sorted(str(path / f) for f in os.listdir(path) if f.endswith(".h264"))
        gtdataset = gt[dataset]
        mAPs, frames_size = [], []
        for i, frame in tqdm(enumerate(frames), total=len(frames), desc=f"eval_vaq {dataset}"):
            img = load.load_h264_training(frame)
            h, w = img.shape[:2]
            img_t = transform(image_ops.wrap_img(img)).unsqueeze(0).to(device)
            results = inferencer.predict(img_t.flip(1), classes=[person_cls], device=device, verbose=False)
            dets = [metrics.normalize_detections(d, (w, h)) for d in metrics.yolo2sv(results)]
            mAPs.append(metrics.compute_map_result(dets, [gtdataset[i]]))
            frames_size.append(os.path.getsize(frame) / 1024.0)

        line = (
            f"{dataset}, mAP50_95: {np.mean([m.map50_95 for m in mAPs]):.4f}, "
            f"{np.std([m.map50_95 for m in mAPs]):.4f}, "
            f"mAP75: {np.mean([m.map75 for m in mAPs]):.4f}, "
            f"{np.std([m.map75 for m in mAPs]):.4f}, "
            f"mAP50: {np.mean([m.map50 for m in mAPs]):.4f}, "
            f"{np.std([m.map50 for m in mAPs]):.4f}, "
            f"mean_frames_size_kb: {np.mean(frames_size):.2f}"
        )
        print(line)
        with open(r, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
