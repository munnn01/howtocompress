from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from src.dataset.dataloader import MOTDataset
from src.utils import image_ops, metrics
from src.utils.paths import (
    MOT17_SEQS,
    detect_person_class_id,
    get_data_dir,
    get_device,
    get_output_dir,
    resolve_mot_detector,
)


def load_video(filepath: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(filepath)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def eval_chunks_mAP(
    chunks: List[Path],
    gt_labels: List,
    inferencer: YOLO,
    person_cls: int,
    width: int,
    height: int,
    device: str,
    ref_chunks: Optional[List[Path]] = None,
) -> Dict[str, float]:
    """Evaluate mAP50-95, mAP75, mAP50 over a sequence of encoded video chunks."""
    transform = image_ops.vit_transform_fn()
    all_preds, all_gt, all_ref = [], [], []
    count = 0

    for c_idx, chunk in enumerate(chunks):
        frames = load_video(str(chunk))
        ref_frames = load_video(str(ref_chunks[c_idx])) if ref_chunks else None
        for f_idx, frame in enumerate(frames):
            if count >= len(gt_labels):
                break
            t_frame = transform(image_ops.wrap_img(frame)).unsqueeze(0).to(device)
            preds = inferencer.predict(t_frame.flip(1), classes=[person_cls], verbose=False)
            pred_sv = metrics.normalize_detections(metrics.yolo2sv(preds)[0], (width, height))
            all_preds.append(pred_sv)
            all_gt.append(gt_labels[count])

            if ref_frames is not None and f_idx < len(ref_frames):
                r_frame = transform(image_ops.wrap_img(ref_frames[f_idx])).unsqueeze(0).to(device)
                refs = inferencer.predict(r_frame.flip(1), classes=[person_cls], verbose=False)
                ref_sv = metrics.normalize_detections(metrics.yolo2sv(refs)[0], (width, height))
                all_ref.append(ref_sv)
            count += 1

    res_gt = metrics.compute_map_result(all_preds, all_gt)
    out = {
        "frames": count,
        "map50_95_gt": float(res_gt.map50_95),
        "map75_gt": float(res_gt.map75),
        "map50_gt": float(res_gt.map50),
    }
    if all_ref:
        res_ref = metrics.compute_map_result(all_preds, all_ref)
        out["map50_95_ref"] = float(res_ref.map50_95)
        out["map75_ref"] = float(res_ref.map75)
        out["map50_ref"] = float(res_ref.map50)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate chunk-level detection mAP on MOT17")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--detector", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--video-dir", type=str, default=None)
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    device = get_device(args.device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    video_root = Path(args.video_dir) if args.video_dir else (get_output_dir() / "video-result")
    result_file = Path(args.output_file) if args.output_file else (get_output_dir() / "acc-result.txt")
    result_file.parent.mkdir(parents=True, exist_ok=True)

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)

    dataset = MOTDataset(
        dataset_dir=str(data_root / "MOT17Det" / "train"),
        reference_dir=str(data_root / "MOT17DetH264"),
        yuv_dir=str(data_root / "MOT17DetYUV"),
        seq_names=args.seqs,
        remap_class_id=person_cls,
    )

    for seq in args.seqs:
        dataset.load_sequence(seq)
        w = dataset.curr_seq_property["width"]
        h = dataset.curr_seq_property["height"]
        uni_dir = data_root / "UNI30CHUNK" / seq
        vid_dir = video_root / seq

        methods = {
            "uni": sorted(uni_dir.glob("uni-*.mp4")) if uni_dir.is_dir() else [],
            "aq": sorted(uni_dir.glob("aq-*.mp4")) if uni_dir.is_dir() else [],
            "accmpeg": sorted(vid_dir.glob("h264-accmpeg-*.mp4")) if vid_dir.is_dir() else [],
            "ours": sorted(vid_dir.glob("h264-ours-*.mp4")) if vid_dir.is_dir() else [],
        }
        row = [seq]
        for mname in ("uni", "aq", "accmpeg", "ours"):
            if methods[mname]:
                res = eval_chunks_mAP(
                    methods[mname], dataset.curr_labels, inferencer, person_cls, w, h, device
                )
                row.extend([res["map50_95_gt"], res["map75_gt"], res["map50_gt"]])
                print(
                    f"[{seq}][{mname}] mAP50={res['map50_gt']:.4f} mAP50-95={res['map50_95_gt']:.4f}"
                )
            else:
                row.extend([0.0, 0.0, 0.0])
        with open(result_file, "a") as f:
            f.write(",".join(map(str, row)) + "\n")


if __name__ == "__main__":
    main()
