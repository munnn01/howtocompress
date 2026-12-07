from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from src.utils import metrics
from src.utils.paths import (
    VISDRONE_VAL_SEQS,
    get_data_dir,
    get_device,
    get_output_dir,
    resolve_pretrained_weight,
)


def _load_video_frames(path: Path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def analyze_detection_quality(
    gt_chunks: List[Path],
    pred_chunks: List[Path],
    model: YOLO,
    device: str = "auto",
    target_classes: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Compare detection mAP on compressed video chunks against QP25 reference chunks."""
    dev = get_device(device)
    classes = target_classes or [0, 2]
    all_gt, all_pred = [], []

    for gt_chunk, pred_chunk in tqdm(
        zip(gt_chunks, pred_chunks),
        total=min(len(gt_chunks), len(pred_chunks)),
        desc="visdrone det",
    ):
        gt_frames = _load_video_frames(gt_chunk)
        pred_frames = _load_video_frames(pred_chunk)
        n = min(len(gt_frames), len(pred_frames))
        for gt_frame, pred_frame in zip(gt_frames[:n], pred_frames[:n]):
            h, w = gt_frame.shape[:2]
            gt_res = model.predict(gt_frame, classes=classes, device=dev, verbose=False)
            pr_res = model.predict(pred_frame, classes=classes, device=dev, verbose=False)
            gt_det = metrics.normalize_detections(metrics.yolo2sv(gt_res)[0], (w, h))
            pr_det = metrics.normalize_detections(metrics.yolo2sv(pr_res)[0], (w, h))
            all_gt.append(gt_det)
            all_pred.append(pr_det)

    if not all_gt:
        return {"map50_95": float("nan"), "map75": float("nan"), "map50": float("nan")}

    m = metrics.compute_map_result(all_pred, all_gt)
    return {
        "map50_95": float(m.map50_95),
        "map75": float(m.map75),
        "map50": float(m.map50),
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
    parser = argparse.ArgumentParser(description="Analyze VisDrone chunk detection quality")
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--detector", type=str, default="yolov8m.pt")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    dev = get_device(args.device)
    model = YOLO(resolve_pretrained_weight(args.detector), verbose=False).to(dev)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    hq_base = data_root / "VisDrone-UNI25-MP4"
    lq_base = data_root / "VisDrone-UNI30-MP4"
    res_base = Path(args.results_dir) if args.results_dir else (get_output_dir() / "results" / "visdrone")

    results: Dict[str, Dict[str, Dict[str, float]]] = {
        "ours": {},
        "accmpeg": {},
        "uniqp": {},
        "spatial_aq": {},
    }
    for seq in args.seqs:
        hq_chunks = sorted(hq_base.glob(f"{seq}_resized/uni-*.mp4"))
        if not hq_chunks:
            continue
        seq_folder = res_base / seq
        method_chunks = {
            "ours": sorted(seq_folder.glob("ours_chunk_*.mp4")) if seq_folder.is_dir() else [],
            "accmpeg": sorted(seq_folder.glob("accmpeg_chunk_*.mp4")) if seq_folder.is_dir() else [],
            "uniqp": sorted(lq_base.glob(f"{seq}_resized/uni-*.mp4")),
            "spatial_aq": sorted(lq_base.glob(f"{seq}_resized/aq-*.mp4")),
        }
        for method, chunks in method_chunks.items():
            if not chunks:
                continue
            m = analyze_detection_quality(hq_chunks, chunks, model, device=dev)
            results[method][seq] = m
            print(
                f"[visdrone-det][{seq}][{method}] mAP50={m['map50']:.4f} mAP50-95={m['map50_95']:.4f}"
            )
    return results


if __name__ == "__main__":
    main()
