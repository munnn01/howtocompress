from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from ultralytics import YOLO

from src.utils.paths import (
    MOT17_SEQS,
    get_data_dir,
    get_device,
    get_output_dir,
    resolve_pretrained_weight,
)


def calculate_oks(gt_keypoints, pred_keypoints, bbox_area) -> float:
    kpt_sigmas = np.array(
        [
            0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
            0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
        ]
    )
    dx = gt_keypoints[:, 0] - pred_keypoints[:, 0]
    dy = gt_keypoints[:, 1] - pred_keypoints[:, 1]
    d_squared = dx**2 + dy**2
    visible = (gt_keypoints[:, 2] > 0.5) & (pred_keypoints[:, 2] > 0.5)
    if not np.any(visible) or bbox_area <= 0:
        return 0.0
    s = np.sqrt(bbox_area)
    variances = (kpt_sigmas * 2.0) ** 2
    oks_per_kpt = np.exp(-d_squared / (2.0 * (s**2) * variances))
    return float(np.mean(oks_per_kpt[visible]))


def calculate_pck(gt_keypoints, pred_keypoints, threshold_ratio: float = 0.2) -> float:
    if gt_keypoints[[3, 4], 2].sum() > 1:
        head_size = np.linalg.norm(gt_keypoints[3, :2] - gt_keypoints[4, :2])
    else:
        head_size = np.linalg.norm(gt_keypoints[5, :2] - gt_keypoints[6, :2])
    if head_size == 0:
        return 0.0
    threshold = threshold_ratio * head_size
    distances = np.linalg.norm(gt_keypoints[:, :2] - pred_keypoints[:, :2], axis=1)
    visible = (gt_keypoints[:, 2] > 0.5) & (pred_keypoints[:, 2] > 0.5)
    if not np.any(visible):
        return 0.0
    return float(np.mean(distances[visible] < threshold))


def get_bbox_area(keypoints) -> float:
    visible_kpts = keypoints[keypoints[:, 2] > 0.5]
    if len(visible_kpts) == 0:
        return 0.0
    x_min, y_min = np.min(visible_kpts[:, :2], axis=0)
    x_max, y_max = np.max(visible_kpts[:, :2], axis=0)
    return float((x_max - x_min) * (y_max - y_min))


def match_keypoints(gt_keypoints, pred_keypoints):
    gt_kpts = gt_keypoints.cpu().numpy() if torch.is_tensor(gt_keypoints) else np.asarray(gt_keypoints)
    pred_kpts = pred_keypoints.cpu().numpy() if torch.is_tensor(pred_keypoints) else np.asarray(pred_keypoints)
    if len(gt_kpts.shape) != 3 or len(pred_kpts.shape) != 3:
        return None, None
    if gt_kpts.shape[0] == 0 or pred_kpts.shape[0] == 0:
        return None, None
    if gt_kpts.shape[1] != 17 or pred_kpts.shape[1] != 17:
        return None, None

    cost_matrix = np.ones((len(gt_kpts), len(pred_kpts)))
    for i in range(len(gt_kpts)):
        area = get_bbox_area(gt_kpts[i])
        if area > 0:
            for j in range(len(pred_kpts)):
                cost_matrix[i, j] = 1.0 - calculate_oks(gt_kpts[i], pred_kpts[j], area)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return gt_kpts[row_ind], pred_kpts[col_ind]


def calculate_pose_metrics(gt_keypoints, pred_keypoints) -> Optional[Dict[str, float]]:
    matched_gt, matched_pred = match_keypoints(gt_keypoints, pred_keypoints)
    if matched_gt is None or matched_pred is None:
        return None
    person_metrics = []
    for i in range(len(matched_gt)):
        area = get_bbox_area(matched_gt[i])
        person_metrics.append(
            {
                "oks": calculate_oks(matched_gt[i], matched_pred[i], area),
                "pck_0.2": calculate_pck(matched_gt[i], matched_pred[i], 0.2),
                "pck_0.5": calculate_pck(matched_gt[i], matched_pred[i], 0.5),
            }
        )
    if not person_metrics:
        return None
    return {
        "oks": float(np.mean([p["oks"] for p in person_metrics])),
        "pck_0.2": float(np.mean([p["pck_0.2"] for p in person_metrics])),
        "pck_0.5": float(np.mean([p["pck_0.5"] for p in person_metrics])),
    }


def load_video(video_path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def analyze_video_chunks(
    high_quality_chunks: List[Path],
    low_quality_chunks: List[Path],
    model: YOLO,
    device: str = "auto",
) -> Dict[str, float]:
    dev = get_device(device)
    all_metrics = []
    for gt_chunk, pred_chunk in tqdm(
        zip(high_quality_chunks, low_quality_chunks),
        total=min(len(high_quality_chunks), len(low_quality_chunks)),
        desc="pose",
    ):
        gt_frames = load_video(gt_chunk)
        pred_frames = load_video(pred_chunk)
        n_frames = min(len(gt_frames), len(pred_frames))
        for gt_frame, pred_frame in zip(gt_frames[:n_frames], pred_frames[:n_frames]):
            gt_res = model(gt_frame, device=dev, verbose=False)
            pred_res = model(pred_frame, device=dev, verbose=False)
            gt_k = gt_res[0].keypoints.data if gt_res[0].keypoints is not None else torch.empty(0, 17, 3)
            pr_k = pred_res[0].keypoints.data if pred_res[0].keypoints is not None else torch.empty(0, 17, 3)
            if len(gt_k) == 0 or len(pr_k) == 0:
                continue
            m = calculate_pose_metrics(gt_k, pr_k)
            if m is not None:
                all_metrics.append(m)

    if not all_metrics:
        return {"oks": float("nan"), "pck_0.2": float("nan"), "pck_0.5": float("nan")}
    return {
        "oks": float(np.mean([m["oks"] for m in all_metrics])),
        "pck_0.2": float(np.mean([m["pck_0.2"] for m in all_metrics])),
        "pck_0.5": float(np.mean([m["pck_0.5"] for m in all_metrics])),
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
    parser = argparse.ArgumentParser(description="Evaluate MOT17 pose quality (Table 9)")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--pose-model", type=str, default="yolo11m-pose.pt")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--video-dir", type=str, default=None)
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    model = YOLO(resolve_pretrained_weight(args.pose_model), verbose=False)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    low_quality_base = Path(args.video_dir) if args.video_dir else (get_output_dir() / "video-result")
    high_quality_base = data_root / "UNI25CHUNK"
    uniqp_base = data_root / "UNI30CHUNK"

    results: Dict[str, Dict[str, Dict[str, float]]] = {
        "ours": {},
        "accmpeg": {},
        "uniqp": {},
        "aq": {},
    }

    for seq_name in args.seqs:
        hq_chunks = sorted(high_quality_base.glob(f"{seq_name}/uni*.mp4"))
        if not hq_chunks:
            continue
        seq_folder = low_quality_base / seq_name
        method_globs = {
            "ours": sorted(seq_folder.glob("h264-ours*.mp4")) if seq_folder.is_dir() else [],
            "accmpeg": sorted(seq_folder.glob("h264-accmpeg*.mp4")) if seq_folder.is_dir() else [],
            "uniqp": sorted(uniqp_base.glob(f"{seq_name}/uni-*.mp4")),
            "aq": sorted(uniqp_base.glob(f"{seq_name}/aq-*.mp4")),
        }
        for method, chunks in method_globs.items():
            if not chunks:
                continue
            m = analyze_video_chunks(hq_chunks, chunks, model, device=args.device)
            results[method][seq_name] = m
            print(
                f"[pose][{seq_name}][{method}] OKS={m['oks']:.4f} "
                f"PCK@0.2={m['pck_0.2']:.4f} PCK@0.5={m['pck_0.5']:.4f}"
            )

    out_file = (
        Path(args.output_file)
        if args.output_file
        else (get_output_dir() / f"pose_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        f.write("Pose Estimation Quality Analysis Results\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for seq_name in args.seqs:
            f.write(f"Sequence: {seq_name}\n")
            for method in ("ours", "accmpeg", "uniqp", "aq"):
                if seq_name in results[method]:
                    m = results[method][seq_name]
                    f.write(
                        f"  {method.upper():8s}: OKS={m['oks']:.4f} "
                        f"PCK@0.2={m['pck_0.2']:.4f} PCK@0.5={m['pck_0.5']:.4f}\n"
                    )
            f.write("\n")
    return results


if __name__ == "__main__":
    main()
