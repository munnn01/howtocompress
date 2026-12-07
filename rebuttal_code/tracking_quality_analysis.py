from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from ultralytics import YOLO

from src.utils.paths import (
    MOT17_SEQS,
    detect_person_class_id,
    get_data_dir,
    get_device,
    get_output_dir,
    resolve_mot_detector,
)


def calculate_iou(box1, box2) -> float:
    if len(box1) == 4 and len(box2) == 4:
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        box1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
        box2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
        union = box1_area + box2_area - intersection
        return float(intersection / union) if union > 0 else 0.0
    return 0.0


def match_detections(gt_boxes, pred_boxes, iou_threshold: float = 0.5):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return [], list(range(len(gt_boxes))), list(range(len(pred_boxes)))

    cost_matrix = np.zeros((len(gt_boxes), len(pred_boxes)))
    for i, gt_box in enumerate(gt_boxes):
        for j, pred_box in enumerate(pred_boxes):
            cost_matrix[i, j] = 1.0 - calculate_iou(gt_box, pred_box)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches = []
    matched_gt = set()
    matched_pred = set()
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] < (1.0 - iou_threshold):
            matches.append((i, j))
            matched_gt.add(i)
            matched_pred.add(j)
    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in matched_gt]
    unmatched_pred = [j for j in range(len(pred_boxes)) if j not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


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
    model_path: str,
    device: str = "auto",
    tracker: str = "bytetrack.yaml",
) -> Dict[str, float]:
    """Evaluate MOTA, MOTP, and IDF1 using two independent YOLO trackers (persist=True).

    Uses separate tracker instances for high-quality reference vs compressed
    streams so tracker states never cross-contaminate, and maps persistent
    GT track IDs -> predicted track IDs across the full sequence to count real
    ID switches.
    """
    dev = get_device(device)
    gt_tracker = YOLO(model_path, verbose=False)
    pred_tracker = YOLO(model_path, verbose=False)
    person_cls = detect_person_class_id(gt_tracker)

    total_gt = 0
    total_pred = 0
    total_matches = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    all_ious: List[float] = []
    # Track last matched pred_id for each gt_id to detect genuine ID switches
    last_gt_to_pred: Dict[int, int] = {}
    # Pairwise co-occurrence counts for global IDF1 assignment
    pair_counts: Dict[tuple, int] = {}

    for gt_chunk, pred_chunk in tqdm(
        zip(high_quality_chunks, low_quality_chunks),
        total=min(len(high_quality_chunks), len(low_quality_chunks)),
        desc="tracking",
    ):
        gt_frames = load_video(gt_chunk)
        pred_frames = load_video(pred_chunk)
        n_frames = min(len(gt_frames), len(pred_frames))
        for gt_frame, pred_frame in zip(gt_frames[:n_frames], pred_frames[:n_frames]):
            gt_res = gt_tracker.track(
                gt_frame, persist=True, tracker=tracker, classes=[person_cls], device=dev, verbose=False
            )
            pred_res = pred_tracker.track(
                pred_frame, persist=True, tracker=tracker, classes=[person_cls], device=dev, verbose=False
            )

            gt_b = gt_res[0].boxes
            pr_b = pred_res[0].boxes
            gt_boxes = gt_b.xyxy.cpu().numpy() if (gt_b is not None and len(gt_b) > 0) else np.empty((0, 4))
            pred_boxes = pr_b.xyxy.cpu().numpy() if (pr_b is not None and len(pr_b) > 0) else np.empty((0, 4))
            gt_ids = (
                gt_b.id.cpu().numpy().astype(int)
                if (gt_b is not None and gt_b.id is not None)
                else -(np.arange(len(gt_boxes), dtype=int) + 1)
            )
            pred_ids = (
                pr_b.id.cpu().numpy().astype(int)
                if (pr_b is not None and pr_b.id is not None)
                else -(np.arange(len(pred_boxes), dtype=int) + 1)
            )

            if len(gt_boxes) == 0 and len(pred_boxes) == 0:
                continue

            matches, unmatched_gt, unmatched_pred = match_detections(gt_boxes, pred_boxes)
            total_gt += len(gt_boxes)
            total_pred += len(pred_boxes)
            total_matches += len(matches)
            total_fp += len(unmatched_pred)
            total_fn += len(unmatched_gt)

            for gi, pi in matches:
                all_ious.append(calculate_iou(gt_boxes[gi], pred_boxes[pi]))
                gid = int(gt_ids[gi])
                pid = int(pred_ids[pi])
                if gid >= 0 and pid >= 0:
                    if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                        total_idsw += 1
                    last_gt_to_pred[gid] = pid
                    pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1

    if total_gt == 0:
        return {
            "mota": float("nan"),
            "motp": float("nan"),
            "idf1": float("nan"),
            "num_gt": 0,
            "num_pred": 0,
            "num_matches": 0,
            "num_false_positives": 0,
            "num_false_negatives": 0,
            "id_switches": 0,
        }

    mota = 1.0 - (total_fp + total_fn + total_idsw) / max(total_gt, 1)
    motp = float(np.mean(all_ious)) if all_ious else 0.0

    # Global optimal bipartite matching for IDTP -> exact IDF1
    unique_gids = sorted({k[0] for k in pair_counts})
    unique_pids = sorted({k[1] for k in pair_counts})
    if unique_gids and unique_pids:
        gid_idx = {g: i for i, g in enumerate(unique_gids)}
        pid_idx = {p: j for j, p in enumerate(unique_pids)}
        mat = np.zeros((len(unique_gids), len(unique_pids)), dtype=np.float64)
        for (g, p), cnt in pair_counts.items():
            mat[gid_idx[g], pid_idx[p]] = cnt
        r_ind, c_ind = linear_sum_assignment(-mat)
        idtp = float(mat[r_ind, c_ind].sum())
    else:
        idtp = 0.0
    idf1 = (2.0 * idtp) / max(total_gt + total_pred, 1)

    return {
        "mota": float(mota),
        "motp": float(motp),
        "idf1": float(idf1),
        "num_gt": int(total_gt),
        "num_pred": int(total_pred),
        "num_matches": int(total_matches),
        "num_false_positives": int(total_fp),
        "num_false_negatives": int(total_fn),
        "id_switches": int(total_idsw),
    }


def write_results_to_file(results, sequences, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        f.write("Tracking Quality Analysis Results\n")
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        for seq_name in sequences:
            f.write(f"Sequence: {seq_name}\n" + "-" * 40 + "\n")
            for method in ("ours", "accmpeg", "uniqp", "aq"):
                if seq_name in results[method]:
                    m = results[method][seq_name]
                    f.write(
                        f"  {method.upper():8s}: MOTA={m['mota']:.4f} MOTP={m['motp']:.4f} "
                        f"IDF1={m['idf1']:.4f} IDSW={m['id_switches']}\n"
                    )
            f.write("\n")


def main(argv: Optional[List[str]] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
    parser = argparse.ArgumentParser(description="Evaluate MOT17 tracking quality (Table 10)")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--detector", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--video-dir", type=str, default=None)
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    model_path = resolve_mot_detector(args.detector)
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
            print(f"[tracking] No QP25 reference chunks for {seq_name} in {high_quality_base}")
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
            m = analyze_video_chunks(hq_chunks, chunks, model_path, device=args.device)
            results[method][seq_name] = m
            print(
                f"[tracking][{seq_name}][{method}] MOTA={m['mota']:.4f} "
                f"MOTP={m['motp']:.4f} IDF1={m['idf1']:.4f} IDSW={m['id_switches']}"
            )

    out_file = (
        Path(args.output_file)
        if args.output_file
        else (get_output_dir() / f"tracking_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    )
    write_results_to_file(results, args.seqs, out_file)
    return results


if __name__ == "__main__":
    main()
