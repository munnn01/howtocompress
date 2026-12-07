from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from src.utils.metrics import normalize_detections


def parse_VisDrone_GT(
    gt_file: str,
    origin_size: Tuple[int, int],
    tgt_obj_id: List[int],
    frame_num: int,
    filter: bool = False,
    target_size: Tuple[int, int] = (1920, 1080),
) -> List[sv.Detections]:
    """Parse VisDrone groundtruth into normalized per-frame sv.Detections."""
    ow, oh = origin_size
    tw, th = target_size
    scale_x = tw / float(ow)
    scale_y = th / float(oh)

    # Map VisDrone pedestrian (1) & people (2) to COCO person (0), car (4) -> COCO car (2)
    class_id_map = {1: 0, 2: 0, 4: 2}

    boxes = [[sv.Detections.empty()] for _ in range(frame_num)]

    with open(gt_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fields = line.split(",")
            frame_id = int(fields[0])
            if frame_id < 1 or frame_id > frame_num:
                continue
            visdrone_class_id = int(fields[7])
            class_id = class_id_map.get(visdrone_class_id, -1)
            if class_id not in tgt_obj_id:
                continue

            x = float(fields[2]) * scale_x
            y = float(fields[3]) * scale_y
            w = float(fields[4]) * scale_x
            h = float(fields[5]) * scale_y

            if filter and (x < 0 or y < 0 or (x + w) > tw or (y + h) > th):
                continue

            detections = sv.Detections(
                xyxy=np.array([[x, y, x + w, y + h]], dtype=np.float32),
                class_id=np.array([class_id], dtype=int),
                data={},
            )
            detections = normalize_detections(detections, (tw, th))
            boxes[frame_id - 1].append(detections)

    boxes = [sv.Detections.merge(dets) for dets in boxes]
    assert (
        len(boxes) == frame_num
    ), f"Parsing VisDrone groundtruth error, {len(boxes)} != {frame_num}"
    return boxes


def get_VisDrone_GT(
    src_dir: str,
    target_class: List[int],
    seq_names: Optional[Sequence[str]] = None,
) -> Dict[str, List[sv.Detections]]:
    """Load VisDrone groundtruth annotations, reading actual sequence dimensions."""
    annotations_dir = os.path.join(src_dir, "annotations")
    sequences_dir = os.path.join(src_dir, "sequences")

    results: Dict[str, List[sv.Detections]] = {}
    if not os.path.isdir(annotations_dir):
        return results

    annotation_files = sorted(
        f for f in os.listdir(annotations_dir) if f.endswith(".txt")
    )
    allowed = set(seq_names) if seq_names is not None else None

    for annotation_file in tqdm(annotation_files, desc="get_VisDrone_gt"):
        seq_name = os.path.splitext(annotation_file)[0]
        if allowed is not None and seq_name not in allowed:
            continue
        seq_dir = os.path.join(sequences_dir, seq_name)
        if not os.path.isdir(seq_dir):
            alt_dir = os.path.join(sequences_dir, f"{seq_name}_resized")
            if os.path.isdir(alt_dir):
                seq_dir = alt_dir
            else:
                continue
        gt_file = os.path.join(annotations_dir, annotation_file)
        jpgs = sorted(f for f in os.listdir(seq_dir) if f.lower().endswith(".jpg"))
        if not jpgs:
            continue
        first_img = cv2.imread(os.path.join(seq_dir, jpgs[0]))
        if first_img is not None:
            height, width = first_img.shape[:2]
        else:
            width, height = 1344, 756
        frame_num = len(jpgs)
        results[seq_name] = parse_VisDrone_GT(
            gt_file, (width, height), target_class, frame_num
        )

    return results
