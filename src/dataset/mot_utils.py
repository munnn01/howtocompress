from __future__ import annotations

import configparser
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import supervision as sv
from tqdm import tqdm

from src.utils.metrics import normalize_detections


def parse_seqinfo(dir: str) -> configparser.SectionProxy:
    """Parse the seqinfo.ini file in a MOT sequence directory."""
    config = configparser.ConfigParser()
    seqinfo_file = os.path.join(dir, "seqinfo.ini")
    config.read(seqinfo_file)
    assert "Sequence" in config, f"parse {seqinfo_file} error"
    return config["Sequence"]


def parse_MOT(
    dir: str,
    origin_size: Tuple[int, int],
    tgt_obj_id: List[int],
    frame_num: int,
    filter: bool = False,
    remap_class_id: Optional[int] = None,
) -> List[sv.Detections]:
    """Parse MOT groundtruth annotations into normalized per-frame sv.Detections.

    Args:
        dir: directory of a MOT sequence containing gt/gt.txt
        origin_size: (width, height) of the sequence
        tgt_obj_id: list of MOT class IDs to keep (e.g. [1] for pedestrian)
        frame_num: total number of frames
        filter: if True, drop boxes partially outside the image
        remap_class_id: if provided, overwrite stored class_id (e.g. 0 for COCO/1-class YOLO)
    """
    gt_file = os.path.join(dir, "gt/gt.txt")
    ow, oh = origin_size
    boxes = [[sv.Detections.empty()] for _ in range(frame_num)]
    with open(gt_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fields = line.split(",")
            idx, class_idx = int(fields[0]), int(fields[7])
            x, y, w, h = (
                float(fields[2]),
                float(fields[3]),
                float(fields[4]),
                float(fields[5]),
            )
            if class_idx not in tgt_obj_id:
                continue
            if idx < 1 or idx > frame_num:
                continue
            if filter and (x < 0 or y < 0 or (x + w) > ow or (y + h) > oh):
                continue

            xtl = x
            ytl = y
            xrb = x + w
            yrb = y + h
            out_cls = int(remap_class_id) if remap_class_id is not None else class_idx

            detections = sv.Detections(
                xyxy=np.array([[xtl, ytl, xrb, yrb]], dtype=np.float32),
                class_id=np.array([out_cls], dtype=int),
                data={},
            )
            detections = normalize_detections(detections, (ow, oh))
            boxes[idx - 1].append(detections)
    boxes = [sv.Detections.merge(dets) for dets in boxes]
    assert (
        len(boxes) == frame_num
    ), f"parsing MOT groundtruth error, {len(boxes)} is different from {frame_num}"
    return boxes


def get_MOT_GT(
    src_dir: str,
    target_class: List[int],
    seq_names: Optional[Sequence[str]] = None,
    remap_class_id: Optional[int] = None,
) -> Dict[str, List[sv.Detections]]:
    """Load MOT groundtruth for sequences in src_dir.

    Safely skips non-directories, `*_resized` helper directories, and folders
    without `seqinfo.ini` / `gt/gt.txt`.
    """
    if seq_names is not None:
        sub_folders = list(seq_names)
    else:
        sub_folders = sorted(os.listdir(src_dir))

    results: Dict[str, List[sv.Detections]] = {}
    for sub_folder in tqdm(sub_folders, desc="get_MOT_gt"):
        if sub_folder.endswith("_resized"):
            continue
        seq_dir = os.path.join(src_dir, sub_folder)
        if not os.path.isdir(seq_dir):
            continue
        if not os.path.exists(os.path.join(seq_dir, "seqinfo.ini")):
            continue
        if not os.path.exists(os.path.join(seq_dir, "gt", "gt.txt")):
            continue
        seqinfo = parse_seqinfo(seq_dir)
        rs = (int(seqinfo["imWidth"]), int(seqinfo["imHeight"]))
        frame_num = int(seqinfo["seqLength"])
        gt_detections = parse_MOT(
            seq_dir,
            rs,
            target_class,
            frame_num,
            remap_class_id=remap_class_id,
        )
        results[sub_folder] = gt_detections
    return results
