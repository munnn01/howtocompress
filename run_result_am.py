from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional

import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics import YOLO

from src.dataset.dataloader import MOTDataset, collate_fn
from src.model.am_model import AccMpeg
from src.utils import cals, image_ops, metrics
from src.utils.paths import (
    detect_person_class_id,
    get_data_dir,
    get_device,
    get_output_dir,
    parse_gpu_index,
    resolve_mot_detector,
)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate AccMPEG on MOT17 frames")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--detector", type=str, default=None)
    parser.add_argument("--choices", type=int, default=2)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--encoder", type=str, default="auto")
    parser.add_argument("--save-frames", action="store_true")
    args = parser.parse_args(argv)

    device = get_device(args.device)
    gpu_idx = parse_gpu_index(device)
    resize_factor = 4

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    results_root = Path(args.output_dir) if args.output_dir else (get_output_dir() / "results")
    results_root.mkdir(parents=True, exist_ok=True)
    r = results_root / f"eval30-45-accmpeg-{args.dataset}-m.txt"
    rd = results_root / f"decisions30-45-accmpeg-{args.dataset}-m.txt"

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)

    dataset = MOTDataset(
        dataset_dir=str(data_root / "MOT17Det" / "train"),
        reference_dir=str(data_root / "detections"),
        yuv_dir=str(data_root / "MOT17DetYUV"),
        resize_factor=resize_factor,
        seq_names=[args.dataset],
        remap_class_id=person_cls,
        encoder_backend=args.encoder,
    )
    dataset.load_sequence(args.dataset)
    height = dataset.curr_seq_property["height"]
    width = dataset.curr_seq_property["width"]
    mb_w, mb_h = cals.macroblocks_wh(width, height)

    model = AccMpeg(mb_h, mb_w, choices=args.choices)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.to(device).eval()

    dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn, shuffle=False)
    resizer = image_ops.resize_img_tensor((mb_h * resize_factor, mb_w * resize_factor))

    mAPs, mAPs_gt, frames_size, times, decisions = [], [], [], [], []
    for count, (images, labels, indices) in enumerate(
        tqdm(dataloader, desc=f"{args.dataset} accmpeg val"), start=1
    ):
        images = images.to(device)
        resize_images = resizer(images)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.no_grad():
            ems_map_indices, ems_map_v, selections = model(resize_images)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start_time)

        targets = inferencer.predict(images.flip(1), classes=[person_cls], verbose=False)
        targets = [metrics.normalize_detections(d, (width, height)) for d in metrics.yolo2sv(targets)]

        decisions.extend([[lv for _, lv in sel] for sel in selections])
        compressed_images, sizes, enc_frames = dataset.enc_and_ret_val(
            indices, selections, gpu_idx, qmin=31, qmax=40
        )
        if args.save_frames:
            frame_dir = results_root / args.dataset
            frame_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(frame_dir / f"{count:06d}-accmpeg.png"), enc_frames[0])

        compressed_images = compressed_images.to(device)
        preds = inferencer.predict(compressed_images.flip(1), classes=[person_cls], verbose=False)
        preds = [metrics.normalize_detections(d, (width, height)) for d in metrics.yolo2sv(preds)]

        frames_size.extend(sizes)
        mAPs_gt.append(metrics.compute_map_result(targets, labels))
        mAPs.append(metrics.compute_map_result(preds, labels))

    with open(r, "w") as f:
        for mAP, mAP_gt, frame_size, t in zip(mAPs, mAPs_gt, frames_size, times):
            f.write(
                f"{mAP.map50_95},{mAP.map75},{mAP.map50},"
                f"{mAP_gt.map50_95},{mAP_gt.map75},{mAP_gt.map50},{frame_size},{t}\n"
            )
    with open(rd, "w") as f:
        for decision in decisions:
            f.write(",".join(map(str, decision)) + "\n")


if __name__ == "__main__":
    main()
