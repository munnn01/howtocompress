from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics import YOLO

from src.dataset.dataloader import VisDroneDataset, collate_fn
from src.model.am_model import AccMpeg
from src.utils import cals, image_ops, metrics
from src.utils.paths import (
    VISDRONE_VAL_SEQS,
    get_data_dir,
    get_device,
    get_output_dir,
    parse_gpu_index,
)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate AccMPEG on VisDrone")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--detector", type=str, default="yolov8m.pt")
    parser.add_argument("--choices", type=int, default=2)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--encoder", type=str, default="auto")
    args = parser.parse_args(argv)

    device = get_device(args.device)
    gpu_idx = parse_gpu_index(device)
    resize_factor = 4

    model = AccMpeg(1088 // 16, 1920 // 16, choices=args.choices)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.to(device).eval()

    inferencer = YOLO(args.detector, verbose=False).to(device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    results_root = (
        Path(args.output_dir) if args.output_dir else (get_output_dir() / "results" / "visdrone")
    )
    results_root.mkdir(parents=True, exist_ok=True)

    dataset = VisDroneDataset(
        dataset_dir=str(data_root / "VisDrone2019-VID-val"),
        reference_dir=str(data_root / "VisDroneH264"),
        yuv_dir=str(data_root / "VisDroneYUV"),
        resize_factor=resize_factor,
        seq_names=args.seqs,
        encoder_backend=args.encoder,
    )

    for seq in args.seqs:
        r = results_root / f"eval30-45-accmpeg-{seq}-h264.txt"
        rd = results_root / f"decisions30-45-accmpeg-{seq}-h264.txt"
        dataset.load_sequence(seq)
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn, shuffle=False)
        height = dataset.curr_seq_property["height"]
        width = dataset.curr_seq_property["width"]
        mb_w, mb_h = cals.macroblocks_wh(width, height)
        resizer = image_ops.resize_img_tensor((mb_h * resize_factor, mb_w * resize_factor))

        mAPs, mAPs_gt, frames_size, times, decisions = [], [], [], [], []
        for images, labels, indices in tqdm(dataloader, desc=f"{seq} accmpeg val"):
            images = images.to(device)
            start_time = time.perf_counter()
            with torch.no_grad():
                _, _, selections = model(resizer(images))
            times.append(time.perf_counter() - start_time)

            targets = inferencer.predict(images.flip(1), classes=[0, 2], verbose=False)
            targets = [metrics.normalize_detections(d, (width, height)) for d in metrics.yolo2sv(targets)]
            decisions.extend([[lv for _, lv in sel] for sel in selections])

            compressed_images, sizes, _ = dataset.enc_and_ret_val(
                indices, selections, gpu_idx, qmin=31, qmax=40
            )
            compressed_images = compressed_images.to(device)
            preds = inferencer.predict(compressed_images.flip(1), classes=[0, 2], verbose=False)
            preds = [metrics.normalize_detections(d, (width, height)) for d in metrics.yolo2sv(preds)]

            frames_size.extend(sizes)
            mAPs_gt.append(metrics.compute_map_result(preds, targets))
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
