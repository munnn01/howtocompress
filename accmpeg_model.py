from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForImageClassification, YolosForObjectDetection

from src.utils import image_ops, load
from src.utils.paths import MOT17_SEQS, get_data_dir, get_device

DATASET = list(MOT17_SEQS)


class AccMpeg(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.model = AutoModelForImageClassification.from_pretrained(
            "google/mobilenet_v2_1.0_224"
        )
        self.model.classifier = nn.Linear(1280, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.model(x)
        return F.softmax(output.logits, dim=-1)


class Inferencer(nn.Module):
    def __init__(self):
        super().__init__()
        self.preprocessor = image_ops.detr_transform_fn()
        self.model = YolosForObjectDetection.from_pretrained("hustvl/yolos-tiny")

    def forward(self, x: torch.Tensor, resize_factor: int = 4):
        h, w = x.shape[2], x.shape[3]
        x = F.interpolate(x, (h // resize_factor, w // resize_factor))
        return self.model(x)


def get_accgrad(
    high_quality_path: str,
    low_quality_path: str,
    tgt_path: str,
    threshold: float = 0.6,
    device: Optional[str] = None,
) -> str:
    """Compute offline AccMPEG AccGrad binary macroblock importance masks."""
    dev = get_device(device)
    model = Inferencer().to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hq_images = [
        os.path.join(high_quality_path, img)
        for img in sorted(os.listdir(high_quality_path))
        if img.lower().endswith((".h264", ".mp4", ".jpg", ".png"))
    ]
    lq_images = [
        os.path.join(low_quality_path, img)
        for img in sorted(os.listdir(low_quality_path))
        if img.lower().endswith((".h264", ".mp4", ".jpg", ".png"))
    ]
    assert len(hq_images) == len(lq_images) and len(hq_images) > 0, (
        f"Mismatched or empty HQ ({len(hq_images)}) / LQ ({len(lq_images)}) dirs"
    )

    tgt_accgrad = []
    for hq_img_p, lq_img_p in tqdm(
        zip(hq_images, lq_images), total=len(hq_images), desc=f"AccGrad:{os.path.basename(tgt_path)}"
    ):
        hq_img = image_ops.cv2pil(image_ops.wrap_img(load.load_h264_training(hq_img_p)))
        hq_t = model.preprocessor(hq_img).unsqueeze(0).to(dev)
        h, w = hq_t.shape[2], hq_t.shape[3]

        lq_img = image_ops.cv2pil(image_ops.wrap_img(load.load_h264_training(lq_img_p)))
        lq_t = model.preprocessor(lq_img).unsqueeze(0).to(dev).requires_grad_(True)

        with torch.no_grad():
            output_hq = model(hq_t)
        output_lq = model(lq_t)
        loss = F.mse_loss(output_lq.logits, output_hq.logits, reduction="sum")
        loss.backward()

        accgrad = F.interpolate(lq_t.grad.abs(), size=(h // 16, w // 16))
        accgrad = torch.max(accgrad, dim=1).values.flatten()
        th = torch.quantile(accgrad, float(threshold)).item()
        mask = (accgrad > th).to(torch.int)
        tgt_accgrad.append(mask.cpu().numpy().tolist())

    tgt = np.asarray(tgt_accgrad, dtype=np.int32)
    os.makedirs(os.path.dirname(tgt_path) or ".", exist_ok=True)
    np.savetxt(tgt_path, tgt, fmt="%d")
    zero_ratio = (tgt.size - np.count_nonzero(tgt)) / max(tgt.size, 1)
    print(f"[AccGrad] saved {tgt_path} shape={tgt.shape} zero_ratio={zero_ratio:.3f}")
    return tgt_path


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate AccMPEG AccGrad ground-truth masks")
    parser.add_argument("--seqs", nargs="+", default=DATASET)
    parser.add_argument("--h264-dir", type=str, default=None, help="MOT17DetH264 root")
    parser.add_argument("--output-dir", type=str, default=None, help="accmpeg_gt output root")
    parser.add_argument("--quantile", type=float, default=0.6)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    data_root = get_data_dir()
    h264_root = Path(args.h264_dir) if args.h264_dir else (data_root / "MOT17DetH264")
    out_root = Path(args.output_dir) if args.output_dir else (data_root / "accmpeg_gt")
    out_root.mkdir(parents=True, exist_ok=True)

    for seq in args.seqs:
        hq_dir = h264_root / seq / "30"
        lq_dir = h264_root / seq / "45"
        tgt = out_root / f"{seq}-{args.quantile}q.txt"
        get_accgrad(str(hq_dir), str(lq_dir), str(tgt), threshold=args.quantile, device=args.device)


if __name__ == "__main__":
    main()
