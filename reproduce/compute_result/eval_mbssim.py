from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from src.utils import cals, image_ops, load
from src.utils.paths import MOT17_SEQS, get_data_dir, get_device, get_output_dir


def profile_sequence_pet(
    seq: str,
    high_quality_dir: Path,
    low_quality_dir: Path,
    device: str = "auto",
    num_frames: int = 1,
    roi_percentile: float = 0.90,
    bg_percentile: float = 0.50,
) -> Dict[str, Any]:
    """Compute Proxy Emphasis Thresholds (Algorithm 1) for a sequence."""
    dev = get_device(device)
    hq_files = sorted(
        p for p in high_quality_dir.iterdir()
        if p.suffix.lower() in (".h264", ".mp4", ".jpg", ".png")
    )[:num_frames]
    lq_files = sorted(
        p for p in low_quality_dir.iterdir()
        if p.suffix.lower() in (".h264", ".mp4", ".jpg", ".png")
    )[:num_frames]
    assert len(hq_files) > 0 and len(hq_files) == len(lq_files), (
        f"Missing or mismatched frames in {high_quality_dir} / {low_quality_dir}"
    )

    transform = image_ops.vit_transform_fn()
    ref_list, comp_list = [], []
    for hq_f, lq_f in zip(hq_files, lq_files):
        ref_list.append(transform(image_ops.wrap_img(load.load_h264_training(str(hq_f)))))
        comp_list.append(transform(image_ops.wrap_img(load.load_h264_training(str(lq_f)))))

    ref = torch.stack(ref_list).to(dev)
    comp = torch.stack(comp_list).to(dev)
    ssim_diff, ssim_loss = cals.mb_ssim(comp, ref)
    flat = ssim_diff.reshape(-1)
    q_roi = float(torch.quantile(flat, roi_percentile).item())
    q_bg = float(torch.quantile(flat, bg_percentile).item())

    return {
        "seq": seq,
        "num_frames": len(hq_files),
        "threshold_inside": round(q_roi, 4),
        "threshold_outside": round(q_bg, 4),
        "mean_mb_ssim": round(float(flat.mean().item()), 4),
        "quantiles": {
            f"p{int(q * 100)}": round(float(torch.quantile(flat, q).item()), 4)
            for q in (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
        },
    }


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Profile PET SSIM thresholds (Algorithm 1)")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--low-qp", type=int, default=45)
    parser.add_argument("--high-qp", type=int, default=30)
    parser.add_argument("--num-frames", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    h264_root = data_root / "MOT17DetH264"
    results: Dict[str, Any] = {}
    for seq in args.seqs:
        hq_dir = h264_root / seq / str(args.high_qp)
        if not hq_dir.is_dir():
            hq_dir = data_root / "MOT17Det" / "train" / seq / "img1"
        lq_dir = h264_root / seq / str(args.low_qp)
        res = profile_sequence_pet(
            seq, hq_dir, lq_dir, device=args.device, num_frames=args.num_frames
        )
        results[seq] = res
        print(
            f"[PET][{seq}] inside(p90)={res['threshold_inside']:.4f} "
            f"outside(p50)={res['threshold_outside']:.4f} mean={res['mean_mb_ssim']:.4f}"
        )

    out_path = Path(args.output_json) if args.output_json else (get_output_dir() / "pet_thresholds.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    main()
