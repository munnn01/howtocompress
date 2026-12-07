from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch

from src.utils import cals, image_ops, load
from src.utils.paths import MOT17_SEQS, get_data_dir, get_device, get_output_dir


def compute_post_compression_ssim(
    seq: str,
    ref_root: Path,
    uni30_root: Path,
    video_root: Path,
    device: str = "auto",
) -> Dict[str, Optional[float]]:
    """Compute Table 4 mean post-compression SSIM vs QP25 reference I-frames."""
    dev = get_device(device)
    transform = image_ops.vit_transform_fn()

    ref_dir = ref_root / seq
    uni30_dir = uni30_root / seq
    vid_dir = video_root / seq

    ref_files = sorted(ref_dir.glob("uni-*.mp4")) if ref_dir.is_dir() else []
    if not ref_files:
        return {"aq": None, "accmpeg": None, "ours": None}

    method_files = {
        "aq": sorted(uni30_dir.glob("aq-*.mp4")) if uni30_dir.is_dir() else [],
        "accmpeg": sorted(vid_dir.glob("h264-accmpeg-*.mp4")) if vid_dir.is_dir() else [],
        "ours": sorted(vid_dir.glob("h264-ours-*.mp4")) if vid_dir.is_dir() else [],
    }

    ref_tensors = [
        transform(image_ops.wrap_img(load.load_mp4_training(str(f)))) for f in ref_files
    ]
    out: Dict[str, Optional[float]] = {}
    for mname, mfiles in method_files.items():
        if not mfiles:
            out[mname] = None
            continue
        n = min(len(ref_tensors), len(mfiles))
        vals = []
        for i in range(n):
            r_t = ref_tensors[i].unsqueeze(0).to(dev)
            c_t = transform(image_ops.wrap_img(load.load_mp4_training(str(mfiles[i])))).unsqueeze(0).to(dev)
            ssim_diff, _ = cals.mb_ssim(c_t, r_t)
            vals.append(float(ssim_diff.mean().item()))
        out[mname] = float(sum(vals) / len(vals)) if vals else None
    return out


def main(argv: Optional[List[str]] = None) -> Dict[str, Dict[str, Optional[float]]]:
    parser = argparse.ArgumentParser(description="Compute Table 4 post-compression SSIM on MOT17")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--video-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    video_root = Path(args.video_dir) if args.video_dir else (get_output_dir() / "video-result")
    ref_root = data_root / "UNI25CHUNK"
    uni30_root = data_root / "UNI30CHUNK"

    all_res = {}
    for seq in args.seqs:
        res = compute_post_compression_ssim(seq, ref_root, uni30_root, video_root, device=args.device)
        all_res[seq] = res
        print(f"[SSIM][{seq}] aq={res['aq']} accmpeg={res['accmpeg']} ours={res['ours']}")
    return all_res


if __name__ == "__main__":
    main()
