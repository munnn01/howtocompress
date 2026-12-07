from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.utils.paths import MOT17_SEQS, get_data_dir, get_output_dir, get_system_ffprobe


def probe_bitrate_bps(file_path: Path) -> float:
    """Measure video stream bitrate in bits/sec using ffprobe (with filesize fallback)."""
    ffprobe = get_system_ffprobe()
    res = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=bit_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    val = res.stdout.strip()
    if res.returncode == 0 and val.isdigit():
        return float(int(val))
    # Fallback via format duration
    res2 = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=bit_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return float(int(res2.stdout.strip()))


def compute_sequence_bitrates_mbps(
    seq: str, video_root: Path, uni_root: Path
) -> Dict[str, Optional[float]]:
    vid_dir = video_root / seq
    uni_dir = uni_root / seq
    groups = {
        "uni": sorted(uni_dir.glob("uni-*.mp4")) if uni_dir.is_dir() else [],
        "aq": sorted(uni_dir.glob("aq-*.mp4")) if uni_dir.is_dir() else [],
        "accmpeg": sorted(vid_dir.glob("h264-accmpeg-*.mp4")) if vid_dir.is_dir() else [],
        "ours": sorted(vid_dir.glob("h264-ours-*.mp4")) if vid_dir.is_dir() else [],
    }
    out: Dict[str, Optional[float]] = {}
    for name, files in groups.items():
        if not files:
            out[name] = None
        else:
            out[name] = float(np.mean([probe_bitrate_bps(f) for f in files]) / 1e6)
    return out


def main(argv: Optional[List[str]] = None) -> Dict[str, Dict[str, Optional[float]]]:
    parser = argparse.ArgumentParser(description="Compute MOT17 chunk bitrates (Table 3)")
    parser.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--video-dir", type=str, default=None)
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    video_root = Path(args.video_dir) if args.video_dir else (get_output_dir() / "video-result")
    uni_root = data_root / "UNI30CHUNK"

    results = {}
    for seq in args.seqs:
        res = compute_sequence_bitrates_mbps(seq, video_root, uni_root)
        results[seq] = res
        print(seq)
        for k in ("uni", "aq", "accmpeg", "ours"):
            if res[k] is not None:
                print(f"  bitrate of {k:8s}: {res[k]:.3f} Mbps ({res[k] * 1e3:.2f} Kbps)")
    return results


if __name__ == "__main__":
    main()
