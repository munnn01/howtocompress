from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from reproduce.compute_result.get_bitrate import probe_bitrate_bps
from src.utils.paths import VISDRONE_VAL_SEQS, get_data_dir, get_output_dir


def compute_visdrone_bitrates_mbps(
    seqs: List[str], results_dir: Path, uniqp_dir: Path
) -> Dict[str, Dict[str, Optional[float]]]:
    all_res: Dict[str, Dict[str, Optional[float]]] = {}
    for seq in seqs:
        r_dir = results_dir / seq
        u_dir = uniqp_dir / f"{seq}_resized"
        groups = {
            "uni": sorted(u_dir.glob("uni-*.mp4")) if u_dir.is_dir() else [],
            "aq": sorted(u_dir.glob("aq-*.mp4")) if u_dir.is_dir() else [],
            "accmpeg": sorted(r_dir.glob("accmpeg_chunk_*.mp4")) if r_dir.is_dir() else [],
            "ours": sorted(r_dir.glob("ours_chunk_*.mp4")) if r_dir.is_dir() else [],
        }
        seq_res: Dict[str, Optional[float]] = {}
        for k, files in groups.items():
            seq_res[k] = float(np.mean([probe_bitrate_bps(f) for f in files]) / 1e6) if files else None
        all_res[seq] = seq_res
    return all_res


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compute VisDrone chunk bitrates (Table 3)")
    parser.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args(argv)

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    results_dir = Path(args.results_dir) if args.results_dir else (get_output_dir() / "results" / "visdrone")
    uniqp_dir = data_root / "VisDrone-UNI30-MP4"

    res = compute_visdrone_bitrates_mbps(args.seqs, results_dir, uniqp_dir)
    for seq, d in res.items():
        print(f"\nDataset: {seq}")
        for k in ("uni", "aq", "accmpeg", "ours"):
            if d[k] is not None:
                print(f"  {k:8s}: {d[k]:.3f} Mbps")


if __name__ == "__main__":
    main()
