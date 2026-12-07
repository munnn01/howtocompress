from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from calflops import calculate_flops

from src.model.am_model import AccMpeg
from src.model.hgmodel import MobileVitV2, SegformerEA
from src.utils import cals
from src.utils.paths import get_device, get_output_dir

RESOLUTIONS = [
    ("480p", 640, 480),
    ("720p", 1280, 720),
    ("900p", 1600, 900),
    ("1080p", 1920, 1080),
]


def benchmark_model(
    model_name: str,
    width: int,
    height: int,
    device: str,
    resize_factor: int = 4,
    warmup: int = 20,
    runs: int = 100,
) -> Dict[str, Any]:
    mb_w, mb_h = cals.macroblocks_wh(width, height)
    if model_name == "how2compress":
        model = MobileVitV2()
        model.set_output_size((mb_h, mb_w))
    elif model_name == "segformer":
        model = SegformerEA()
        model.set_output_size((mb_h, mb_w))
    elif model_name == "accmpeg":
        model = AccMpeg(mb_h, mb_w, choices=2)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model.to(device).eval()
    input_shape = (1, 3, mb_h * resize_factor, mb_w * resize_factor)

    flops, macs, params = calculate_flops(
        model=model,
        input_shape=input_shape,
        output_as_string=False,
        print_results=False,
        print_detailed=False,
    )
    gflops = float(flops) / 1e9
    gmacs = float(macs) / 1e9
    macs_per_pixel = float(macs) / float(width * height)

    input_tensor = torch.randn(*input_shape, device=device)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(warmup):
            model(input_tensor)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        peak_mem_mb = float(torch.cuda.max_memory_allocated(device)) / (1024**2)
    else:
        peak_mem_mb = 0.0

    times_ms = []
    with torch.no_grad():
        for _ in range(runs):
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            model(input_tensor)
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": model_name,
        "resolution": f"{width}x{height}",
        "input_shape": list(input_shape),
        "gflops": round(gflops, 4),
        "gmacs": round(gmacs, 4),
        "macs_per_pixel": round(macs_per_pixel, 2),
        "params_m": round(float(params) / 1e6, 4),
        "peak_gpu_mem_mb": round(peak_mem_mb, 2),
        "latency_ms_mean": round(float(np.mean(times_ms)), 3),
        "latency_ms_std": round(float(np.std(times_ms)), 3),
    }


def main(argv: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    parser = argparse.ArgumentParser(description="Benchmark FLOPs, MACs, VRAM, and latency")
    parser.add_argument(
        "--models", nargs="+", default=["how2compress", "accmpeg", "segformer"]
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args(argv)

    device = get_device(args.device)
    results = []
    for m in args.models:
        for label, w, h in RESOLUTIONS:
            res = benchmark_model(m, w, h, device)
            res["res_label"] = label
            results.append(res)
            print(
                f"[{m:12s}][{label:5s}] GFLOPs={res['gflops']:.2f} GMACs={res['gmacs']:.2f} "
                f"MACs/px={res['macs_per_pixel']:.1f} Params={res['params_m']:.2f}M "
                f"VRAM={res['peak_gpu_mem_mb']:.1f}MB Lat={res['latency_ms_mean']:.2f}+/-{res['latency_ms_std']:.2f}ms"
            )

    out_path = (
        Path(args.output_json)
        if args.output_json
        else (get_output_dir() / "overhead_flops.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    main()
