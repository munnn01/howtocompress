"""Centralized path, device, encoder, and detector configuration helpers.

All paths can be overridden via environment variables:
  HOW2COMPRESS_ROOT    - Repository root (default: auto-detected from this file)
  HOW2COMPRESS_DATA    - Dataset root (default: /content/dataset if present, else <ROOT>/data)
  MYH264_DIR           - Custom myh264 install root (default: /myh264)
  PRETRAINED_DIR       - Pretrained/trained weights root (default: /content/pretrained if present, else <ROOT>/pretrained)
  OUTPUT_DIR           - Outputs/results/video-result root (default: <ROOT>/outputs)
  HOW2COMPRESS_ENCODER - Encoder backend: 'auto' (default), 'myh264', or 'nvenc'
  HOW2COMPRESS_WORKERS - Parallel CPU workers for myh264 encoding (default: min(cpu_count, 12))
"""

from __future__ import annotations

import ctypes.util
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

# Avoid slow Colab vault HF_TOKEN lookup warnings for public HF models.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

# Paper Sec. 6.1 & Appendix A.2 aligned QP mapping for the 5 emphasis levels.
PAPER_QP_MAPPING = {0: 45, 1: 43, 2: 37, 3: 34, 4: 30}
MOT17_SEQS = [
    "MOT17-02",
    "MOT17-04",
    "MOT17-09",
    "MOT17-10",
    "MOT17-11",
    "MOT17-13",
]
VISDRONE_VAL_SEQS = [
    "uav0000086_00000_v",
    "uav0000117_02622_v",
    "uav0000137_00458_v",
    "uav0000182_00000_v",
    "uav0000268_05773_v",
    "uav0000305_00000_v",
    "uav0000339_00001_v",
]


def get_repo_root() -> Path:
    env = os.environ.get("HOW2COMPRESS_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2]


def get_data_dir() -> Path:
    env = os.environ.get("HOW2COMPRESS_DATA")
    if env:
        return Path(env)
    colab_data = Path("/content/dataset")
    if colab_data.is_dir():
        return colab_data
    local_data = get_repo_root() / "data"
    if local_data.is_dir() or os.name == "nt":
        return local_data
    return colab_data


def get_myh264_dir() -> Path:
    return Path(os.environ.get("MYH264_DIR", "/myh264"))


def get_myh264_ffmpeg() -> str:
    myh264_dir = get_myh264_dir()
    candidates = [
        myh264_dir / "bin" / "ffmpeg",
        myh264_dir / "ffmpeg",
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return str(candidates[0])


def get_system_ffmpeg() -> str:
    return os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"


def get_system_ffprobe() -> str:
    return os.environ.get("FFPROBE_BIN") or shutil.which("ffprobe") or "ffprobe"


def get_pretrained_dir() -> Path:
    env = os.environ.get("PRETRAINED_DIR")
    if env:
        return Path(env)
    colab_pre = Path("/content/pretrained")
    if colab_pre.is_dir():
        return colab_pre
    return get_repo_root() / "pretrained"


def get_output_dir() -> Path:
    env = os.environ.get("OUTPUT_DIR")
    if env:
        return Path(env)
    return get_repo_root() / "outputs"


def get_scratch_dir() -> str:
    env = os.environ.get("HOW2COMPRESS_SCRATCH")
    if env:
        os.makedirs(env, exist_ok=True)
        return env
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return str(shm)
    # Keep local scratch strictly inside the workspace (never Windows C: %TEMP%).
    local_tmp = get_repo_root() / ".tmp"
    local_tmp.mkdir(parents=True, exist_ok=True)
    return str(local_tmp)


def get_encoder_workers(default_cap: int = 12) -> int:
    env = os.environ.get("HOW2COMPRESS_WORKERS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return max(1, min(os.cpu_count() or 4, default_cap))


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_device(preferred: Optional[str] = None) -> str:
    """Resolve a safe PyTorch device string (never fails on missing cuda:1)."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    num_gpus = torch.cuda.device_count()
    if preferred is None or preferred == "auto":
        return "cuda:0"
    if isinstance(preferred, int):
        idx = preferred if 0 <= preferred < num_gpus else 0
        return f"cuda:{idx}"
    pref = str(preferred).strip()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda:0"
    if pref.startswith("cuda:"):
        try:
            idx = int(pref.split(":", 1)[1])
        except ValueError:
            return "cuda:0"
        if 0 <= idx < num_gpus:
            return f"cuda:{idx}"
        return "cuda:0"
    return "cuda:0"


def parse_gpu_index(device: int | str | None) -> int:
    """Convert int or 'cuda:N' device spec to an integer GPU index."""
    if device is None:
        return 0
    if isinstance(device, int):
        return max(0, device)
    s = str(device).strip()
    if s.startswith("cuda:"):
        s = s.split(":", 1)[1]
    try:
        return max(0, int(s))
    except ValueError:
        return 0


@lru_cache(maxsize=1)
def nvenc_available() -> bool:
    """Detect whether NVIDIA NVENC hardware encoding is usable on this host.

    Data-center GPUs such as A100/H100/H200 lack NVENC hardware engines and do
    not ship libnvidia-encode.so.
    """
    forced = os.environ.get("HOW2COMPRESS_ENCODER", "auto").strip().lower()
    if forced == "myh264" or forced == "libx264" or forced == "cpu":
        return False
    if forced == "nvenc":
        return True

    tool_path = get_repo_root() / "src" / "tools" / "AppEncCudaEM"
    if not tool_path.exists() or os.name == "nt":
        return False

    # Check libnvidia-encode presence
    has_lib = ctypes.util.find_library("nvidia-encode") is not None
    if not has_lib:
        for candidate in (
            "/usr/lib/x86_64-linux-gnu/libnvidia-encode.so.1",
            "/usr/lib/x86_64-linux-gnu/libnvidia-encode.so",
            "/usr/lib64/libnvidia-encode.so.1",
            "/usr/local/nvidia/lib64/libnvidia-encode.so.1",
        ):
            if os.path.exists(candidate):
                has_lib = True
                break
    if not has_lib:
        return False

    # Known GPUs without NVENC hardware
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        name = torch.cuda.get_device_name(0).upper()
        for no_nvenc in ("A100", "A30", "H100", "H200", "B100", "B200", "V100", "P100"):
            if no_nvenc in name:
                return False
    except Exception:
        return False

    return True


def resolve_encoder_backend(requested: str = "auto") -> str:
    req = (requested or os.environ.get("HOW2COMPRESS_ENCODER", "auto")).strip().lower()
    if req in ("myh264", "libx264", "cpu"):
        return "myh264"
    if req == "nvenc":
        return "nvenc"
    return "nvenc" if nvenc_available() else "myh264"


def resolve_pretrained_weight(name_or_path: str) -> str:
    """Resolve a pretrained/stock weight against explicit path, PRETRAINED_DIR, or <repo>/pretrained."""
    if os.path.exists(name_or_path):
        return name_or_path
    for base in (get_pretrained_dir(), get_repo_root() / "pretrained"):
        cand = base / name_or_path
        if cand.exists():
            return str(cand)
    return name_or_path


def resolve_mot_detector(explicit_path: Optional[str] = None) -> str:
    """Locate a MOT17 YOLO detector checkpoint, falling back to yolov8m.pt."""
    if explicit_path:
        resolved = resolve_pretrained_weight(explicit_path)
        if os.path.exists(resolved):
            return resolved
    pre = get_pretrained_dir()
    candidates = [
        pre / "best_MOT_1920.pt",
        pre / "mot17-m.pt",
        pre / "mot17_yolov8m.pt",
        pre / "mot17_yolov8x.pt",
        get_repo_root() / "pretrained" / "best_MOT_1920.pt",
        get_repo_root() / "pretrained" / "mot17-m.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return resolve_pretrained_weight(explicit_path or "yolov8m.pt")


def detect_person_class_id(yolo_model: Any) -> int:
    """Return the class index for pedestrian/person in an Ultralytics YOLO model.

    Custom MOT17 multi-class models may use class 1 ('pedestrian'), whereas
    single-class MOT17 fine-tunes and COCO pretrained models use class 0
    ('person' / 'pedestrian').
    """
    names = getattr(yolo_model, "names", None)
    if isinstance(names, dict):
        # Prefer exact match for 'pedestrian' or 'person'
        for k, v in names.items():
            if str(v).strip().lower() in ("pedestrian", "person"):
                return int(k)
    elif isinstance(names, (list, tuple)):
        for i, v in enumerate(names):
            if str(v).strip().lower() in ("pedestrian", "person"):
                return int(i)
    return 0
