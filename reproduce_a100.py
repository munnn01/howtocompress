#!/usr/bin/env python3
"""End-to-end A100 reproduction entrypoint for How2Compress (ACM MM 2025).

Subcommands:
  prepare-mot17       Prepare MOT17 1-frame YUVs, QP30/45 H.264, and QP25/QP30 Uni & AQ chunks
  train-detector      Fine-tune YOLOv8m/x on MOT17Det QP25 frames (App. A.4) if weights absent
  profile-pet         Compute Proxy Emphasis Thresholds (Algorithm 1) per sequence
  train-h2c           Train How2Compress EA model(s) on MOT17 via parallel CPU myh264
  train-accmpeg       Compute AccGrad labels and train AccMPEG baseline(s) on MOT17
  eval-mot17          Encode chunks & evaluate Table 3 (bitrate + mAP) & Table 4 (SSIM) on MOT17
  eval-visdrone       Prepare VisDrone2019-VID-val & run zero-shot Table 3 bitrate + mAP eval
  eval-ablations      Run Table 5 (RER w/ vs w/o) & Fig. 8 (backbone, DETR backend, interval)
  eval-tracking-pose  Run Table 10 (MOTA/MOTP/IDF1) & Table 9 (OKS/PCK@0.2/PCK@0.5) on MOT17
  eval-overhead       Run Fig. 6b/11 (FLOPs/MACs/latency) & Table 6-8 (quantile benchmark)
  summary             Aggregate all JSON outputs into outputs/reproduction_report.md

Example fast smoke test (single sequence MOT17-02):
  python reproduce_a100.py prepare-mot17 --seqs MOT17-02
  python reproduce_a100.py profile-pet --seqs MOT17-02
  python reproduce_a100.py train-h2c --seqs MOT17-02 --epochs 2
  python reproduce_a100.py train-accmpeg --seqs MOT17-02 --epochs 2
  python reproduce_a100.py eval-mot17 --seqs MOT17-02
  python reproduce_a100.py eval-overhead
  python reproduce_a100.py summary
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import yaml

from src.utils import cals, image_ops, load, metrics
from src.utils.paths import (
    MOT17_SEQS,
    PAPER_QP_MAPPING,
    VISDRONE_VAL_SEQS,
    detect_person_class_id,
    ensure_dir,
    get_data_dir,
    get_device,
    get_output_dir,
    get_pretrained_dir,
    get_repo_root,
    resolve_mot_detector,
    resolve_pretrained_weight,
)

# Published paper targets for side-by-side comparison in `summary`
PAPER_TABLE3_MOT17 = {
    "MOT17-02": {"uni": 4.076, "accmpeg": 3.354, "aq": 2.914, "ours": 2.023, "saving_pct": 50.4, "delta_x": 1.77},
    "MOT17-04": {"uni": 1.646, "accmpeg": 1.569, "aq": 1.362, "ours": 1.388, "saving_pct": 15.7, "delta_x": 0.91},
    "MOT17-09": {"uni": 3.986, "accmpeg": 3.622, "aq": 3.258, "ours": 2.943, "saving_pct": 26.2, "delta_x": 1.43},
    "MOT17-10": {"uni": 5.027, "accmpeg": 4.518, "aq": 3.878, "ours": 3.469, "saving_pct": 31.0, "delta_x": 1.35},
    "MOT17-11": {"uni": 5.117, "accmpeg": 4.469, "aq": 4.101, "ours": 3.488, "saving_pct": 31.8, "delta_x": 1.60},
    "MOT17-13": {"uni": 3.711, "accmpeg": 3.300, "aq": 3.144, "ours": 2.759, "saving_pct": 25.7, "delta_x": 1.68},
}

PAPER_TABLE3_VISDRONE = {
    "uav0000086_00000_v": {"uni": 4.27, "accmpeg": 3.61, "aq": 2.91, "ours": 2.53, "saving_pct": 40.7},
    "uav0000117_02622_v": {"uni": 3.59, "accmpeg": 3.02, "aq": 2.92, "ours": 2.30, "saving_pct": 35.9},
    "uav0000137_00458_v": {"uni": 5.53, "accmpeg": 4.66, "aq": 3.72, "ours": 3.39, "saving_pct": 38.7},
    "uav0000182_00000_v": {"uni": 8.52, "accmpeg": 7.13, "aq": 5.88, "ours": 4.38, "saving_pct": 48.6},
    "uav0000268_05773_v": {"uni": 9.08, "accmpeg": 7.21, "aq": 4.64, "ours": 5.47, "saving_pct": 39.8},
    "uav0000305_00000_v": {"uni": 3.81, "accmpeg": 3.31, "aq": 3.09, "ours": 2.25, "saving_pct": 40.9},
    "uav0000339_00001_v": {"uni": 2.52, "accmpeg": 2.14, "aq": 2.06, "ours": 1.60, "saving_pct": 36.5},
}

PAPER_TABLE4_SSIM = {
    "MOT17-02": {"aq": 0.981, "accmpeg": 0.945, "ours": 0.907},
    "MOT17-04": {"aq": 0.983, "accmpeg": 0.949, "ours": 0.948},
    "MOT17-09": {"aq": 0.971, "accmpeg": 0.900, "ours": 0.871},
    "MOT17-10": {"aq": 0.984, "accmpeg": 0.948, "ours": 0.939},
    "MOT17-11": {"aq": 0.982, "accmpeg": 0.930, "ours": 0.919},
    "MOT17-13": {"aq": 0.985, "accmpeg": 0.930, "ours": 0.928},
}

# Paper AccMPEG quantiles per sequence (matching original test/test_bitrate.py:28-33)
PAPER_ACCMPEG_QUANTILE = {
    "MOT17-02": 0.35,
    "MOT17-04": 0.35,
    "MOT17-09": 0.45,
    "MOT17-10": 0.45,
    "MOT17-11": 0.45,
    "MOT17-13": 0.45,
}


def _resolve_profiled_pet(seq: str, out_dir: Path) -> tuple[float, float]:
    """Load CPU-myh264 profiled (threshold_inside, threshold_outside) from pet_thresholds.json."""
    pet_path = out_dir / "pet_thresholds.json"
    if not pet_path.exists():
        raise FileNotFoundError(
            f"--use-profiled-pet requested but {pet_path} does not exist. "
            f"Run `python reproduce_a100.py profile-pet --seqs {seq}` first."
        )
    pet_data = _load_json(pet_path)
    entry = pet_data.get(seq)
    if not isinstance(entry, dict) or "threshold_inside" not in entry or "threshold_outside" not in entry:
        raise KeyError(
            f"Sequence {seq!r} missing from {pet_path}. "
            f"Run `python reproduce_a100.py profile-pet --seqs {seq}` first."
        )
    return float(entry["threshold_inside"]), float(entry["threshold_outside"])


def _resolve_accmpeg_quantile(seq: str, quantile_override: Optional[float]) -> float:
    if quantile_override is not None:
        return float(quantile_override)
    return float(PAPER_ACCMPEG_QUANTILE.get(seq, 0.45))


def _seq_to_config_path(seq: str) -> Path:
    short = seq.lower().replace("-", "")
    return get_repo_root() / "configs" / f"{short}.yaml"


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _load_json(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Subcommand 1: prepare-mot17
# ---------------------------------------------------------------------------
def cmd_prepare_mot17(args: argparse.Namespace) -> None:
    from prepare_dataset import prepare_MOT
    from prepare_uni import prepare_uniform_and_aq_chunks

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    mot_dir = data_root / "MOT17Det"
    assert (mot_dir / "train").is_dir(), f"MOT17Det/train not found at {mot_dir / 'train'}"

    print(f"[prepare-mot17] seqs={args.seqs} data_root={data_root}")
    # 1. Single-frame YUVs + QP30/QP45 single-frame H.264 (for training, PET, AccGrad)
    qps = [] if args.skip_h264 else [30, 45]
    prepare_MOT(
        src_dir=str(mot_dir),
        yuv_dest_dir=str(data_root / "MOT17DetYUV"),
        h264_dest_dir=str(data_root / "MOT17DetH264") if qps else None,
        frames_per_chunk=1,
        seqs=args.seqs,
        qps=qps,
        backend="myh264",
        overwrite_h264=args.overwrite_h264,
    )

    # 2. 25-frame QP25 high-quality reference chunks (for SSIM, tracking, pose, detector train)
    prepare_uniform_and_aq_chunks(
        seqs=args.seqs,
        data_root=data_root,
        qp=25,
        aq_mode=0,
        frames_per_chunk=args.frames_per_chunk,
        dest_dirname="UNI25CHUNK",
        encode_aq=False,
    )

    # 3. 25-frame QP30 Uniform (flat CQP) & Codec AQ (CRF + aq-mode=1) chunks (Table 3 baselines)
    prepare_uniform_and_aq_chunks(
        seqs=args.seqs,
        data_root=data_root,
        qp=30,
        aq_mode=1,
        aq_crf=args.aq_crf,
        frames_per_chunk=args.frames_per_chunk,
        dest_dirname="UNI30CHUNK",
        encode_aq=True,
        overwrite_uni=args.overwrite_uni,
        overwrite_aq=args.overwrite_aq,
    )
    print("[prepare-mot17] Done.")


# ---------------------------------------------------------------------------
# Subcommand 2: train-detector (Paper Appendix A.4)
# ---------------------------------------------------------------------------
def cmd_train_detector(args: argparse.Namespace) -> None:
    from ultralytics import YOLO
    from src.dataset.mot_utils import parse_seqinfo

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    pre_dir = ensure_dir(get_pretrained_dir())
    target_ckpt = Path(args.output) if args.output else (pre_dir / "mot17-m.pt")
    if target_ckpt.exists() and not args.force:
        print(f"[train-detector] Checkpoint already exists at {target_ckpt} (use --force to retrain).")
        return

    yolo_ds = ensure_dir(data_root / "mot17_yolo_qp25")
    for split in ("train", "val"):
        ensure_dir(yolo_ds / "images" / split)
        ensure_dir(yolo_ds / "labels" / split)

    mot_train = data_root / "MOT17Det" / "train"
    uni25_root = data_root / "UNI25CHUNK"

    total_train, total_val = 0, 0
    for seq in args.seqs:
        seq_dir = mot_train / seq
        info = parse_seqinfo(str(seq_dir))
        w, h, n_frames = int(info["imWidth"]), int(info["imHeight"]), int(info["seqLength"])

        # Collect GT boxes per 1-based frame index (class 1 = pedestrian -> YOLO class 0)
        gt_by_frame: Dict[int, List[str]] = {}
        with open(seq_dir / "gt" / "gt.txt", "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 8:
                    continue
                fid, cls_id = int(parts[0]), int(parts[7])
                if cls_id != 1:
                    continue
                x, y, bw, bh = map(float, parts[2:6])
                x1 = max(0.0, min(w, x))
                y1 = max(0.0, min(h, y))
                x2 = max(0.0, min(w, x + bw))
                y2 = max(0.0, min(h, y + bh))
                if x2 <= x1 + 1 or y2 <= y1 + 1:
                    continue
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                nw = (x2 - x1) / w
                nh = (y2 - y1) / h
                gt_by_frame.setdefault(fid, []).append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        # Prefer QP25-decoded frames (Appendix A.4); stream directly to disk to avoid holding GBs in RAM
        qp25_chunks = sorted((uni25_root / seq).glob("uni-*.mp4")) if (uni25_root / seq).is_dir() else []
        split_idx = int(0.8 * n_frames)

        def _write_sample(idx_zero: int, fid_one: int, frame_or_path) -> None:
            nonlocal total_train, total_val
            if args.frame_stride > 1 and (idx_zero % args.frame_stride != 0):
                return
            split = "train" if idx_zero < split_idx else "val"
            stem = f"{seq}_{fid_one:06d}"
            img_out = yolo_ds / "images" / split / f"{stem}.jpg"
            lbl_out = yolo_ds / "labels" / split / f"{stem}.txt"
            if isinstance(frame_or_path, Path):
                if not img_out.exists():
                    shutil.copyfile(frame_or_path, img_out)
            else:
                if not img_out.exists():
                    cv2.imwrite(str(img_out), frame_or_path)
            with open(lbl_out, "w") as lf:
                lf.write("\n".join(gt_by_frame.get(fid_one, [])))
            if split == "train":
                total_train += 1
            else:
                total_val += 1

        if qp25_chunks:
            fid = 1
            for ch in qp25_chunks:
                cap = cv2.VideoCapture(str(ch))
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    _write_sample(fid - 1, fid, frame)
                    fid += 1
                cap.release()
        else:
            for fid in range(1, n_frames + 1):
                p = seq_dir / "img1" / f"{fid:06d}.jpg"
                if p.exists():
                    _write_sample(fid - 1, fid, p)

    ds_yaml = yolo_ds / "dataset.yaml"
    with open(ds_yaml, "w") as f:
        yaml.safe_dump(
            {
                "path": str(yolo_ds),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "pedestrian"},
            },
            f,
        )

    print(
        f"[train-detector] Built YOLO dataset: {total_train} train, {total_val} val images. "
        f"Fine-tuning {args.base_model} for {args.epochs} epochs @ imgsz={args.imgsz}..."
    )
    model = YOLO(resolve_pretrained_weight(args.base_model))
    results = model.train(
        data=str(ds_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(get_output_dir() / "detector_train"),
        name=args.run_name,
        exist_ok=True,
        workers=4,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    shutil.copyfile(best_pt, target_ckpt)
    print(f"[train-detector] Saved fine-tuned detector to {target_ckpt}")


# ---------------------------------------------------------------------------
# Subcommand 3: profile-pet
# ---------------------------------------------------------------------------
def cmd_profile_pet(args: argparse.Namespace) -> None:
    from reproduce.compute_result.eval_mbssim import profile_sequence_pet

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    h264_root = data_root / "MOT17DetH264"
    results: Dict[str, Any] = {}
    for seq in args.seqs:
        hq_dir = h264_root / seq / "30"
        if not hq_dir.is_dir():
            hq_dir = data_root / "MOT17Det" / "train" / seq / "img1"
        lq_dir = h264_root / seq / "45"
        res = profile_sequence_pet(
            seq, hq_dir, lq_dir, device=args.device, num_frames=args.num_frames
        )
        cfg_path = _seq_to_config_path(seq)
        if cfg_path.exists():
            with open(cfg_path) as f:
                c = yaml.safe_load(f)
            res["config_threshold_inside"] = float(c["THRESHOLD_INSIDE"])
            res["config_threshold_outside"] = float(c["THRESHOLD_OUTSIDE"])
        results[seq] = res
        print(
            f"[profile-pet][{seq}] computed=({res['threshold_inside']:.4f}, {res['threshold_outside']:.4f}) "
            f"config=({res.get('config_threshold_inside')}, {res.get('config_threshold_outside')})"
        )

    out_path = get_output_dir() / "pet_thresholds.json"
    existing = _load_json(out_path)
    existing.update(results)
    _save_json(out_path, existing)
    print(f"[profile-pet] Saved {out_path}")


# ---------------------------------------------------------------------------
# Subcommand 4: train-h2c
# ---------------------------------------------------------------------------
def cmd_train_h2c(args: argparse.Namespace) -> None:
    import train_mb_det

    out_dir = get_output_dir()
    ckpt_map_path = out_dir / "h2c_checkpoints.json"
    ckpt_map = _load_json(ckpt_map_path)
    tagged_map_path = (out_dir / f"h2c_checkpoints_{args.tag}.json") if args.tag else None
    tagged_map = _load_json(tagged_map_path) if tagged_map_path else {}

    for seq in args.seqs:
        cfg_path = _seq_to_config_path(seq)
        assert cfg_path.exists(), f"Missing config file {cfg_path}"
        cli = [
            "--config",
            str(cfg_path),
            "--seqs",
            seq,
            "--encoder",
            args.encoder,
            "--backbone",
            args.backbone,
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--num-workers",
            str(args.num_workers),
        ]
        th_in, th_out = None, None
        if args.use_profiled_pet:
            th_in, th_out = _resolve_profiled_pet(seq, out_dir)
            print(f"[train-h2c][{seq}] using profiled PET thresholds: ({th_in:.4f}, {th_out:.4f})")
        if args.threshold_inside is not None:
            th_in = float(args.threshold_inside)
        if args.threshold_outside is not None:
            th_out = float(args.threshold_outside)
        if th_in is not None:
            cli.extend(["--threshold-inside", str(th_in)])
        if th_out is not None:
            cli.extend(["--threshold-outside", str(th_out)])

        if args.epochs is not None:
            cli.extend(["--epochs", str(args.epochs)])
        if args.batch_size is not None:
            cli.extend(["--batch-size", str(args.batch_size)])
        if args.detector:
            cli.extend(["--detector", args.detector])
        if args.data_dir:
            cli.extend(["--data-dir", str(Path(args.data_dir) / "MOT17Det" / "train")])
            cli.extend(["--ref-dir", str(Path(args.data_dir) / "MOT17DetH264")])
            cli.extend(["--yuv-dir", str(Path(args.data_dir) / "MOT17DetYUV")])
        if args.tag or args.name_suffix:
            tag_part = f"-{args.tag}" if args.tag else ""
            cli.extend(["--name", f"{seq}-{args.backbone}{tag_part}{args.name_suffix}"])
        if args.raw_logits:
            cli.append("--raw-logits")
        if args.no_rer:
            cli.append("--no-rer")
        if args.explore_decay is not None:
            cli.extend(["--explore-decay", str(args.explore_decay)])

        summary = train_mb_det.main(cli)
        entry = {
            "best": summary["best_checkpoint"],
            "last": summary["last_checkpoint"],
            "checkpoint_dir": summary["checkpoint_dir"],
            "backbone": args.backbone,
            "use_rer": not args.no_rer,
            "raw_logits": bool(args.raw_logits),
            "use_profiled_pet": bool(args.use_profiled_pet),
            "threshold_inside": summary.get("threshold_inside"),
            "threshold_outside": summary.get("threshold_outside"),
            "tag": args.tag,
        }
        if args.tag:
            ckpt_map[f"{seq}:{args.tag}"] = entry
            tagged_map[seq] = entry
            _save_json(tagged_map_path, tagged_map)
        else:
            ckpt_map[seq] = entry
        _save_json(ckpt_map_path, ckpt_map)
    if tagged_map_path is not None:
        print(f"[train-h2c] Saved tagged checkpoint index to {tagged_map_path} (and {ckpt_map_path})")
    else:
        print(f"[train-h2c] Saved checkpoint index to {ckpt_map_path}")


# ---------------------------------------------------------------------------
# Subcommand 5: train-accmpeg
# ---------------------------------------------------------------------------
def cmd_train_accmpeg(args: argparse.Namespace) -> None:
    import accmpeg_model
    import train_mb_det_accmpeg

    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_dir = get_output_dir()
    ckpt_map_path = out_dir / "accmpeg_checkpoints.json"
    ckpt_map = _load_json(ckpt_map_path)
    gt_dir = ensure_dir(data_root / "accmpeg_gt")

    for seq in args.seqs:
        q = _resolve_accmpeg_quantile(seq, args.quantile)
        print(f"[train-accmpeg][{seq}] quantile={q}")
        gt_file = gt_dir / f"{seq}-{q}q.txt"
        if not gt_file.exists() or args.force_accgrad:
            hq_dir = data_root / "MOT17DetH264" / seq / "30"
            lq_dir = data_root / "MOT17DetH264" / seq / "45"
            accmpeg_model.get_accgrad(
                str(hq_dir), str(lq_dir), str(gt_file), threshold=q, device=args.device
            )

        short = seq.replace("MOT", "").replace("-", "")
        cli = [
            "--name",
            f"exp-accmpeg-{short}-{q}q",
            "--dataset",
            seq,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--choices",
            "2",
            "--quantile",
            str(q),
            "--data-dir",
            str(data_root / "MOT17Det" / "train"),
            "--ref-dir",
            str(data_root / "MOT17DetH264"),
            "--yuv-dir",
            str(data_root / "MOT17DetYUV"),
            "--label-root",
            str(gt_dir),
            "--encoder",
            args.encoder,
            "--device",
            args.device,
            "--seed",
            str(args.seed),
        ]
        if args.detector:
            cli.extend(["--detector", args.detector])
        if args.skip_val_encode:
            cli.append("--skip-val-encode")

        summary = train_mb_det_accmpeg.main(cli)
        ckpt_map[seq] = {
            "best": summary["best_checkpoint"],
            "last": summary["last_checkpoint"],
            "checkpoint_dir": summary["checkpoint_dir"],
            "quantile": q,
        }
        _save_json(ckpt_map_path, ckpt_map)
    print(f"[train-accmpeg] Saved checkpoint index to {ckpt_map_path}")


# ---------------------------------------------------------------------------
# Subcommand 6: eval-mot17 (Table 3 MOT17 + Table 4 SSIM)
# ---------------------------------------------------------------------------
def _compute_chunks_ssim(
    ref_chunks: List[Path], comp_chunks: List[Path], device: str
) -> Optional[float]:
    if not ref_chunks or not comp_chunks:
        return None
    transform = image_ops.vit_transform_fn()
    n = min(len(ref_chunks), len(comp_chunks))
    vals = []
    for i in range(n):
        r_t = transform(image_ops.wrap_img(load.load_mp4_training(str(ref_chunks[i])))).unsqueeze(0).to(device)
        c_t = transform(image_ops.wrap_img(load.load_mp4_training(str(comp_chunks[i])))).unsqueeze(0).to(device)
        ssim_diff, _ = cals.mb_ssim(c_t, r_t)
        vals.append(float(ssim_diff.mean().item()))
    return float(np.mean(vals)) if vals else None


def cmd_eval_mot17(args: argparse.Namespace) -> None:
    from ultralytics import YOLO
    from reproduce.compute_result.get_bitrate import compute_sequence_bitrates_mbps
    from src.dataset.dataloader import MOTDataset
    from src.model.am_model import AccMpeg
    from src.model.hgmodel import MobileVitV2, SegformerEA
    from test.test_aq import eval_chunks_mAP
    from test.test_bitrate import encode_sequence_chunks_myh264

    device = get_device(args.device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_root = get_output_dir()
    video_root = ensure_dir(out_root / (f"video-result-{args.tag}" if args.tag else "video-result"))
    h2c_ckpts = _load_json(out_root / "h2c_checkpoints.json")
    tagged_h2c_ckpts = _load_json(out_root / f"h2c_checkpoints_{args.tag}.json") if args.tag else {}
    acc_ckpts = _load_json(out_root / "accmpeg_checkpoints.json")

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)
    print(f"[eval-mot17] detector={detector_path} (person_cls={person_cls}) tag={args.tag} device={device}")

    dataset = MOTDataset(
        dataset_dir=str(data_root / "MOT17Det" / "train"),
        reference_dir=str(data_root / "MOT17DetH264"),
        yuv_dir=str(data_root / "MOT17DetYUV"),
        seq_names=args.seqs,
        remap_class_id=person_cls,
    )

    eval_path = out_root / (f"eval_mot17_{args.tag}.json" if args.tag else "eval_mot17.json")
    all_results = _load_json(eval_path)

    for seq in args.seqs:
        dataset.load_sequence(seq)
        w = dataset.curr_seq_property["width"]
        h = dataset.curr_seq_property["height"]
        mb_w, mb_h = cals.macroblocks_wh(w, h)
        raw_dir = data_root / "MOT17Det" / "train" / seq / "img1"
        seq_vid_dir = video_root / seq

        # Encode How2Compress chunks
        h2c_meta = {}
        if args.tag:
            h2c_meta = (
                tagged_h2c_ckpts.get(seq)
                or h2c_ckpts.get(f"{seq}:{args.tag}")
                or h2c_ckpts.get(seq)
                or {}
            )
        else:
            h2c_meta = h2c_ckpts.get(seq) or {}
        ours_ckpt = args.ours_ckpt or (
            h2c_meta.get(args.ckpt_pick) if isinstance(h2c_meta, dict) else None
        )
        if ours_ckpt and os.path.exists(ours_ckpt) and not args.skip_encode:
            backbone = h2c_meta.get("backbone", "mobilevitv2") if isinstance(h2c_meta, dict) else "mobilevitv2"
            m_ours = SegformerEA() if backbone == "segformer" else MobileVitV2()
            m_ours.load_state_dict(torch.load(ours_ckpt, map_location=device, weights_only=True))
            m_ours.to(device)
            encode_sequence_chunks_myh264(
                seq, m_ours, "ours", raw_dir, seq_vid_dir, device,
                frames_per_chunk=args.frames_per_chunk,
            )

        # Encode AccMPEG chunks
        acc_ckpt = args.accmpeg_ckpt or (
            acc_ckpts.get(seq, {}).get(args.ckpt_pick)
            if isinstance(acc_ckpts.get(seq), dict)
            else None
        )
        if acc_ckpt and os.path.exists(acc_ckpt) and not args.skip_encode:
            m_acc = AccMpeg(mb_h, mb_w, choices=2)
            m_acc.load_state_dict(torch.load(acc_ckpt, map_location=device, weights_only=True))
            m_acc.to(device)
            encode_sequence_chunks_myh264(
                seq, m_acc, "accmpeg", raw_dir, seq_vid_dir, device,
                frames_per_chunk=args.frames_per_chunk,
            )

        bitrates = compute_sequence_bitrates_mbps(seq, video_root, data_root / "UNI30CHUNK")
        uni25_chunks = sorted((data_root / "UNI25CHUNK" / seq).glob("uni-*.mp4"))
        uni30_dir = data_root / "UNI30CHUNK" / seq
        method_chunks = {
            "uni": sorted(uni30_dir.glob("uni-*.mp4")) if uni30_dir.is_dir() else [],
            "aq": sorted(uni30_dir.glob("aq-*.mp4")) if uni30_dir.is_dir() else [],
            "accmpeg": sorted(seq_vid_dir.glob("h264-accmpeg-*.mp4")) if seq_vid_dir.is_dir() else [],
            "ours": sorted(seq_vid_dir.glob("h264-ours-*.mp4")) if seq_vid_dir.is_dir() else [],
        }

        acc_metrics: Dict[str, Any] = {}
        ssim_metrics: Dict[str, Optional[float]] = {}
        for mname, chunks in method_chunks.items():
            if not chunks:
                continue
            acc_metrics[mname] = eval_chunks_mAP(
                chunks,
                dataset.curr_labels,
                inferencer,
                person_cls,
                w,
                h,
                device,
                ref_chunks=uni25_chunks if uni25_chunks else None,
            )
            if mname != "uni" and uni25_chunks:
                ssim_metrics[mname] = _compute_chunks_ssim(uni25_chunks, chunks, device)

        # Compute bitrate savings vs Uniform QP30 and ratio over second-best baseline
        savings: Dict[str, Optional[float]] = {}
        uni_br = bitrates.get("uni")
        if uni_br and uni_br > 0:
            for k in ("accmpeg", "aq", "ours"):
                if bitrates.get(k) is not None:
                    savings[k] = round((1.0 - bitrates[k] / uni_br) * 100.0, 2)
        baseline_savings = [savings[k] for k in ("accmpeg", "aq") if savings.get(k) is not None]
        best_base = max(baseline_savings) if baseline_savings else None
        delta_over_second = (
            round(savings["ours"] / best_base, 2)
            if (savings.get("ours") is not None and best_base and best_base > 0)
            else None
        )

        all_results[seq] = {
            "bitrates_mbps": bitrates,
            "saving_pct_vs_uni": savings,
            "delta_over_second_best": delta_over_second,
            "detection": acc_metrics,
            "ssim_vs_qp25": ssim_metrics,
            "accmpeg_quantile": (
                acc_ckpts.get(seq, {}).get("quantile")
                if isinstance(acc_ckpts.get(seq), dict)
                else PAPER_ACCMPEG_QUANTILE.get(seq)
            ),
            "h2c_tag": args.tag,
        }
        _save_json(eval_path, all_results)
        print(
            f"[eval-mot17][{seq}] Mbps={bitrates} savings%={savings} "
            f"delta={delta_over_second}x SSIM={ssim_metrics}"
        )

    print(f"[eval-mot17] Saved {eval_path}")


# ---------------------------------------------------------------------------
# Subcommand 7: eval-visdrone (Table 3 VisDrone zero-shot)
# ---------------------------------------------------------------------------
def cmd_eval_visdrone(args: argparse.Namespace) -> None:
    from ultralytics import YOLO
    from detection_quality_analysis_visdrone import analyze_detection_quality
    from prepare_visdrone_uni import prepare_visdrone_chunks
    from rebuttal_code.test_bitrate_visdrone import encode_visdrone_chunks_myh264
    from reproduce.compute_result.get_bitrate_visdrone import compute_visdrone_bitrates_mbps

    device = get_device(args.device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_root = get_output_dir()
    vd_results_dir = ensure_dir(out_root / "results" / "visdrone")

    # Resolve zero-shot MOT17-04 checkpoints (per test_bitrate_visdrone.py:49,53)
    h2c_ckpts = _load_json(out_root / "h2c_checkpoints.json")
    acc_ckpts = _load_json(out_root / "accmpeg_checkpoints.json")
    ours_ckpt = args.ours_model or h2c_ckpts.get("MOT17-04", {}).get("best") or next(
        (v.get("best") for v in h2c_ckpts.values() if isinstance(v, dict) and v.get("best")), None
    )
    acc_ckpt = args.accmpeg_model or acc_ckpts.get("MOT17-04", {}).get("best") or next(
        (v.get("best") for v in acc_ckpts.values() if isinstance(v, dict) and v.get("best")), None
    )
    print(f"[eval-visdrone] ours_ckpt={ours_ckpt} accmpeg_ckpt={acc_ckpt}")

    hq_dir, lq_dir = prepare_visdrone_chunks(
        seqs=args.seqs,
        data_root=data_root,
        aq_crf=args.aq_crf,
        overwrite_uni=args.overwrite_uni,
        overwrite_aq=args.overwrite_aq,
    )
    encode_visdrone_chunks_myh264(
        seqs=args.seqs,
        ours_model_path=ours_ckpt,
        accmpeg_model_path=acc_ckpt,
        data_root=data_root,
        results_root=vd_results_dir,
        device=device,
    )

    bitrates = compute_visdrone_bitrates_mbps(args.seqs, vd_results_dir, lq_dir)
    det_model = YOLO(resolve_pretrained_weight(args.detector), verbose=False).to(device)
    vd_eval_path = out_root / "eval_visdrone.json"
    out: Dict[str, Any] = _load_json(vd_eval_path)
    for seq in args.seqs:
        hq_chunks = sorted(hq_dir.glob(f"{seq}_resized/uni-*.mp4"))
        seq_folder = vd_results_dir / seq
        m_chunks = {
            "uni": sorted(lq_dir.glob(f"{seq}_resized/uni-*.mp4")),
            "aq": sorted(lq_dir.glob(f"{seq}_resized/aq-*.mp4")),
            "accmpeg": sorted(seq_folder.glob("accmpeg_chunk_*.mp4")) if seq_folder.is_dir() else [],
            "ours": sorted(seq_folder.glob("ours_chunk_*.mp4")) if seq_folder.is_dir() else [],
        }
        det_res = {}
        for mname, chunks in m_chunks.items():
            if hq_chunks and chunks:
                det_res[mname] = analyze_detection_quality(hq_chunks, chunks, det_model, device=device)
        br = bitrates.get(seq, {})
        uni_br = br.get("uni")
        sav = {
            k: round((1.0 - br[k] / uni_br) * 100.0, 2)
            for k in ("accmpeg", "aq", "ours")
            if uni_br and br.get(k) is not None
        }
        out[seq] = {"bitrates_mbps": br, "saving_pct_vs_uni": sav, "detection": det_res}
        _save_json(vd_eval_path, out)
        print(f"[eval-visdrone][{seq}] Mbps={br} savings%={sav}")

    print(f"[eval-visdrone] Saved {vd_eval_path}")


# ---------------------------------------------------------------------------
# Subcommand 8: eval-ablations (Table 5 & Fig. 8)
# ---------------------------------------------------------------------------
def cmd_eval_ablations(args: argparse.Namespace) -> None:
    import train_mb_det
    from ultralytics import YOLO
    from reproduce.compute_result.get_bitrate import probe_bitrate_bps
    from src.dataset.dataloader import MOTDataset
    from src.inferencer.detr import DETRInferencer
    from src.model.am_model import AccMpeg
    from src.model.hgmodel import MobileVitV2, SegformerEA
    from test.test_aq import eval_chunks_mAP, load_video
    from test.test_bitrate import encode_sequence_chunks_myh264

    seq = args.seq
    device = get_device(args.device)
    data_root = Path(args.data_dir) if args.data_dir else get_data_dir()
    out_root = get_output_dir()
    abl_path = out_root / "eval_ablations.json"
    abl = _load_json(abl_path)
    raw_dir = data_root / "MOT17Det" / "train" / seq / "img1"
    uni25_chunks = sorted((data_root / "UNI25CHUNK" / seq).glob("uni-*.mp4"))
    uni30_chunks = sorted((data_root / "UNI30CHUNK" / seq).glob("uni-*.mp4"))
    uni_mbps = float(np.mean([probe_bitrate_bps(f) for f in uni30_chunks]) / 1e6) if uni30_chunks else None

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)
    dataset = MOTDataset(
        dataset_dir=str(data_root / "MOT17Det" / "train"),
        reference_dir=str(data_root / "MOT17DetH264"),
        yuv_dir=str(data_root / "MOT17DetYUV"),
        seq_names=[seq],
        remap_class_id=person_cls,
    )
    dataset.load_sequence(seq)
    w, h = dataset.curr_seq_property["width"], dataset.curr_seq_property["height"]
    mb_w, mb_h = cals.macroblocks_wh(w, h)

    which = set(args.which)
    if "all" in which:
        which = {"rer", "backbone", "backend", "interval"}

    # Resolve optional PET overrides for ablations
    abl_th_in, abl_th_out = None, None
    if args.use_profiled_pet:
        abl_th_in, abl_th_out = _resolve_profiled_pet(seq, out_root)
        print(f"[eval-ablations][{seq}] using profiled PET thresholds: ({abl_th_in:.4f}, {abl_th_out:.4f})")
    if args.threshold_inside is not None:
        abl_th_in = float(args.threshold_inside)
    if args.threshold_outside is not None:
        abl_th_out = float(args.threshold_outside)

    # (1) Table 5: w/ RER vs w/o RER across decay values
    if "rer" in which:
        rer_res: Dict[str, Any] = {}
        cfg_path = _seq_to_config_path(seq)
        for use_rer in (True, False):
            tag = "with_rer" if use_rer else "without_rer"
            rer_res[tag] = {}
            for decay in args.decays:
                name = f"abl-{seq}-{tag}-d{decay}"
                cli = [
                    "--config", str(cfg_path),
                    "--seqs", seq,
                    "--name", name,
                    "--epochs", str(args.epochs),
                    "--explore-decay", str(decay),
                    "--device", device,
                ]
                if abl_th_in is not None:
                    cli.extend(["--threshold-inside", str(abl_th_in)])
                if abl_th_out is not None:
                    cli.extend(["--threshold-outside", str(abl_th_out)])
                if args.raw_logits:
                    cli.append("--raw-logits")
                if args.detector:
                    cli.extend(["--detector", args.detector])
                if args.data_dir:
                    cli.extend(["--data-dir", str(Path(args.data_dir) / "MOT17Det" / "train")])
                    cli.extend(["--ref-dir", str(Path(args.data_dir) / "MOT17DetH264")])
                    cli.extend(["--yuv-dir", str(Path(args.data_dir) / "MOT17DetYUV")])
                if not use_rer:
                    cli.append("--no-rer")
                summary = train_mb_det.main(cli)
                # Evaluate last (converged) checkpoint for Table 5 RER ablation (and best if distinct)
                eval_entry: Dict[str, Any] = {}
                for ckpt_tag, ckpt_key in (("last", "last_checkpoint"), ("best", "best_checkpoint")):
                    m = MobileVitV2()
                    m.load_state_dict(torch.load(summary[ckpt_key], map_location=device, weights_only=True))
                    m.to(device)
                    vdir = out_root / "ablations" / f"{name}-{ckpt_tag}"
                    chunks = encode_sequence_chunks_myh264(seq, m, "ours", raw_dir, vdir, device)
                    br = float(np.mean([probe_bitrate_bps(f) for f in chunks]) / 1e6)
                    det = eval_chunks_mAP(chunks, dataset.curr_labels, inferencer, person_cls, w, h, device, uni25_chunks)
                    eval_entry[ckpt_tag] = {
                        "bitrate_mbps": round(br, 3),
                        "saving_pct": round((1.0 - br / uni_mbps) * 100.0, 2) if uni_mbps else None,
                        "detection": det,
                    }
                rer_res[tag][str(decay)] = eval_entry
        abl["rer_table5"] = rer_res
        _save_json(abl_path, abl)

    # (2) Fig. 8a: Backbone ablation (SegFormer vs MobileViTv2)
    if "backbone" in which:
        cfg_path = _seq_to_config_path(seq)
        name = f"abl-{seq}-segformer"
        cli = [
            "--config", str(cfg_path),
            "--seqs", seq,
            "--name", name,
            "--backbone", "segformer",
            "--epochs", str(args.epochs),
            "--device", device,
        ]
        if abl_th_in is not None:
            cli.extend(["--threshold-inside", str(abl_th_in)])
        if abl_th_out is not None:
            cli.extend(["--threshold-outside", str(abl_th_out)])
        if args.raw_logits:
            cli.append("--raw-logits")
        if args.detector:
            cli.extend(["--detector", args.detector])
        if args.data_dir:
            cli.extend(["--data-dir", str(Path(args.data_dir) / "MOT17Det" / "train")])
            cli.extend(["--ref-dir", str(Path(args.data_dir) / "MOT17DetH264")])
            cli.extend(["--yuv-dir", str(Path(args.data_dir) / "MOT17DetYUV")])
        summary = train_mb_det.main(cli)
        m_sf = SegformerEA()
        m_sf.load_state_dict(torch.load(summary["best_checkpoint"], map_location=device, weights_only=True))
        m_sf.to(device)
        vdir = out_root / "ablations" / name
        chunks = encode_sequence_chunks_myh264(seq, m_sf, "segformer", raw_dir, vdir, device)
        br = float(np.mean([probe_bitrate_bps(f) for f in chunks]) / 1e6)
        det = eval_chunks_mAP(chunks, dataset.curr_labels, inferencer, person_cls, w, h, device, uni25_chunks)
        abl["backbone_fig8a"] = {
            "seq": seq,
            "segformer": {
                "bitrate_mbps": round(br, 3),
                "saving_pct": round((1.0 - br / uni_mbps) * 100.0, 2) if uni_mbps else None,
                "detection": det,
            },
        }
        _save_json(abl_path, abl)

    # (3) Fig. 8b: Backend-agnostic evaluation with DETR-ResNet-50 (no retraining)
    if "backend" in which:
        detr = DETRInferencer("50", device=device)
        vid_dir = out_root / "video-result" / seq
        backend_res = {}
        ref_dets = []
        if not uni25_chunks:
            print(f"[eval-ablations][backend] WARNING: no QP25 reference chunks for {seq} in {data_root / 'UNI25CHUNK' / seq}")
        for ch in uni25_chunks[: args.max_detr_chunks]:
            for frame in load_video(str(ch)):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                d = detr.predict([rgb], imgsz=(h, w))[0]
                ref_dets.append(metrics.normalize_detections(d, (w, h)))
        for mname, pat in (("ours", "h264-ours-*.mp4"), ("accmpeg", "h264-accmpeg-*.mp4")):
            m_chunks = sorted(vid_dir.glob(pat))[: args.max_detr_chunks]
            if not m_chunks:
                print(f"[eval-ablations][backend] WARNING: no {mname} chunks matching {pat} in {vid_dir}, skipping")
                continue
            if not ref_dets:
                continue
            m_dets = []
            for ch in m_chunks:
                for frame in load_video(str(ch)):
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    d = detr.predict([rgb], imgsz=(h, w))[0]
                    m_dets.append(metrics.normalize_detections(d, (w, h)))
            n = min(len(ref_dets), len(m_dets))
            m_gt = metrics.compute_map_result(m_dets[:n], dataset.curr_labels[:n], class_agnostic=True)
            r_gt = metrics.compute_map_result(ref_dets[:n], dataset.curr_labels[:n], class_agnostic=True)
            m_vs_ref = metrics.compute_map_result(m_dets[:n], ref_dets[:n], class_agnostic=True)
            backend_res[mname] = {
                "frames": n,
                "detr_map50_95": float(m_gt.map50_95),
                "detr_ref_map50_95": float(r_gt.map50_95),
                "accuracy_deviation": round(float(m_gt.map50_95 - r_gt.map50_95), 4),
                "detr_map50": float(m_gt.map50),
                "detr_ref_map50": float(r_gt.map50),
                "accuracy_deviation_map50": round(float(m_gt.map50 - r_gt.map50), 4),
                "detr_vs_ref_map50_95": float(m_vs_ref.map50_95),
                "detr_vs_ref_map50": float(m_vs_ref.map50),
            }
        abl["backend_detr_fig8b"] = backend_res
        _save_json(abl_path, abl)

    # (4) Fig. 8c: Adaptive temporal execution intervals (skip intervals -> stride = skip + 1)
    if "interval" in which:
        h2c_ckpts = _load_json(out_root / "h2c_checkpoints.json")
        ours_ckpt = h2c_ckpts.get(seq, {}).get("best") if isinstance(h2c_ckpts.get(seq), dict) else None
        if not ours_ckpt or not os.path.exists(ours_ckpt):
            print(f"[eval-ablations][interval] WARNING: missing ours checkpoint for {seq} ({ours_ckpt}), skipping")
        else:
            m_ours = MobileVitV2()
            m_ours.load_state_dict(torch.load(ours_ckpt, map_location=device, weights_only=True))
            m_ours.to(device)
            int_res: Dict[str, Any] = {}
            for skip_k in args.intervals:
                skip_int = max(0, int(skip_k))
                stride = max(1, skip_int + 1)
                vdir = out_root / "ablations" / f"interval-{seq}-skip{skip_int}"
                chunks = encode_sequence_chunks_myh264(
                    seq, m_ours, f"skip{skip_int}", raw_dir, vdir, device, exec_interval=stride
                )
                br = float(np.mean([probe_bitrate_bps(f) for f in chunks]) / 1e6)
                det = eval_chunks_mAP(chunks, dataset.curr_labels, inferencer, person_cls, w, h, device, uni25_chunks)
                int_res[str(skip_int)] = {
                    "skip_interval": skip_int,
                    "stride": stride,
                    "bitrate_mbps": round(br, 3),
                    "detection": det,
                }
            base_det = (int_res.get("0") or {}).get("detection") or {}
            base_m95 = base_det.get("map50_95_gt")
            base_m50 = base_det.get("map50_gt")
            for entry in int_res.values():
                edet = entry.get("detection") or {}
                m95 = edet.get("map50_95_gt")
                m50 = edet.get("map50_gt")
                entry["accuracy_ratio_vs_0"] = (
                    round(float(m95) / float(base_m95), 4)
                    if (isinstance(m95, (int, float)) and isinstance(base_m95, (int, float)) and base_m95 > 0)
                    else None
                )
                entry["accuracy_ratio_map50_vs_0"] = (
                    round(float(m50) / float(base_m50), 4)
                    if (isinstance(m50, (int, float)) and isinstance(base_m50, (int, float)) and base_m50 > 0)
                    else None
                )
            abl["interval_fig8c"] = int_res
            _save_json(abl_path, abl)

    print(f"[eval-ablations] Saved {abl_path}")


# ---------------------------------------------------------------------------
# Subcommand 9: eval-tracking-pose (Tables 9 & 10)
# ---------------------------------------------------------------------------
def _merge_nested_method_seq(dst: Any, src: Any) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    if isinstance(dst, dict):
        for k, v in dst.items():
            merged[k] = dict(v) if isinstance(v, dict) else v
    if isinstance(src, dict):
        for method, seq_dict in src.items():
            if isinstance(seq_dict, dict):
                cur = merged.get(method)
                if isinstance(cur, dict):
                    cur.update(seq_dict)
                else:
                    merged[method] = dict(seq_dict)
            else:
                merged[method] = seq_dict
    return merged


def cmd_eval_tracking_pose(args: argparse.Namespace) -> None:
    from rebuttal_code import pose_quality_analysis, tracking_quality_analysis

    out_root = get_output_dir()
    base_cli = ["--seqs", *args.seqs, "--device", args.device]
    if args.data_dir:
        base_cli.extend(["--data-dir", args.data_dir])

    track_cli = list(base_cli)
    if args.detector:
        track_cli.extend(["--detector", args.detector])
    track_res = tracking_quality_analysis.main(track_cli)

    pose_cli = list(base_cli) + ["--pose-model", args.pose_model]
    pose_res = pose_quality_analysis.main(pose_cli)

    out_path = out_root / "eval_tracking_pose.json"
    existing = _load_json(out_path)
    merged = {
        "tracking_table10": _merge_nested_method_seq(existing.get("tracking_table10"), track_res),
        "pose_table9": _merge_nested_method_seq(existing.get("pose_table9"), pose_res),
    }
    _save_json(out_path, merged)
    print(f"[eval-tracking-pose] Saved {out_path}")


# ---------------------------------------------------------------------------
# Subcommand 10: eval-overhead (Fig. 6b/11 & Tables 6-8)
# ---------------------------------------------------------------------------
def cmd_eval_overhead(args: argparse.Namespace) -> None:
    from test import test_flops

    out_root = get_output_dir()
    flops_res = test_flops.main(
        [
            "--models",
            "how2compress",
            "accmpeg",
            "segformer",
            "--device",
            args.device,
            "--output-json",
            str(out_root / "overhead_flops.json"),
        ]
    )

    quantile_res = []
    if not args.skip_quantile:
        from rebuttal_code import quantile_benchmark as qb

        for h, w in [(480, 640), (720, 1280), (900, 1600), (1080, 1920)]:
            mat = np.random.rand(h, w)
            np_mean, np_std = qb.benchmark_implementation(qb.categorize_by_quantiles_cpu, mat)
            nb_mean, nb_std = qb.benchmark_implementation(
                lambda x: qb.categorize_by_quantiles(x, use_gpu=False), mat
            )
            entry: Dict[str, Any] = {
                "resolution": f"{h}x{w}",
                "numpy_ms": [round(float(np_mean), 2), round(float(np_std), 2)],
                "numba_ms": [round(float(nb_mean), 2), round(float(nb_std), 2)],
            }
            if qb.HAS_TORCH_CUDA:
                pt_mean, pt_std = qb.benchmark_implementation(
                    lambda x: qb.categorize_by_quantiles(x, use_torch=True), mat
                )
                entry["pytorch_ms"] = [round(float(pt_mean), 2), round(float(pt_std), 2)]
            quantile_res.append(entry)
            print(f"[quantile][{h}x{w}] {entry}")

    out_path = out_root / "eval_overhead.json"
    _save_json(out_path, {"flops_fig6b_fig11": flops_res, "quantile_table6_8": quantile_res})
    print(f"[eval-overhead] Saved {out_path}")


# ---------------------------------------------------------------------------
# Subcommand 11: summary
# ---------------------------------------------------------------------------
def _fmt_num(val: Any, decimals: int = 3) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(val):
        return f"{val:.{decimals}f}"
    return "-"


def _fmt_ms_pair(pair: Any) -> str:
    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
        m = _fmt_num(pair[0], 2)
        s = _fmt_num(pair[1], 2)
        return f"{m} ± {s}" if m != "-" and s != "-" else m
    return _fmt_num(pair, 2)


def cmd_summary(args: argparse.Namespace) -> None:
    out_root = get_output_dir()
    lines = ["# How2Compress A100 Reproduction Summary", ""]

    mot17 = _load_json(out_root / "eval_mot17.json")
    if isinstance(mot17, dict) and mot17:
        lines.append("## Table 3 & Table 4: MOT17 Bitrate, Detection mAP & SSIM")
        lines.append("")
        lines.append(
            "| Seq | Uni (Mbps) | AccMPEG (Mbps / q) | AQ (Mbps) | Ours (Mbps) | Saving% (Paper) | Ours mAP50 (Uni) | Ours SSIM (Paper) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for seq, raw_d in mot17.items():
            d = raw_d if isinstance(raw_d, dict) else {}
            br = d.get("bitrates_mbps") or {}
            sav = d.get("saving_pct_vs_uni") or {}
            det = d.get("detection") or {}
            ssim = d.get("ssim_vs_qp25") or {}
            p3 = PAPER_TABLE3_MOT17.get(seq) or {}
            p4 = PAPER_TABLE4_SSIM.get(seq) or {}
            q_used = d.get("accmpeg_quantile")
            if q_used is None:
                q_used = PAPER_ACCMPEG_QUANTILE.get(seq)
            acc_br = br.get("accmpeg")
            acc_str = (
                f"{_fmt_num(acc_br, 3)} (q={q_used:g})"
                if (isinstance(acc_br, (int, float)) and isinstance(q_used, (int, float)))
                else _fmt_num(acc_br, 3)
            )
            ours_m50 = (det.get("ours") or {}).get("map50_gt")
            uni_m50 = (det.get("uni") or {}).get("map50_gt")
            ours_sav = sav.get("ours")
            paper_sav = p3.get("saving_pct")
            ours_sav_str = f"{ours_sav}%" if ours_sav is not None else "-"
            paper_sav_str = f"{paper_sav}%" if paper_sav is not None else "-"
            lines.append(
                f"| {seq} | {_fmt_num(br.get('uni'), 3)} | {acc_str} | "
                f"{_fmt_num(br.get('aq'), 3)} | {_fmt_num(br.get('ours'), 3)} | "
                f"{ours_sav_str} ({paper_sav_str}) | "
                f"{_fmt_num(ours_m50, 3)} ({_fmt_num(uni_m50, 3)}) | "
                f"{_fmt_num(ssim.get('ours'), 3)} ({p4.get('ours', '-')}) |"
            )
        lines.append("")

    vd = _load_json(out_root / "eval_visdrone.json")
    if isinstance(vd, dict) and vd:
        lines.append("## Table 3: VisDrone Zero-Shot Bitrate & Detection")
        lines.append("")
        lines.append("| Seq | Uni (Mbps) | AccMPEG | AQ | Ours (Mbps) | Saving% (Paper) | Ours mAP50 (Uni) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for seq, raw_d in vd.items():
            d = raw_d if isinstance(raw_d, dict) else {}
            br = d.get("bitrates_mbps") or {}
            sav = d.get("saving_pct_vs_uni") or {}
            det = d.get("detection") or {}
            p3 = PAPER_TABLE3_VISDRONE.get(seq) or {}
            ours_sav = sav.get("ours")
            paper_sav = p3.get("saving_pct")
            ours_sav_str = f"{ours_sav}%" if ours_sav is not None else "-"
            paper_sav_str = f"{paper_sav}%" if paper_sav is not None else "-"
            ours_m50 = (det.get("ours") or {}).get("map50")
            uni_m50 = (det.get("uni") or {}).get("map50")
            lines.append(
                f"| {seq} | {_fmt_num(br.get('uni'), 2)} | {_fmt_num(br.get('accmpeg'), 2)} | "
                f"{_fmt_num(br.get('aq'), 2)} | {_fmt_num(br.get('ours'), 2)} | "
                f"{ours_sav_str} ({paper_sav_str}) | "
                f"{_fmt_num(ours_m50, 3)} ({_fmt_num(uni_m50, 3)}) |"
            )
        lines.append("")

    ov = _load_json(out_root / "eval_overhead.json")
    if isinstance(ov, dict) and ov:
        flops_rows = ov.get("flops_fig6b_fig11") or []
        if flops_rows:
            lines.append("## Fig. 6b / Fig. 11: EA Model Computational Overhead")
            lines.append("")
            lines.append("| Model | Res | GFLOPs | GMACs | MACs/px | VRAM (MB) | Latency (ms) |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for raw_row in flops_rows:
                row = raw_row if isinstance(raw_row, dict) else {}
                lines.append(
                    f"| {row.get('model', '-')} | {row.get('res_label', '-')} | "
                    f"{_fmt_num(row.get('gflops'), 2)} | {_fmt_num(row.get('gmacs'), 2)} | "
                    f"{_fmt_num(row.get('macs_per_pixel'), 1)} | "
                    f"{_fmt_num(row.get('peak_gpu_mem_mb'), 1)} | "
                    f"{_fmt_num(row.get('latency_ms_mean'), 2)} |"
                )
            lines.append("")

        q_rows = ov.get("quantile_table6_8") or []
        if q_rows:
            lines.append("## Tables 6–8: Quantile Categorization Latency (ms)")
            lines.append("")
            lines.append("| Resolution | NumPy (ms) | Numba (ms) | PyTorch CUDA (ms) |")
            lines.append("|---|---:|---:|---:|")
            for raw_row in q_rows:
                row = raw_row if isinstance(raw_row, dict) else {}
                lines.append(
                    f"| {row.get('resolution', '-')} | {_fmt_ms_pair(row.get('numpy_ms'))} | "
                    f"{_fmt_ms_pair(row.get('numba_ms'))} | {_fmt_ms_pair(row.get('pytorch_ms'))} |"
                )
            lines.append("")

    tp = _load_json(out_root / "eval_tracking_pose.json")
    if tp:
        lines.append("## Table 9 & Table 10: Generalization to Pose & Tracking")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(tp, indent=2))
        lines.append("```")
        lines.append("")

    abl = _load_json(out_root / "eval_ablations.json")
    if abl:
        lines.append("## Table 5 & Fig. 8: Ablations")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(abl, indent=2))
        lines.append("```")
        lines.append("")

    report_path = out_root / "reproduction_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[summary] Wrote {report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="How2Compress A100 Reproduction CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-mot17")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--frames-per-chunk", type=int, default=25)
    p.add_argument("--aq-crf", type=float, default=None, help="CRF for Codec AQ (defaults to 30)")
    p.add_argument("--skip-h264", action="store_true")
    p.add_argument("--overwrite-h264", action="store_true", help="Re-encode MOT17DetH264/{30,45} single-frame H.264 files")
    p.add_argument("--overwrite-uni", action="store_true", help="Re-encode UNI30CHUNK/uni-*.mp4 flat-QP30 chunks")
    p.add_argument("--overwrite-aq", action="store_true", help="Re-encode UNI30CHUNK/aq-*.mp4 Codec AQ chunks")
    p.set_defaults(func=cmd_prepare_mot17)

    p = sub.add_parser("train-detector")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--base-model", type=str, default="yolov8m.pt")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--frame-stride", type=int, default=2)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--run-name", type=str, default="mot17_qp25")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_train_detector)

    p = sub.add_parser("profile-pet")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--num-frames", type=int, default=1)
    p.add_argument("--device", type=str, default="auto")
    p.set_defaults(func=cmd_profile_pet)

    p = sub.add_parser("train-h2c")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--detector", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--encoder", type=str, default="myh264")
    p.add_argument("--backbone", type=str, default="mobilevitv2", choices=["mobilevitv2", "segformer"])
    p.add_argument("--raw-logits", action="store_true")
    p.add_argument("--no-rer", action="store_true")
    p.add_argument("--use-profiled-pet", action="store_true", help="Load CPU-myh264 PET thresholds from outputs/pet_thresholds.json")
    p.add_argument("--threshold-inside", type=float, default=None, help="Manual THRESHOLD_INSIDE override")
    p.add_argument("--threshold-outside", type=float, default=None, help="Manual THRESHOLD_OUTSIDE override")
    p.add_argument("--explore-decay", type=float, default=None)
    p.add_argument("--tag", type=str, default=None, help="Experiment tag so A/B checkpoints do not overwrite baseline")
    p.add_argument("--name-suffix", type=str, default="")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train_h2c)

    p = sub.add_parser("train-accmpeg")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=14)
    p.add_argument("--quantile", type=float, default=None, help="Override AccMPEG quantile (defaults to Paper per-seq: 0.35 for MOT17-02/04, 0.45 for MOT17-09/10/11/13)")
    p.add_argument("--detector", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--encoder", type=str, default="myh264")
    p.add_argument("--force-accgrad", action="store_true")
    p.add_argument("--skip-val-encode", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train_accmpeg)

    p = sub.add_parser("eval-mot17")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--detector", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--ours-ckpt", type=str, default=None)
    p.add_argument("--accmpeg-ckpt", type=str, default=None)
    p.add_argument("--tag", type=str, default=None, help="Evaluate tagged H2C checkpoints into separate video-result-<tag>/ and eval_mot17_<tag>.json")
    p.add_argument("--ckpt-pick", type=str, default="best", choices=["best", "last"])
    p.add_argument("--frames-per-chunk", type=int, default=25)
    p.add_argument("--skip-encode", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.set_defaults(func=cmd_eval_mot17)

    p = sub.add_parser("eval-visdrone")
    p.add_argument("--seqs", nargs="+", default=list(VISDRONE_VAL_SEQS))
    p.add_argument("--ours-model", type=str, default=None)
    p.add_argument("--accmpeg-model", type=str, default=None)
    p.add_argument("--detector", type=str, default="yolov8m.pt")
    p.add_argument("--aq-crf", type=float, default=None, help="CRF for Codec AQ (defaults to 30)")
    p.add_argument("--overwrite-uni", action="store_true", help="Re-encode VisDrone-UNI30-MP4/uni-*.mp4 flat-QP30 chunks")
    p.add_argument("--overwrite-aq", action="store_true", help="Re-encode VisDrone-UNI30-MP4/aq-*.mp4 Codec AQ chunks")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.set_defaults(func=cmd_eval_visdrone)

    p = sub.add_parser("eval-ablations")
    p.add_argument("--seq", type=str, default="MOT17-02")
    p.add_argument("--which", nargs="+", default=["all"], choices=["all", "rer", "backbone", "backend", "interval"])
    p.add_argument("--decays", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    p.add_argument("--intervals", nargs="+", type=int, default=[0, 1, 5, 10, 30], help="Skip intervals for Fig. 8c (0=every frame, 1=skip 1, etc.)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-detr-chunks", type=int, default=8)
    p.add_argument("--raw-logits", action="store_true")
    p.add_argument("--use-profiled-pet", action="store_true", help="Load CPU-myh264 PET thresholds from outputs/pet_thresholds.json")
    p.add_argument("--threshold-inside", type=float, default=None)
    p.add_argument("--threshold-outside", type=float, default=None)
    p.add_argument("--detector", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.set_defaults(func=cmd_eval_ablations)

    p = sub.add_parser("eval-tracking-pose")
    p.add_argument("--seqs", nargs="+", default=list(MOT17_SEQS))
    p.add_argument("--detector", type=str, default=None)
    p.add_argument("--pose-model", type=str, default="yolo11m-pose.pt")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.set_defaults(func=cmd_eval_tracking_pose)

    p = sub.add_parser("eval-overhead")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--skip-quantile", action="store_true")
    p.set_defaults(func=cmd_eval_overhead)

    p = sub.add_parser("summary")
    p.set_defaults(func=cmd_summary)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
