from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from easydict import EasyDict as edict
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from ultralytics import YOLO

import src.utils.metrics as metrics
from src.dataset.dataloader import MOTDataset, collate_fn
from src.model.hgmodel import MobileVitV2, SegformerEA
from src.model.utils import ems2selections
from src.utils.cals import macroblocks_wh, mb_ssim
from src.utils.image_ops import resize_img_tensor
from src.utils.paths import (
    detect_person_class_id,
    get_data_dir,
    get_device,
    get_pretrained_dir,
    resolve_encoder_backend,
    resolve_mot_detector,
)

try:
    import wandb
except ImportError:
    wandb = None


QMIN = 30
QMAX = 45


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed(device_arg: str) -> Tuple[bool, int, int, torch.device]:
    """Initialize DDP when launched via torchrun, otherwise run single-GPU/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return True, rank, world_size, device
    return False, 0, 1, torch.device(get_device(device_arg))


def _predict_normalized(
    inferencer: YOLO,
    images: torch.Tensor,
    person_cls: int,
    width: int,
    height: int,
) -> List[Any]:
    # MOTDataset/OpenCV tensors are BGR; Ultralytics expects RGB for torch.Tensor inputs.
    results = inferencer.predict(images.flip(1), classes=[person_cls], verbose=False)
    dets = metrics.yolo2sv(results)
    return [metrics.normalize_detections(det, (width, height)) for det in dets]


def train_epoch(
    train_model: nn.Module,
    raw_model: MobileVitV2 | SegformerEA,
    inferencer: YOLO,
    person_cls: int,
    optimizer: torch.optim.Optimizer,
    dataset: MOTDataset,
    datasets: List[str],
    device: torch.device,
    is_ddp: bool,
    rank: int,
    world_size: int,
    curr_epoch: int,
    cfg: edict,
    num_workers: int = 4,
):
    device_id = device.index if device.type == "cuda" and device.index is not None else 0

    train_detections: Dict[str, Any] = {}
    val_detections: Dict[str, Any] = {}
    train_selections: Dict[str, Any] = {}
    val_selections: Dict[str, Any] = {}

    train_mean_mAP50_95: Dict[str, List[float]] = {}
    train_mean_mAP75: Dict[str, List[float]] = {}
    train_mean_mAP50: Dict[str, List[float]] = {}

    val_mean_mAP50_95: Dict[str, List[float]] = {}
    val_mean_mAP75: Dict[str, List[float]] = {}
    val_mean_mAP50: Dict[str, List[float]] = {}
    val_mean_gt_mAP50_95: Dict[str, List[float]] = {}
    val_mean_gt_mAP75: Dict[str, List[float]] = {}
    val_mean_gt_mAP50: Dict[str, List[float]] = {}
    val_mean_ref_mAP50_95: Dict[str, List[float]] = {}

    train_loss: Dict[str, List[float]] = {}
    train_loss1: Dict[str, List[float]] = {}
    train_loss2: Dict[str, List[float]] = {}

    val_loss: Dict[str, List[float]] = {}
    val_loss1: Dict[str, List[float]] = {}
    val_loss2: Dict[str, List[float]] = {}

    train_compressed_images_size: Dict[str, List[int]] = {}
    val_compressed_images_size: Dict[str, List[int]] = {}

    for seq in datasets:
        dataset.load_sequence(seq)
        train_size = int(cfg.TRAIN_RATIO * len(dataset))
        train_indices = list(range(0, train_size))
        val_indices = list(range(train_size, len(dataset)))
        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset, val_indices)

        if is_ddp:
            train_sampler = DistributedSampler(
                train_dataset, num_replicas=world_size, rank=rank, shuffle=True
            )
            val_sampler = DistributedSampler(
                val_dataset, num_replicas=world_size, rank=rank, shuffle=False
            )
            train_sampler.set_epoch(curr_epoch)
            val_sampler.set_epoch(curr_epoch)
            train_shuffle = False
        else:
            train_sampler = None
            val_sampler = None
            train_shuffle = True

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=cfg.BATCH_SIZE,
            collate_fn=collate_fn,
            sampler=train_sampler,
            shuffle=train_shuffle,
            num_workers=num_workers,
            drop_last=False,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=cfg.BATCH_SIZE,
            collate_fn=collate_fn,
            sampler=val_sampler,
            shuffle=False,
            num_workers=min(2, num_workers),
            drop_last=False,
        )

        height = dataset.curr_seq_property["height"]
        width = dataset.curr_seq_property["width"]
        reward_mapping = torch.exp(torch.tensor(cfg.REWARD_MAPPING, dtype=torch.float32)).to(device)
        weight_mAP = torch.tensor(cfg.WEIGHT_MAP, dtype=torch.float32).to(device)

        for store in (
            train_loss,
            train_loss1,
            train_loss2,
            val_loss,
            val_loss1,
            val_loss2,
            train_mean_mAP50_95,
            train_mean_mAP75,
            train_mean_mAP50,
            val_mean_mAP50_95,
            val_mean_mAP75,
            val_mean_mAP50,
            val_mean_gt_mAP50_95,
            val_mean_gt_mAP75,
            val_mean_gt_mAP50,
            val_mean_ref_mAP50_95,
            train_selections,
            val_selections,
            train_compressed_images_size,
            val_compressed_images_size,
        ):
            store.setdefault(seq, [])
        train_detections.setdefault(seq, [[], []])
        val_detections.setdefault(seq, [[], []])

        train_model.train()
        step = 0
        mb_w, mb_h = macroblocks_wh(width, height)
        resizer = resize_img_tensor((mb_h * cfg.RESIZE_FACTOR, mb_w * cfg.RESIZE_FACTOR))
        raw_model.set_output_size((mb_h, mb_w))

        for images, labels, indices in tqdm(
            train_dataloader, desc=f"[TRAIN] EPOCH: {curr_epoch + 1}, SEQ: {seq}"
        ):
            images = images.to(device)
            ems_map, ems_map_v, selections = train_model(resizer(images))

            compressed_images, _ = dataset.enc_and_ret(
                indices, selections, device_id, QMIN, QMAX
            )
            compressed_images = compressed_images.to(device)

            ssim_diffs, _ = mb_ssim(compressed_images, images)
            explore_p = max(cfg.EXPLORE_PROB - cfg.EXPLORE_DECAY * step, 0.1)
            adjust_indices = raw_model.get_adjusted_labels(
                labels, ems_map, ssim_diffs, mb_h, mb_w, explore_p
            )
            selections = ems2selections(adjust_indices.detach().cpu().numpy())
            compressed_images, compressed_images_size = dataset.enc_and_ret(
                indices, selections, device_id, QMIN, QMAX
            )
            compressed_images = compressed_images.to(device)

            preds = _predict_normalized(inferencer, compressed_images, person_cls, width, height)
            mAP = metrics.compute_map_result(preds, labels)

            loss, loss1, loss2 = raw_model.loss_fn_det(
                ems_map,
                ems_map_v,
                reward_mapping,
                weight_mAP,
                mAP,
                adjust_indices,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1

            train_loss[seq].append(float(loss.item()))
            train_loss1[seq].append(float(loss1))
            train_loss2[seq].append(float(loss2))
            train_mean_mAP50_95[seq].append(float(mAP.map50_95))
            train_mean_mAP75[seq].append(float(mAP.map75))
            train_mean_mAP50[seq].append(float(mAP.map50))
            train_detections[seq][0].extend(preds)
            train_detections[seq][1].extend(labels)
            train_selections[seq].extend(selections)
            train_compressed_images_size[seq].extend(compressed_images_size)

        # Validation
        train_model.eval()
        for images, labels, indices in tqdm(
            val_dataloader, desc=f"[VAL] EPOCH: {curr_epoch + 1}, SEQ: {seq}"
        ):
            images = images.to(device)
            with torch.no_grad():
                ems_map, ems_map_v, selections = train_model(resizer(images))

            targets = _predict_normalized(inferencer, images, person_cls, width, height)
            compressed_images, val_sizes = dataset.enc_and_ret(
                indices, selections, device_id, QMIN, QMAX
            )
            compressed_images = compressed_images.to(device)

            ssim_diffs, _ = mb_ssim(compressed_images, images)
            adjust_indices = raw_model.get_adjusted_labels(
                labels, ems_map, ssim_diffs, mb_h, mb_w, prob=0.0
            )

            preds = _predict_normalized(inferencer, compressed_images, person_cls, width, height)
            assert len(preds) == len(targets), (
                f"preds size {len(preds)} != targets size {len(targets)}"
            )
            mAP = metrics.compute_map_result(preds, labels)
            mAP_gt = metrics.compute_map_result(targets, labels)
            mAP_ref = metrics.compute_map_result(preds, targets)

            with torch.no_grad():
                loss, loss1, loss2 = raw_model.loss_fn_det(
                    ems_map,
                    ems_map_v,
                    reward_mapping,
                    weight_mAP,
                    mAP,
                    adjust_indices,
                )

            val_loss[seq].append(float(loss.item()))
            val_loss1[seq].append(float(loss1))
            val_loss2[seq].append(float(loss2))
            val_mean_mAP50_95[seq].append(float(mAP.map50_95))
            val_mean_mAP75[seq].append(float(mAP.map75))
            val_mean_mAP50[seq].append(float(mAP.map50))
            val_mean_gt_mAP50_95[seq].append(float(mAP_gt.map50_95))
            val_mean_gt_mAP75[seq].append(float(mAP_gt.map75))
            val_mean_gt_mAP50[seq].append(float(mAP_gt.map50))
            val_mean_ref_mAP50_95[seq].append(float(mAP_ref.map50_95))
            val_detections[seq][0].extend(preds)
            val_detections[seq][1].extend(labels)
            val_selections[seq].extend(selections)
            val_compressed_images_size[seq].extend(val_sizes)

    return (
        train_loss,
        train_loss1,
        train_loss2,
        val_loss,
        val_loss1,
        val_loss2,
        train_mean_mAP50_95,
        train_mean_mAP75,
        train_mean_mAP50,
        val_mean_mAP50_95,
        val_mean_mAP75,
        val_mean_mAP50,
        val_mean_gt_mAP50_95,
        val_mean_gt_mAP75,
        val_mean_gt_mAP50,
        val_mean_ref_mAP50_95,
        train_detections,
        val_detections,
        train_selections,
        val_selections,
        train_compressed_images_size,
        val_compressed_images_size,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train How2Compress EA model on MOT17")
    parser.add_argument("--config", type=str, required=True, help="Training YAML config file")
    parser.add_argument("--name", type=str, default=None, help="Override experiment NAME")
    parser.add_argument("--seqs", nargs="+", default=None, help="Override DATASETS list")
    parser.add_argument("--epochs", type=int, default=None, help="Override EPOCH")
    parser.add_argument("--batch-size", type=int, default=None, help="Override BATCH_SIZE")
    parser.add_argument("--lr", type=float, default=None, help="Override LR")
    parser.add_argument("--explore-prob", type=float, default=None, help="Override EXPLORE_PROB")
    parser.add_argument("--explore-decay", type=float, default=None, help="Override EXPLORE_DECAY")
    parser.add_argument("--threshold-inside", type=float, default=None, help="Override THRESHOLD_INSIDE")
    parser.add_argument("--threshold-outside", type=float, default=None, help="Override THRESHOLD_OUTSIDE")
    parser.add_argument("--detector", type=str, default=None, help="YOLO detector checkpoint path")
    parser.add_argument("--data-dir", type=str, default=None, help="MOT17Det/train directory")
    parser.add_argument("--ref-dir", type=str, default=None, help="MOT17DetH264 QP30 reference directory")
    parser.add_argument("--yuv-dir", type=str, default=None, help="MOT17DetYUV directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Checkpoint output root")
    parser.add_argument("--encoder", type=str, default="auto", choices=["auto", "myh264", "nvenc"])
    parser.add_argument("--backbone", type=str, default="mobilevitv2", choices=["mobilevitv2", "segformer"])
    parser.add_argument("--raw-logits", action="store_true", help="Pass raw logits to CE instead of double-softmax")
    parser.add_argument("--no-rer", action="store_true", help="Disable RER RoI/BG routing (Table 5 ablation)")
    parser.add_argument("--device", type=str, default="auto", help="Device for single-GPU mode")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging")
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    with open(args.config, "r") as f:
        cfg = edict(yaml.safe_load(f))

    if args.name is not None:
        cfg.NAME = args.name
    if args.seqs is not None:
        cfg.DATASETS = list(args.seqs)
    if args.epochs is not None:
        cfg.EPOCH = int(args.epochs)
    if args.batch_size is not None:
        cfg.BATCH_SIZE = int(args.batch_size)
    if args.lr is not None:
        cfg.LR = float(args.lr)
    if args.explore_prob is not None:
        cfg.EXPLORE_PROB = float(args.explore_prob)
    if args.explore_decay is not None:
        cfg.EXPLORE_DECAY = float(args.explore_decay)
    if args.threshold_inside is not None:
        cfg.THRESHOLD_INSIDE = float(args.threshold_inside)
    if args.threshold_outside is not None:
        cfg.THRESHOLD_OUTSIDE = float(args.threshold_outside)

    cfg.THRESHOLD_INSIDE = float(cfg.THRESHOLD_INSIDE)
    cfg.THRESHOLD_OUTSIDE = float(cfg.THRESHOLD_OUTSIDE)

    is_ddp, rank, world_size, device = _init_distributed(args.device)
    set_seed(args.seed + rank)

    if args.backbone == "segformer":
        raw_model: nn.Module = SegformerEA(
            threshold_inside=cfg.THRESHOLD_INSIDE,
            threshold_outside=cfg.THRESHOLD_OUTSIDE,
            raw_logits=args.raw_logits,
            use_rer=not args.no_rer,
        ).to(device)
    else:
        raw_model = MobileVitV2(
            threshold_inside=cfg.THRESHOLD_INSIDE,
            threshold_outside=cfg.THRESHOLD_OUTSIDE,
            raw_logits=args.raw_logits,
            use_rer=not args.no_rer,
        ).to(device)

    if is_ddp:
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        train_model: nn.Module = DDP(
            raw_model, device_ids=[device.index] if device.type == "cuda" else None
        )
    else:
        train_model = raw_model

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)
    if rank == 0:
        print(
            f"[train_mb_det] name={cfg.NAME} seqs={cfg.DATASETS} backbone={args.backbone} "
            f"rer={not args.no_rer} raw_logits={args.raw_logits} "
            f"pet=({cfg.THRESHOLD_INSIDE:.4f}, {cfg.THRESHOLD_OUTSIDE:.4f}) "
            f"encoder={resolve_encoder_backend(args.encoder)} "
            f"detector={detector_path} (person_cls={person_cls}) device={device}"
        )

    optimizer = torch.optim.AdamW(train_model.parameters(), lr=cfg.LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 32, cfg.MIN_LR)

    out_root = Path(args.output_dir) if args.output_dir else (get_pretrained_dir() / "train")
    checkpoint_dir = out_root / cfg.NAME

    writer = None
    wb_run = None
    if rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "logs").mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(checkpoint_dir / "logs"))
        if args.wandb and wandb is not None:
            wb_run = wandb.init(project="how2compress", name=cfg.NAME, config=dict(cfg))

    if is_ddp:
        dist.barrier()

    data_root = get_data_dir()
    dataset_dir = args.data_dir or str(data_root / "MOT17Det" / "train")
    ref_dir = args.ref_dir or str(data_root / "MOT17DetH264")
    yuv_dir = args.yuv_dir or str(data_root / "MOT17DetYUV")
    if rank == 0:
        print(f"[train_mb_det] dataset_dir={dataset_dir} ref_dir={ref_dir} yuv_dir={yuv_dir}")

    dataset = MOTDataset(
        dataset_dir=dataset_dir,
        reference_dir=ref_dir,
        yuv_dir=yuv_dir,
        resize_factor=cfg.RESIZE_FACTOR,
        seq_names=cfg.DATASETS,
        remap_class_id=person_cls,
        encoder_backend=args.encoder,
    )

    history: List[Dict[str, Any]] = []
    best_ckpt_path: Optional[str] = None
    best_feasible_bytes = float("inf")
    best_fallback_delta = -np.inf
    found_feasible = False
    acc_tolerance = 0.02  # Paper Eq. (1): |Acc(q) - Acc(raw)| <= 2%

    for epoch in range(cfg.EPOCH):
        (
            train_loss,
            train_loss1,
            train_loss2,
            val_loss,
            val_loss1,
            val_loss2,
            train_mean_mAP50_95,
            train_mean_mAP75,
            train_mean_mAP50,
            val_mean_mAP50_95,
            val_mean_mAP75,
            val_mean_mAP50,
            val_mean_gt_mAP50_95,
            val_mean_gt_mAP75,
            val_mean_gt_mAP50,
            val_mean_ref_mAP50_95,
            train_detections,
            val_detections,
            train_selections,
            val_selections,
            train_compressed_images_size,
            val_compressed_images_size,
        ) = train_epoch(
            train_model=train_model,
            raw_model=raw_model,
            inferencer=inferencer,
            person_cls=person_cls,
            optimizer=optimizer,
            dataset=dataset,
            datasets=cfg.DATASETS,
            device=device,
            is_ddp=is_ddp,
            rank=rank,
            world_size=world_size,
            curr_epoch=epoch,
            cfg=cfg,
            num_workers=args.num_workers,
        )

        scheduler.step()
        if rank == 0:
            vf_path = checkpoint_dir / f"val_log-{cfg.THRESHOLD_INSIDE}-{cfg.THRESHOLD_OUTSIDE}.txt"
            tf_path = checkpoint_dir / f"train_log-{cfg.THRESHOLD_INSIDE}-{cfg.THRESHOLD_OUTSIDE}.txt"
            with open(tf_path, "a", newline="") as tf, open(vf_path, "a", newline="") as vf:
                train_log_writer = csv.writer(tf)
                val_log_writer = csv.writer(vf)
                epoch_entry: Dict[str, Any] = {"epoch": epoch + 1, "seqs": {}}

                for seq in cfg.DATASETS:
                    train_counts = np.bincount(
                        [lv for sel in train_selections[seq] for _, lv in sel], minlength=5
                    )
                    train_pct = (train_counts / max(train_counts.sum(), 1) * 100.0).tolist()
                    val_counts = np.bincount(
                        [lv for sel in val_selections[seq] for _, lv in sel], minlength=5
                    )
                    val_pct = (val_counts / max(val_counts.sum(), 1) * 100.0).tolist()

                    for compress_img_size, selections, mAP50_95, mAP75, mAP50 in zip(
                        train_compressed_images_size[seq],
                        train_selections[seq],
                        train_mean_mAP50_95[seq],
                        train_mean_mAP75[seq],
                        train_mean_mAP50[seq],
                    ):
                        sels = [lv for _, lv in selections]
                        counts = np.bincount(sels, minlength=5)
                        counts = counts / max(counts.sum(), 1) * 100.0
                        train_log_writer.writerow(
                            ("train", epoch + 1, seq, mAP50_95, mAP75, mAP50, compress_img_size, counts.tolist())
                        )

                    for (
                        compress_img_size,
                        selections,
                        mAP50_95,
                        mAP75,
                        mAP50,
                        mAP50_95_gt,
                        mAP75_gt,
                        mAP50_gt,
                    ) in zip(
                        val_compressed_images_size[seq],
                        val_selections[seq],
                        val_mean_mAP50_95[seq],
                        val_mean_mAP75[seq],
                        val_mean_mAP50[seq],
                        val_mean_gt_mAP50_95[seq],
                        val_mean_gt_mAP75[seq],
                        val_mean_gt_mAP50[seq],
                    ):
                        sels = [lv for _, lv in selections]
                        counts = np.bincount(sels, minlength=5)
                        counts = counts / max(counts.sum(), 1) * 100.0
                        val_log_writer.writerow(
                            (
                                "val",
                                epoch + 1,
                                seq,
                                mAP50_95,
                                mAP75,
                                mAP50,
                                mAP50_95_gt,
                                mAP75_gt,
                                mAP50_gt,
                                compress_img_size,
                                mAP50_95 - mAP50_95_gt,
                                counts.tolist(),
                            )
                        )

                    seq_summary = {
                        "train_loss": float(np.mean(train_loss[seq])),
                        "val_loss": float(np.mean(val_loss[seq])),
                        "train_mAP50_95": float(np.mean(train_mean_mAP50_95[seq])),
                        "val_mAP50_95": float(np.mean(val_mean_mAP50_95[seq])),
                        "val_mAP50": float(np.mean(val_mean_mAP50[seq])),
                        "val_gt_mAP50_95": float(np.mean(val_mean_gt_mAP50_95[seq])),
                        "val_gt_mAP50": float(np.mean(val_mean_gt_mAP50[seq])),
                        "val_ref_mAP50_95": float(np.mean(val_mean_ref_mAP50_95[seq])),
                        "train_avg_bytes": float(np.mean(train_compressed_images_size[seq]))
                        if train_compressed_images_size[seq]
                        else 0.0,
                        "val_avg_bytes": float(np.mean(val_compressed_images_size[seq]))
                        if val_compressed_images_size[seq]
                        else 0.0,
                        "train_level_pct": [round(x, 2) for x in train_pct],
                        "val_level_pct": [round(x, 2) for x in val_pct],
                    }
                    epoch_entry["seqs"][seq] = seq_summary
                    print(
                        f"[EPOCH {epoch + 1}/{cfg.EPOCH}] {seq}: "
                        f"val_mAP50={seq_summary['val_mAP50']:.4f} (raw={seq_summary['val_gt_mAP50']:.4f}), "
                        f"val_mAP50_95={seq_summary['val_mAP50_95']:.4f} (raw={seq_summary['val_gt_mAP50_95']:.4f}), "
                        f"val_bytes={seq_summary['val_avg_bytes']:.0f}, levels%={seq_summary['val_level_pct']}"
                    )

                    if writer is not None:
                        writer.add_scalar(f"train-loss/{seq}", seq_summary["train_loss"], epoch)
                        writer.add_scalar(f"val-loss/{seq}", seq_summary["val_loss"], epoch)
                        writer.add_scalar(f"val-mAP50_95/{seq}", seq_summary["val_mAP50_95"], epoch)
                        writer.add_scalar(f"val-mAP50/{seq}", seq_summary["val_mAP50"], epoch)
                        writer.add_scalar(f"val-bytes/{seq}", seq_summary["val_avg_bytes"], epoch)
                        writer.flush()
                    if wb_run is not None:
                        wb_run.log({f"{seq}/{k}": v for k, v in seq_summary.items() if isinstance(v, float)})

            epoch_map50_95 = float(np.mean([np.mean(val_mean_mAP50_95[s]) for s in cfg.DATASETS]))
            epoch_gt_map50_95 = float(np.mean([np.mean(val_mean_gt_mAP50_95[s]) for s in cfg.DATASETS]))
            delta = epoch_map50_95 - epoch_gt_map50_95
            val_byte_means = [
                float(np.mean(val_compressed_images_size[s]))
                for s in cfg.DATASETS
                if val_compressed_images_size[s]
            ]
            epoch_val_bytes = float(np.mean(val_byte_means)) if val_byte_means else float("inf")

            ckpt_file = checkpoint_dir / (
                f"{epoch}-{epoch_gt_map50_95:.4f}+{delta:.4f}-{cfg.THRESHOLD_INSIDE}-{cfg.THRESHOLD_OUTSIDE}.pth"
            )
            torch.save(raw_model.state_dict(), str(ckpt_file))
            epoch_entry["checkpoint"] = str(ckpt_file)
            epoch_entry["delta_mAP50_95"] = delta
            epoch_entry["val_avg_bytes"] = epoch_val_bytes
            history.append(epoch_entry)

            # Paper Eq. (1): minimize bitrate (val_avg_bytes) subject to accuracy drop <= 2%.
            is_feasible = delta >= -acc_tolerance
            is_new_best = False
            if is_feasible:
                if (not found_feasible) or (epoch_val_bytes < best_feasible_bytes):
                    found_feasible = True
                    best_feasible_bytes = epoch_val_bytes
                    is_new_best = True
            elif (not found_feasible) and (delta >= best_fallback_delta or best_ckpt_path is None):
                best_fallback_delta = delta
                is_new_best = True

            if is_new_best:
                best_ckpt_path = str(ckpt_file)
                torch.save(raw_model.state_dict(), str(checkpoint_dir / "best.pth"))
            torch.save(raw_model.state_dict(), str(checkpoint_dir / "last.pth"))

        if is_ddp:
            dist.barrier()

    summary = {
        "name": cfg.NAME,
        "datasets": list(cfg.DATASETS),
        "backbone": args.backbone,
        "use_rer": not args.no_rer,
        "raw_logits": args.raw_logits,
        "threshold_inside": cfg.THRESHOLD_INSIDE,
        "threshold_outside": cfg.THRESHOLD_OUTSIDE,
        "checkpoint_dir": str(checkpoint_dir),
        "best_checkpoint": str(checkpoint_dir / "best.pth"),
        "last_checkpoint": str(checkpoint_dir / "last.pth"),
        "history": history,
    }
    if rank == 0:
        with open(checkpoint_dir / "train_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        if writer is not None:
            writer.close()
        if wb_run is not None:
            wb_run.finish()
    if is_ddp:
        dist.destroy_process_group()
    return summary


if __name__ == "__main__":
    main()
