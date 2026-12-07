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
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from ultralytics import YOLO

import src.utils.metrics as metrics
from src.dataset.dataloader import MOTDataset, collate_fn
from src.model.am_model import AccMpeg
from src.utils.cals import macroblocks_wh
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _init_distributed(device_arg: str) -> Tuple[bool, int, int, torch.device]:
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
    raw_model: AccMpeg,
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
    batch_size: int,
    train_ratio: float,
    resize_factor: int,
    quantile: float,
    num_workers: int = 4,
    eval_encode: bool = True,
):
    device_id = device.index if device.type == "cuda" and device.index is not None else 0
    train_loss: Dict[str, List[float]] = {}
    val_loss: Dict[str, List[float]] = {}
    val_mAP50_95: Dict[str, List[float]] = {}
    val_gt_mAP50_95: Dict[str, List[float]] = {}
    val_bytes: Dict[str, List[int]] = {}
    val_selections: Dict[str, Any] = {}

    for seq in datasets:
        raw_model.load_labels(seq, quantile=quantile)
        dataset.load_sequence(seq)
        train_size = int(train_ratio * len(dataset))
        train_dataset = Subset(dataset, list(range(0, train_size)))
        val_dataset = Subset(dataset, list(range(train_size, len(dataset))))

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
            batch_size=batch_size,
            collate_fn=collate_fn,
            sampler=train_sampler,
            shuffle=train_shuffle,
            num_workers=num_workers,
            drop_last=False,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            sampler=val_sampler,
            shuffle=False,
            num_workers=min(2, num_workers),
            drop_last=False,
        )

        height = dataset.curr_seq_property["height"]
        width = dataset.curr_seq_property["width"]
        mb_w, mb_h = macroblocks_wh(width, height)
        resizer = resize_img_tensor((mb_h * resize_factor, mb_w * resize_factor))

        train_loss.setdefault(seq, [])
        val_loss.setdefault(seq, [])
        val_mAP50_95.setdefault(seq, [])
        val_gt_mAP50_95.setdefault(seq, [])
        val_bytes.setdefault(seq, [])
        val_selections.setdefault(seq, [])

        train_model.train()
        for images, labels, indices in tqdm(
            train_dataloader, desc=f"[AccMPEG TRAIN] EPOCH: {curr_epoch + 1}, SEQ: {seq}"
        ):
            images = images.to(device)
            ems_map, ems_map_v, selections = train_model(resizer(images))
            acc_target = raw_model.label[indices, :].to(device)
            loss = raw_model.loss_fn_det(ems_map_v, acc_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss[seq].append(float(loss.item()))

        train_model.eval()
        for images, labels, indices in tqdm(
            val_dataloader, desc=f"[AccMPEG VAL] EPOCH: {curr_epoch + 1}, SEQ: {seq}"
        ):
            images = images.to(device)
            with torch.no_grad():
                ems_map, ems_map_v, selections = train_model(resizer(images))
                loss = raw_model.loss_fn_det(ems_map_v, raw_model.label[indices, :].to(device))
            val_loss[seq].append(float(loss.item()))
            val_selections[seq].extend(selections)

            if eval_encode:
                targets = _predict_normalized(inferencer, images, person_cls, width, height)
                compressed_images, val_sizes = dataset.enc_and_ret(
                    indices, selections, device_id
                )
                compressed_images = compressed_images.to(device)
                preds = _predict_normalized(
                    inferencer, compressed_images, person_cls, width, height
                )
                mAP = metrics.compute_map_result(preds, labels)
                mAP_gt = metrics.compute_map_result(targets, labels)
                val_mAP50_95[seq].append(float(mAP.map50_95))
                val_gt_mAP50_95[seq].append(float(mAP_gt.map50_95))
                val_bytes[seq].extend(val_sizes)

    return train_loss, val_loss, val_mAP50_95, val_gt_mAP50_95, val_bytes, val_selections


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train AccMPEG baseline on MOT17")
    parser.add_argument("--name", type=str, default=None, help="Experiment name")
    parser.add_argument("--dataset", type=str, default="MOT17-02", help="MOT17 sequence name")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=14)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--resize-factor", type=int, default=4)
    parser.add_argument("--choices", type=int, default=2, help="2 for binary AccMPEG (paper)")
    parser.add_argument("--quantile", type=float, default=0.6, help="AccGrad threshold quantile")
    parser.add_argument("--detector", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None, help="MOT17Det/train directory")
    parser.add_argument("--ref-dir", type=str, default=None, help="MOT17DetH264 QP30 reference directory")
    parser.add_argument("--yuv-dir", type=str, default=None, help="MOT17DetYUV directory")
    parser.add_argument("--label-root", type=str, default=None, help="accmpeg_gt directory")
    parser.add_argument("--output-dir", type=str, default=None, help="Checkpoint output root")
    parser.add_argument("--encoder", type=str, default="auto", choices=["auto", "myh264", "nvenc"])
    parser.add_argument("--raw-logits", action="store_true")
    parser.add_argument("--skip-val-encode", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    seq = args.dataset
    exp_name = args.name or f"exp-accmpeg-{seq}-{args.quantile}q"
    datasets = [seq]

    is_ddp, rank, world_size, device = _init_distributed(args.device)
    set_seed(args.seed + rank)

    data_root = get_data_dir()
    dataset_dir = args.data_dir or str(data_root / "MOT17Det" / "train")
    ref_dir = args.ref_dir or str(data_root / "MOT17DetH264")
    yuv_dir = args.yuv_dir or str(data_root / "MOT17DetYUV")
    label_root = args.label_root or str(data_root / "accmpeg_gt")

    detector_path = resolve_mot_detector(args.detector)
    inferencer = YOLO(detector_path, verbose=False).to(device)
    person_cls = detect_person_class_id(inferencer)

    dataset = MOTDataset(
        dataset_dir=dataset_dir,
        reference_dir=ref_dir,
        yuv_dir=yuv_dir,
        resize_factor=args.resize_factor,
        seq_names=datasets,
        remap_class_id=person_cls,
        encoder_backend=args.encoder,
    )
    dataset.load_sequence(seq)
    mb_w, mb_h = macroblocks_wh(
        dataset.curr_seq_property["width"], dataset.curr_seq_property["height"]
    )

    raw_model = AccMpeg(
        h=mb_h,
        w=mb_w,
        choices=args.choices,
        label_root=label_root,
        raw_logits=args.raw_logits,
    ).to(device)

    if is_ddp:
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        train_model: nn.Module = DDP(
            raw_model, device_ids=[device.index] if device.type == "cuda" else None
        )
    else:
        train_model = raw_model

    optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 32, args.min_lr)

    out_root = Path(args.output_dir) if args.output_dir else (get_pretrained_dir() / "train")
    checkpoint_dir = out_root / exp_name
    writer = None
    if rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "logs").mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(checkpoint_dir / "logs"))
        print(
            f"[train_mb_det_accmpeg] name={exp_name} seq={seq} choices={args.choices} "
            f"quantile={args.quantile} encoder={resolve_encoder_backend(args.encoder)} device={device}"
        )

    if is_ddp:
        dist.barrier()

    history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        (
            train_loss,
            val_loss,
            val_mAP50_95,
            val_gt_mAP50_95,
            val_bytes,
            val_selections,
        ) = train_epoch(
            train_model=train_model,
            raw_model=raw_model,
            inferencer=inferencer,
            person_cls=person_cls,
            optimizer=optimizer,
            dataset=dataset,
            datasets=datasets,
            device=device,
            is_ddp=is_ddp,
            rank=rank,
            world_size=world_size,
            curr_epoch=epoch,
            batch_size=args.batch_size,
            train_ratio=args.train_ratio,
            resize_factor=args.resize_factor,
            quantile=args.quantile,
            num_workers=args.num_workers,
            eval_encode=not args.skip_val_encode,
        )
        scheduler.step()

        if rank == 0:
            t_loss = float(np.mean(train_loss[seq]))
            v_loss = float(np.mean(val_loss[seq]))
            v_map = float(np.mean(val_mAP50_95[seq])) if val_mAP50_95[seq] else 0.0
            v_gt = float(np.mean(val_gt_mAP50_95[seq])) if val_gt_mAP50_95[seq] else 0.0
            delta = v_map - v_gt
            v_sz = float(np.mean(val_bytes[seq])) if val_bytes[seq] else 0.0
            ckpt_file = checkpoint_dir / f"{epoch}-{delta:.4f}.pth"
            torch.save(raw_model.state_dict(), str(ckpt_file))
            if v_loss <= best_val_loss:
                best_val_loss = v_loss
                torch.save(raw_model.state_dict(), str(checkpoint_dir / "best.pth"))
            torch.save(raw_model.state_dict(), str(checkpoint_dir / "last.pth"))

            entry = {
                "epoch": epoch + 1,
                "train_loss": t_loss,
                "val_loss": v_loss,
                "val_mAP50_95": v_map,
                "val_gt_mAP50_95": v_gt,
                "delta": delta,
                "val_avg_bytes": v_sz,
                "checkpoint": str(ckpt_file),
            }
            history.append(entry)
            print(
                f"[AccMPEG EPOCH {epoch + 1}/{args.epochs}] {seq}: "
                f"train_loss={t_loss:.4f} val_loss={v_loss:.4f} "
                f"val_mAP50_95={v_map:.4f} (raw={v_gt:.4f}) val_bytes={v_sz:.0f}"
            )
            if writer is not None:
                writer.add_scalar(f"train-loss/{seq}", t_loss, epoch)
                writer.add_scalar(f"val-loss/{seq}", v_loss, epoch)
                writer.flush()

        if is_ddp:
            dist.barrier()

    summary = {
        "name": exp_name,
        "dataset": seq,
        "choices": args.choices,
        "quantile": args.quantile,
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
    if is_ddp:
        dist.destroy_process_group()
    return summary


if __name__ == "__main__":
    main()
