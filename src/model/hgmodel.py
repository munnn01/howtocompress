from __future__ import annotations

from typing import Any, List, Optional, Tuple

import supervision as sv
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import MobileViTV2Model, SegformerModel

from src.model.utils import ems2selections


def _build_transition_tables(
    num_levels: int = 5, lambda_param: float = 0.3
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact 5x5 upward/downward exponential sampling tables for RER.

    Row `c` of `p_up` gives P(new_c | current=c) matching:
        c + sample_choices(num_levels - c, reverse=True, lambda_param=lambda_param)
    Row `c` of `p_down` gives P(new_c | current=c) matching:
        sample_choices(c + 1, reverse=False, lambda_param=lambda_param)
    """
    p_up = torch.zeros((num_levels, num_levels), dtype=torch.float32)
    p_down = torch.zeros((num_levels, num_levels), dtype=torch.float32)

    for c in range(num_levels):
        # Upward: span = num_levels - c, reverse=True -> weight = [span-1, ..., 0]
        up_span = num_levels - c
        up_w = torch.arange(up_span, dtype=torch.float32)
        up_w = up_span - up_w - 1
        up_probs = torch.exp(-lambda_param * up_w)
        up_probs = up_probs / up_probs.sum()
        p_up[c, c:] = up_probs

        # Downward: span = c + 1, reverse=False -> weight = [0, 1, ..., c]
        down_span = c + 1
        down_w = torch.arange(down_span, dtype=torch.float32)
        down_probs = torch.exp(-lambda_param * down_w)
        down_probs = down_probs / down_probs.sum()
        p_down[c, : c + 1] = down_probs

    return p_up, p_down


class _BaseEAModel(nn.Module):
    """Shared RER exploration and loss logic across EA backbones."""

    def __init__(
        self,
        threshold_inside: float = 0.7,
        threshold_outside: float = 0.75,
        raw_logits: bool = False,
        use_rer: bool = True,
        lambda_param: float = 0.3,
    ):
        super().__init__()
        self.output_size: Optional[Tuple[int, int]] = None
        self.threshold_inside = float(threshold_inside)
        self.threshold_outside = float(threshold_outside)
        # raw_logits=False preserves the released repo's softmax->cross_entropy
        # behavior (soft regularization); raw_logits=True passes unnormalized
        # logits directly to F.cross_entropy.
        self.raw_logits = bool(raw_logits)
        self.use_rer = bool(use_rer)
        self.lambda_param = float(lambda_param)
        p_up, p_down = _build_transition_tables(5, lambda_param=self.lambda_param)
        self.register_buffer("_p_up", p_up, persistent=False)
        self.register_buffer("_p_down", p_down, persistent=False)

    def set_output_size(self, size: Tuple[int, int]) -> None:
        self.output_size = size

    def _head_to_outputs(
        self, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[Tuple[int, int]]]]:
        probs = F.softmax(logits, dim=1)
        _, ems_map_indices = torch.max(probs, dim=1)
        ems_map_indices = rearrange(ems_map_indices, "b h w -> b (h w)")
        if self.raw_logits:
            ems_map_v = rearrange(logits, "b p h w -> b (h w) p")
        else:
            ems_map_v = rearrange(probs, "b p h w -> b (h w) p")
        selections = ems2selections(ems_map_indices.detach().cpu().numpy())
        return ems_map_indices, ems_map_v, selections

    def loss_fn_det(
        self,
        ems_map_indices: torch.Tensor,
        ems_map_v: torch.Tensor,
        reward_mapping: torch.Tensor,
        weight_mAP: torch.Tensor,
        mAP: Any,
        adjusted_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        # loss1 logs downstream mAP deviation (non-differentiable scalar, as in released code)
        map_val = float(getattr(mAP, "map50_95", 0.0))
        loss1 = (
            -torch.log(
                torch.clamp(
                    torch.tensor(map_val, device=ems_map_v.device, dtype=ems_map_v.dtype),
                    min=0.01,
                    max=0.99,
                )
            )
            * weight_mAP.to(ems_map_v.device)
        )

        # loss2 aligns predicted emphasis distribution with RER proxy emphasis target
        ems_flat = rearrange(ems_map_v, "b n p -> (b n) p")
        target_flat = rearrange(adjusted_indices, "b n -> (b n)").long()
        loss2 = (
            F.cross_entropy(
                ems_flat,
                target_flat,
                weight=reward_mapping.to(ems_map_v.device, dtype=ems_map_v.dtype),
                reduction="mean",
            )
            * 5.0
        )

        total_loss = loss1 + loss2
        return total_loss, float(loss1.detach().item()), float(loss2.detach().item())

    def get_adjusted_labels(
        self,
        labels: List[sv.Detections],
        emp_map_indices: torch.Tensor,
        ssim_diffs: torch.Tensor,
        mb_h: int,
        mb_w: int,
        prob: float = 0.7,
    ) -> torch.Tensor:
        """Vectorized Region-aware Emphasis Routing (RER) proxy target update.

        Numerically equivalent to the original macroblock loop for all in-bounds
        bounding boxes, while clamping out-of-bounds/negative MOT17 box coords
        safely and eliminating the O(B * H * W) Python loop.

        When `self.use_rer` is False (Table 5 ablation: w/o RER, PET only), all
        macroblocks are updated uniformly without RoI/BG partitioning.
        """
        assert (
            len(labels) == emp_map_indices.shape[0] == ssim_diffs.shape[0]
        ), f"labels: {len(labels)}, emp_map_indices: {emp_map_indices.shape[0]}, ssim_diffs: {ssim_diffs.shape[0]}"
        assert (
            emp_map_indices.shape[1] == ssim_diffs.shape[1] == mb_h * mb_w
        ), f"emp_map_indices: {emp_map_indices.shape[1]}, ssim_diffs: {ssim_diffs.shape[1]}, mb_h: {mb_h}, mb_w: {mb_w}"

        device = emp_map_indices.device
        b, n = emp_map_indices.shape
        emp = emp_map_indices.long().clamp(0, 4)
        ssim_d = ssim_diffs.to(device)

        # Sample upward & downward candidates in parallel for every macroblock
        p_up = self._p_up.to(device)
        p_down = self._p_down.to(device)
        emp_flat = emp.reshape(-1)
        up_samples = torch.multinomial(p_up[emp_flat], num_samples=1).reshape(b, n)
        down_samples = torch.multinomial(p_down[emp_flat], num_samples=1).reshape(b, n)

        inc = (emp + 1).clamp(0, 4)
        dec = (emp - 1).clamp(0, 4)
        explore = torch.rand((b, n), device=device) < float(prob)

        if not self.use_rer:
            # Table 5 ablation (w/o RER): treat all macroblocks uniformly using PET
            bg_high_ssim = ssim_d > self.threshold_outside
            down_step = torch.where(explore, down_samples, dec)
            return torch.where(bg_high_ssim, down_step, inc).contiguous()

        # Build RoI boolean mask (B, mb_h, mb_w) with safe coordinate clamping
        in_mask = torch.zeros((b, mb_h, mb_w), dtype=torch.bool)
        scale_factor = torch.tensor([mb_w, mb_h, mb_w, mb_h], dtype=torch.float32)
        for bi, label in enumerate(labels):
            xyxy_np = getattr(label, "xyxy", None)
            if xyxy_np is None or len(xyxy_np) == 0:
                continue
            xyxy = torch.as_tensor(xyxy_np, dtype=torch.float32)
            coords = torch.ceil(xyxy * scale_factor).to(torch.int64)
            coords[:, [0, 2]] = coords[:, [0, 2]].clamp(0, mb_w)
            coords[:, [1, 3]] = coords[:, [1, 3]].clamp(0, mb_h)
            for bbox in coords:
                x1, y1, x2, y2 = (
                    int(bbox[0].item()),
                    int(bbox[1].item()),
                    int(bbox[2].item()),
                    int(bbox[3].item()),
                )
                if x2 > x1 and y2 > y1:
                    in_mask[bi, y1:y2, x1:x2] = True
        in_mask_flat = in_mask.view(b, n).to(device)

        # RoI branch: if ssim < threshold_inside -> explore upward or +1; else keep
        roi_need_boost = ssim_d < self.threshold_inside
        roi_boosted = torch.where(explore, up_samples, inc)
        roi_out = torch.where(roi_need_boost, roi_boosted, emp)

        # BG branch: if ssim > threshold_outside -> explore downward or -1; else +1
        bg_can_compress = ssim_d > self.threshold_outside
        bg_compressed = torch.where(explore, down_samples, dec)
        bg_out = torch.where(bg_can_compress, bg_compressed, inc)

        adjusted = torch.where(in_mask_flat, roi_out, bg_out)
        return adjusted.contiguous()

    def noisy_adjustment(
        self,
        emp_map_indices: torch.Tensor,
        mb_h: int = 16,
        mb_w: int = 16,
        lambda_param: float = 0.4,
    ) -> torch.Tensor:
        device = emp_map_indices.device
        b = emp_map_indices.shape[0]
        p_up, _ = _build_transition_tables(5, lambda_param=lambda_param)
        p_up = p_up.to(device)
        emp_flat = emp_map_indices.long().clamp(0, 4).reshape(-1)
        return (
            torch.multinomial(p_up[emp_flat], num_samples=1)
            .reshape(b, mb_h * mb_w)
            .contiguous()
        )

    def sample_choices(
        self,
        span: int,
        reverse: bool = False,
        num_samples: int = 1,
        lambda_param: float = 0.3,
    ) -> torch.Tensor:
        weight = torch.arange(span, dtype=torch.float32)
        if reverse:
            weight = span - weight - 1
        weights = torch.exp(-lambda_param * weight)
        weights = weights / weights.sum()
        return torch.multinomial(weights, num_samples=num_samples, replacement=True)


class MobileVitV2(_BaseEAModel):
    def __init__(
        self,
        pretrain_model: str = "apple/mobilevitv2-1.0-imagenet1k-256",
        threshold_inside: float = 0.7,
        threshold_outside: float = 0.75,
        raw_logits: bool = False,
        use_rer: bool = True,
    ):
        super().__init__(
            threshold_inside=threshold_inside,
            threshold_outside=threshold_outside,
            raw_logits=raw_logits,
            use_rer=use_rer,
        )
        self.model = MobileViTV2Model.from_pretrained(pretrain_model)
        self.conv = nn.Conv2d(512, 5, 1, 1, 0)

    def forward(self, images: torch.Tensor):
        assert self.output_size is not None, "output size is not set"
        outputs = self.model(images)
        ems_map = F.interpolate(
            outputs.last_hidden_state, self.output_size, mode="bilinear"
        )
        logits = self.conv(ems_map)
        return self._head_to_outputs(logits)


class SegformerEA(_BaseEAModel):
    """SegFormer-B0 Emphasis Assignment backbone for Fig. 8a backbone ablation."""

    def __init__(
        self,
        pretrain_model: str = "nvidia/mit-b0",
        threshold_inside: float = 0.7,
        threshold_outside: float = 0.75,
        raw_logits: bool = False,
        use_rer: bool = True,
    ):
        super().__init__(
            threshold_inside=threshold_inside,
            threshold_outside=threshold_outside,
            raw_logits=raw_logits,
            use_rer=use_rer,
        )
        self.model = SegformerModel.from_pretrained(pretrain_model)
        hidden_ch = int(self.model.config.hidden_sizes[-1])
        self.conv = nn.Conv2d(hidden_ch, 5, 1, 1, 0)

    def forward(self, images: torch.Tensor):
        assert self.output_size is not None, "output size is not set"
        outputs = self.model(pixel_values=images)
        ems_map = F.interpolate(
            outputs.last_hidden_state, self.output_size, mode="bilinear"
        )
        logits = self.conv(ems_map)
        return self._head_to_outputs(logits)
