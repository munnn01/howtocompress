from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import AutoModelForImageClassification

from src.model.utils import ems2selections
from src.utils.paths import get_data_dir


class AccMpeg(nn.Module):
    def __init__(
        self,
        h: int,
        w: int,
        choices: int = 2,
        label_root: Optional[str] = None,
        raw_logits: bool = False,
    ):
        super().__init__()
        self.model = AutoModelForImageClassification.from_pretrained(
            "google/mobilenet_v2_1.0_224"
        )
        self.model.classifier = nn.Linear(1280, choices * h * w, bias=True)
        self.label_root = label_root or str(get_data_dir() / "accmpeg_gt")
        self.h = h
        self.w = w
        self.choices = choices
        self.raw_logits = bool(raw_logits)
        self.label: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor):
        output = self.model(x)
        logits = rearrange(
            output.logits, "b (c h w) -> b c h w", h=self.h, w=self.w, c=self.choices
        )
        probs = F.softmax(logits, dim=1)
        _, ems_map_indices = torch.max(probs, dim=1)
        ems_map_indices = rearrange(ems_map_indices, "b h w -> b (h w)")
        if self.raw_logits:
            ems_map_v = rearrange(logits, "b p h w -> b (h w) p")
        else:
            ems_map_v = rearrange(probs, "b p h w -> b (h w) p")

        selections = ems2selections(ems_map_indices.detach().cpu().numpy())
        if self.choices == 2:
            offset_selections = [
                [(idx, 4 if int(choice) == 1 else 0) for idx, choice in selection]
                for selection in selections
            ]
        else:
            offset_selections = selections
        return ems_map_indices, ems_map_v, offset_selections

    def load_labels(self, dataset: str, quantile: float = 0.6) -> torch.Tensor:
        path = os.path.join(self.label_root, f"{dataset}-{quantile}q.txt")
        label = np.loadtxt(path, delimiter=" ", dtype=int)
        if label.ndim == 1:
            label = label[None, :]
        self.label = torch.from_numpy(label).to(torch.long)
        return self.label

    def loss_fn_det(
        self, ems_map_v: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        ems_map_v = rearrange(ems_map_v, "b n p -> (b n) p")
        labels = labels.flatten().long()
        return F.cross_entropy(ems_map_v, labels, reduction="mean")
