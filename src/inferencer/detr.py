from __future__ import annotations

from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import supervision as sv
import torch
from transformers import DetrForObjectDetection, DetrImageProcessor

from src.inferencer.base import BaseInferencer
from src.utils.paths import get_device

MODEL_LIST = [
    "50",
    "101",
]


class DETRInferencer(BaseInferencer):
    def __init__(
        self,
        model_size: str = "50",
        device: Optional[str] = None,
        score_threshold: float = 0.5,
    ):
        super().__init__()
        self.model_size = model_size
        self.device = get_device(device)
        self.score_threshold = float(score_threshold)
        self.model, self.processor = self._setup_model()
        self.model.to(self.device).eval()

    def _setup_model(self):
        assert (
            self.model_size in MODEL_LIST
        ), f"detr-resnet-{self.model_size} is not supported, choose one from {MODEL_LIST}"
        model = DetrForObjectDetection.from_pretrained(
            f"facebook/detr-resnet-{self.model_size}", revision="no_timm"
        )
        processor = DetrImageProcessor.from_pretrained(
            f"facebook/detr-resnet-{self.model_size}", revision="no_timm"
        )
        return model, processor

    def predict(
        self,
        frames: Any,
        imgsz: Tuple[int, int] = (1080, 1920),
        target_label: int = 1,
        input_is_bgr_tensor: bool = True,
    ) -> List[sv.Detections]:
        """Predict person detections on a tensor batch (B,C,H,W) or list of RGB images.

        When given a `(B, 3, H_pad, W_pad)` tensor in `[0, 1]` from MOTDataset
        (OpenCV BGR padded to multiple of 16), unpads to `imgsz=(H, W)`, converts
        BGR->RGB if `input_is_bgr_tensor`, and routes through `self.processor`
        for proper ImageNet normalization & resizing.
        """
        model_device = next(self.model.parameters()).device
        orig_h, orig_w = int(imgsz[0]), int(imgsz[1])

        if isinstance(frames, torch.Tensor):
            t = frames.detach().cpu()
            if input_is_bgr_tensor:
                t = t.flip(1)  # BGR -> RGB
            # Unpad macroblock padding back to original (orig_h, orig_w)
            t = t[:, :, :orig_h, :orig_w]
            # Convert to list of uint8 RGB HWC arrays so DetrImageProcessor applies standard resize + normalize
            rgb_list = [
                (img.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                for img in t
            ]
            inputs = self.processor(images=rgb_list, return_tensors="pt")
            batch_size = len(rgb_list)
        else:
            inputs = self.processor(images=frames, return_tensors="pt")
            batch_size = len(frames)

        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor(
            [[orig_h, orig_w] for _ in range(batch_size)],
            device=model_device,
        )
        results = self.processor.post_process_object_detection(
            outputs, threshold=self.score_threshold, target_sizes=target_sizes
        )

        detections_list: List[sv.Detections] = []
        for result in results:
            indices = torch.nonzero(result["labels"] == target_label, as_tuple=True)[0]
            if len(indices) == 0:
                detections_list.append(sv.Detections.empty())
                continue
            ret = {
                "scores": result["scores"][indices].detach().cpu(),
                "labels": result["labels"][indices].detach().cpu(),
                "boxes": result["boxes"][indices].detach().cpu(),
            }
            det = sv.Detections.from_transformers(
                transformers_results=ret, id2label=self.model.config.id2label
            )
            detections_list.append(det)
        return detections_list


if __name__ == "__main__":
    from src.utils.paths import get_data_dir

    detr_inferencer = DETRInferencer("50")
    sample = get_data_dir() / "MOT17Det" / "train" / "MOT17-04" / "img1" / "000001.jpg"
    frame = cv2.imread(str(sample))
    if frame is not None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detr_inferencer.predict([rgb], imgsz=(frame.shape[0], frame.shape[1]))
        print(results)
