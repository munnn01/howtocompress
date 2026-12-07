from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np
import supervision as sv


@dataclass
class SimpleMapResult:
    map50_95: float = 0.0
    map75: float = 0.0
    map50: float = 0.0


def _safe_float(val: Any) -> float:
    if val is None:
        return 0.0
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if np.isfinite(f) else 0.0


def _sanitize_detections(det: sv.Detections, require_confidence: bool) -> sv.Detections:
    """Ensure xyxy, class_id, and (optionally) confidence are valid numpy arrays even when empty."""
    n = len(det)
    if n == 0 or det.xyxy is None or det.xyxy.size == 0:
        return sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32) if require_confidence else None,
            class_id=np.empty((0,), dtype=int),
        )
    xyxy = np.asarray(det.xyxy, dtype=np.float32).copy()
    class_id = (
        np.asarray(det.class_id, dtype=int).copy()
        if det.class_id is not None
        else np.zeros(n, dtype=int)
    )
    if require_confidence:
        conf = (
            np.asarray(det.confidence, dtype=np.float32).copy()
            if det.confidence is not None
            else np.ones(n, dtype=np.float32)
        )
    else:
        conf = (
            np.asarray(det.confidence, dtype=np.float32).copy()
            if det.confidence is not None
            else None
        )
    return sv.Detections(xyxy=xyxy, confidence=conf, class_id=class_id)


def normalize_detections(det: sv.Detections, rs: Tuple[int, int]) -> sv.Detections:
    """Normalize sv.Detections xyxy coordinates to [0, 1] for computing mAP.

    Args:
        det: original sv.Detections
        rs: resolution (width, height)

    Returns:
        normalized sv.Detections
    """
    if len(det) == 0 or det.xyxy is None or det.xyxy.size == 0:
        return det
    width = float(rs[0])
    height = float(rs[1])
    xyxy = det.xyxy.astype(np.float32, copy=True)
    xyxy[:, [0, 2]] /= width
    xyxy[:, [1, 3]] /= height
    det.xyxy = xyxy
    return det


def remap_detections_class(
    det: sv.Detections, target_class_id: int
) -> sv.Detections:
    """Return a copy of detections with all class_ids set to target_class_id."""
    if len(det) == 0:
        return det
    return sv.Detections(
        xyxy=det.xyxy.copy(),
        confidence=det.confidence.copy() if det.confidence is not None else None,
        class_id=np.full(len(det), int(target_class_id), dtype=int),
        tracker_id=det.tracker_id.copy() if det.tracker_id is not None else None,
        data=dict(det.data) if det.data is not None else {},
    )


def compute_map_result(
    predictions: List[sv.Detections],
    targets: List[sv.Detections],
    class_agnostic: bool = False,
) -> SimpleMapResult:
    """Compute COCO mAP compatibly across supervision <0.26 and >=0.26 (incl. 0.32.x).

    Returns a SimpleMapResult exposing `.map50_95`, `.map75`, and `.map50`.
    """
    if not predictions or not targets:
        return SimpleMapResult(0.0, 0.0, 0.0)

    safe_preds = [_sanitize_detections(p, require_confidence=True) for p in predictions]
    safe_targets = [_sanitize_detections(t, require_confidence=False) for t in targets]

    # Modern supervision (>=0.26, e.g. 0.32.3): sv.metrics.MeanAveragePrecision
    metrics_mod = getattr(sv, "metrics", None)
    if metrics_mod is not None and hasattr(metrics_mod, "MeanAveragePrecision"):
        metric = metrics_mod.MeanAveragePrecision(class_agnostic=class_agnostic)
        res = metric.update(safe_preds, safe_targets).compute()
        return SimpleMapResult(
            map50_95=_safe_float(getattr(res, "map50_95", 0.0)),
            map75=_safe_float(getattr(res, "map75", 0.0)),
            map50=_safe_float(getattr(res, "map50", 0.0)),
        )

    # Legacy supervision (<=0.25.x): top-level sv.MeanAveragePrecision.from_detections
    if hasattr(sv, "MeanAveragePrecision"):
        res = sv.MeanAveragePrecision.from_detections(safe_preds, safe_targets)
        return SimpleMapResult(
            map50_95=_safe_float(getattr(res, "map50_95", 0.0)),
            map75=_safe_float(getattr(res, "map75", 0.0)),
            map50=_safe_float(getattr(res, "map50", 0.0)),
        )

    raise RuntimeError("Installed supervision package lacks MeanAveragePrecision API.")


def compute_mAP(
    predictions: List[sv.Detections],
    frame_idxs: List[int],
    targets: List[sv.Detections],
    class_agnostic: bool = False,
) -> SimpleMapResult:
    corresponding_targets = [targets[idx] for idx in frame_idxs]
    assert len(predictions) == len(
        corresponding_targets
    ), f"compute mAP wrong, predictions length is different from target length {len(predictions)}, {len(corresponding_targets)}"
    return compute_map_result(
        predictions, corresponding_targets, class_agnostic=class_agnostic
    )


def yolo2sv(results) -> List[sv.Detections]:
    return [sv.Detections.from_ultralytics(result) for result in results]
