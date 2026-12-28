"""Real TorchVision NMS engines and the per-class repair."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torchvision.ops as ops

from .oracle import float64_greedy_iou_oracle
from .validation import PredictionError, validate_numpy_predictions

# TorchVision 0.22.1 torchvision/ops/boxes.py:
#   boxes.numel() > (4000 if boxes.device.type == "cpu" else 100_000)
# For four-coordinate XYXY boxes on CPU, 1,000 boxes (4,000 elements) take the
# coordinate-trick branch and 1,001 boxes (4,004 elements) take the vanilla
# per-class branch.
CPU_NUMEL_SWITCH = 4000


def torchvision_cpu_implementation(num_boxes: int) -> str:
    """Return the batched_nms CPU branch implied by box count in TorchVision 0.22.1."""
    return "vanilla" if num_boxes * 4 > CPU_NUMEL_SWITCH else "coordinate_trick"


def _check_tensors(boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor) -> None:
    if boxes.device.type != "cpu" or scores.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("nmscliff is CPU-only; pass CPU tensors")
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    if scores.ndim != 1 or labels.ndim != 1:
        raise ValueError("scores and labels must have shape (N,)")
    if boxes.shape[0] != scores.shape[0] or boxes.shape[0] != labels.shape[0]:
        raise ValueError("boxes, scores and labels must have matching lengths")


def batched_nms_keep(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
) -> list[int]:
    """Run real torchvision.ops.batched_nms and return kept indices (score order)."""
    _check_tensors(boxes, scores, labels)
    if boxes.shape[0] == 0:
        return []
    keep = ops.batched_nms(boxes, scores, labels.to(torch.int64), float(iou_threshold))
    return [int(index) for index in keep.detach().cpu().tolist()]


def per_class_nms_keep(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
    *,
    compute_dtype: torch.dtype = torch.float64,
) -> list[int]:
    """Per-class repair using real torchvision.ops.nms independently per class.

    Each class group is suppressed by TorchVision's NMS in float64 (the default
    ``compute_dtype``) so IoU arithmetic is double precision and no class-offset
    is ever added to coordinates. Returned indices are sorted by descending
    score (ties by index ascending), matching batched_nms output order.
    """
    _check_tensors(boxes, scores, labels)
    n = int(boxes.shape[0])
    if n == 0:
        return []
    labels_i64 = labels.to(torch.int64)
    keep_mask = [False] * n
    for class_id in sorted(set(int(v) for v in labels_i64.tolist())):
        index_tensor = torch.where(labels_i64 == class_id)[0]
        class_boxes = boxes[index_tensor].to(compute_dtype)
        class_scores = scores[index_tensor].to(compute_dtype)
        class_keep = ops.nms(class_boxes, class_scores, float(iou_threshold))
        for local_index in class_keep.detach().cpu().tolist():
            keep_mask[int(index_tensor[int(local_index)].item())] = True
    score_list = [float(v) for v in scores.detach().cpu().tolist()]
    return sorted(
        (index for index, kept in enumerate(keep_mask) if kept),
        key=lambda index: (-score_list[index], index),
    )


# The repair is exactly the per-class real TorchVision path above.
repair_keep_set = per_class_nms_keep


def compare_keep_sets(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
) -> dict[str, Any]:
    """Compare batched NMS, per-class repair and independent oracle on CPU."""
    batched = batched_nms_keep(boxes, scores, labels, iou_threshold)
    per_class = per_class_nms_keep(boxes, scores, labels, iou_threshold)
    oracle = float64_greedy_iou_oracle(boxes, scores, labels, iou_threshold)
    return {
        "batched_keep": batched,
        "per_class_keep": per_class,
        "oracle_keep": oracle,
        "batched_equals_per_class": sorted(batched) == sorted(per_class),
        "per_class_equals_oracle": sorted(per_class) == sorted(oracle),
        "batched_equals_oracle": sorted(batched) == sorted(oracle),
    }


def scan_predictions(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Validate and scan prediction arrays with all three NMS implementations."""
    issues = validate_numpy_predictions(boxes, scores, labels)
    if issues:
        raise PredictionError("invalid prediction arrays: " + ", ".join(issues), issues)
    boxes_np = np.asarray(boxes)
    scores_np = np.asarray(scores)
    labels_np = np.asarray(labels).astype(np.int64, copy=False)
    boxes_t = torch.from_numpy(np.ascontiguousarray(boxes_np))
    scores_t = torch.from_numpy(np.ascontiguousarray(scores_np))
    labels_t = torch.from_numpy(np.ascontiguousarray(labels_np))
    result = compare_keep_sets(boxes_t, scores_t, labels_t, float(iou_threshold))
    batched_set = set(result["batched_keep"])
    oracle_set = set(result["oracle_keep"])
    per_class_set = set(result["per_class_keep"])
    result.update(
        {
            "iou_threshold": float(iou_threshold),
            "num_boxes": int(boxes_np.shape[0]),
            "num_classes": int(len(set(labels_np.tolist()))),
            "batched_missing_vs_oracle": sorted(oracle_set - batched_set),
            "batched_extra_vs_oracle": sorted(batched_set - oracle_set),
            "per_class_missing_vs_oracle": sorted(oracle_set - per_class_set),
            "per_class_extra_vs_oracle": sorted(per_class_set - oracle_set),
            "disagreement": sorted(batched_set) != sorted(oracle_set),
        }
    )
    return result
