"""Independent float64 greedy IoU oracle for class-aware NMS."""

from __future__ import annotations

from typing import Any

import torch


def _to_double(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(torch.float64)
    return torch.tensor(value, dtype=torch.float64)


def iou_f64(box_a: Any, box_b: Any) -> float:
    """Exact IEEE-754 double intersection-over-union of two XYXY boxes."""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


def float64_greedy_iou_oracle(
    boxes: Any,
    scores: Any,
    labels: Any,
    iou_threshold: float,
) -> list[int]:
    """Return kept original indices (descending score) using float64 greedy NMS.

    Boxes are converted to float64 without changing their stored values, so a
    float32 tensor contributes its exact float32 coordinates. The greedy pass
    is independent of TorchVision: unique scores are processed from highest to
    lowest, keeping a box unless a previously kept same-class box has IoU
    strictly greater than ``iou_threshold``.
    """
    boxes_t = _to_double(boxes).reshape(-1, 4)
    scores_t = _to_double(scores).reshape(-1)
    if isinstance(labels, torch.Tensor):
        labels_list = [int(v) for v in labels.detach().cpu().reshape(-1).tolist()]
    else:
        labels_list = [int(v) for v in list(labels)]
    n = int(boxes_t.shape[0])
    if scores_t.numel() != n or len(labels_list) != n:
        raise ValueError("boxes, scores and labels must have matching lengths")
    if n == 0:
        return []
    box_rows = boxes_t.tolist()
    score_rows = [float(v) for v in scores_t.tolist()]
    order = sorted(range(n), key=lambda index: (-score_rows[index], index))
    suppressed = [False] * n
    kept: list[int] = []
    for position, index in enumerate(order):
        if suppressed[index]:
            continue
        kept.append(index)
        for other in order[position + 1 :]:
            if suppressed[other] or labels_list[other] != labels_list[index]:
                continue
            if iou_f64(box_rows[index], box_rows[other]) > iou_threshold:
                suppressed[other] = True
    return kept
