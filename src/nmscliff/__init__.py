"""nmscliff: find NMS decisions that change under TorchVision class-offset rounding."""

from __future__ import annotations

from .engines import (
    batched_nms_keep,
    compare_keep_sets,
    per_class_nms_keep,
    repair_keep_set,
    scan_predictions,
    torchvision_cpu_implementation,
)
from .oracle import float64_greedy_iou_oracle, iou_f64
from .validation import (
    PredictionError,
    build_predictions_npz,
    load_predictions_npz,
    validate_numpy_predictions,
    validate_raw_arrays,
)

__version__ = "0.1.0"

__all__ = [
    "PredictionError",
    "__version__",
    "batched_nms_keep",
    "build_predictions_npz",
    "compare_keep_sets",
    "float64_greedy_iou_oracle",
    "iou_f64",
    "load_predictions_npz",
    "per_class_nms_keep",
    "repair_keep_set",
    "scan_predictions",
    "torchvision_cpu_implementation",
    "validate_numpy_predictions",
    "validate_raw_arrays",
]
