"""Input validation for NMS prediction sets (raw arrays and NPZ files)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_FLOAT_DTYPES = (np.float32, np.float64)
NPZ_REQUIRED_KEYS = ("boxes", "scores", "labels")
NPZ_LABEL_ALIASES = ("labels", "idxs", "category_ids", "class_ids")


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32 and return it as a Python float."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def validate_raw_arrays(
    boxes: Any,
    scores: Any,
    labels: Any,
    *,
    cast_float32: bool = True,
) -> list[str]:
    """Return a sorted list of validation issue codes for raw prediction arrays.

    Issue codes:
      malformed_boxes, malformed_scores, malformed_labels,
      nonfinite_coordinate, negative_coordinate, inverted_box,
      degenerate_box, nonfinite_score, score_tie,
      invalid_label
    """
    issues: set[str] = set()
    try:
        box_rows = [list(row) for row in boxes]
        score_values = list(scores)
        label_values = list(labels)
    except TypeError:
        return ["malformed_boxes", "malformed_scores", "malformed_labels"]

    n = len(box_rows)
    if n == 0 or len(score_values) != n or len(label_values) != n:
        issues.add("malformed_boxes")
        if len(score_values) != len(box_rows):
            issues.add("malformed_scores")
        if len(label_values) != len(box_rows):
            issues.add("malformed_labels")

    numeric_boxes: list[list[float]] = []
    for row in box_rows:
        if len(row) != 4:
            issues.add("malformed_boxes")
            continue
        parsed: list[float] = []
        ok = True
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                ok = False
                break
            parsed.append(float(value))
        if not ok:
            issues.add("malformed_boxes")
            continue
        numeric_boxes.append([f32(v) if cast_float32 else v for v in parsed])

    numeric_scores: list[float] = []
    for value in score_values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            issues.add("malformed_scores")
            continue
        numeric_scores.append(f32(value) if cast_float32 else float(value))

    numeric_labels: list[int] = []
    for value in label_values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            issues.add("invalid_label")
            continue
        iv = int(value)
        if iv < 0:
            issues.add("invalid_label")
        numeric_labels.append(iv)

    for row in numeric_boxes:
        if not all(math.isfinite(v) for v in row):
            issues.add("nonfinite_coordinate")
            continue
        if row[0] < 0.0 or row[1] < 0.0:
            issues.add("negative_coordinate")
        if row[2] < row[0] or row[3] < row[1]:
            issues.add("inverted_box")
        elif row[2] == row[0] or row[3] == row[1]:
            issues.add("degenerate_box")

    for value in numeric_scores:
        if not math.isfinite(value):
            issues.add("nonfinite_score")

    if len(numeric_scores) == len(score_values) and len(numeric_scores) > 0:
        if len(set(numeric_scores)) != len(numeric_scores):
            issues.add("score_tie")

    return sorted(issues)


def validate_numpy_predictions(
    boxes: np.ndarray | Any,
    scores: np.ndarray | Any,
    labels: np.ndarray | Any,
) -> list[str]:
    """Validate NPZ-style arrays, preserving float32/float64 dtype semantics."""
    issues: list[str] = []
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        issues.append("malformed_boxes")
    if boxes.dtype not in SUPPORTED_FLOAT_DTYPES:
        issues.append("unsupported_box_dtype")
    if scores.ndim != 1:
        issues.append("malformed_scores")
    if scores.dtype not in SUPPORTED_FLOAT_DTYPES:
        issues.append("unsupported_score_dtype")
    if labels.ndim != 1:
        issues.append("malformed_labels")
    if not np.issubdtype(labels.dtype, np.integer):
        issues.append("unsupported_label_dtype")
    if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.dtype not in SUPPORTED_FLOAT_DTYPES:
        return sorted(set(issues)) if issues else ["malformed_boxes"]
    if scores.ndim != 1 or scores.dtype not in SUPPORTED_FLOAT_DTYPES:
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
            return sorted(set(issues))
        return sorted(set(issues)) if issues else ["malformed_scores"]
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        return sorted(set(issues)) if issues else ["malformed_labels"]
    raw_issues = validate_raw_arrays(
        boxes.tolist(),
        scores.tolist(),
        [int(v) for v in labels.tolist()],
        cast_float32=False,
    )
    return sorted(set(issues + raw_issues))


class PredictionError(ValueError):
    """Raised when a prediction NPZ or array set cannot be used safely."""

    def __init__(self, message: str, issues: list[str] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or []


def load_predictions_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load boxes, scores and labels from an NPZ prediction dump.

    Required keys: boxes (N,4) float32/float64, scores (N,) float32/float64,
    labels (N,) integer. ``labels`` may also be stored as ``idxs``,
    ``category_ids`` or ``class_ids``.
    """
    path = Path(path)
    if not path.is_file():
        raise PredictionError(f"prediction file not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if "boxes" not in keys:
                raise PredictionError("NPZ is missing required key 'boxes'")
            if "scores" not in keys:
                raise PredictionError("NPZ is missing required key 'scores'")
            label_key = next((key for key in NPZ_LABEL_ALIASES if key in keys), None)
            if label_key is None:
                raise PredictionError(
                    "NPZ is missing a labels array (expected one of: "
                    + ", ".join(NPZ_LABEL_ALIASES)
                    + ")"
                )
            boxes = np.array(data["boxes"], copy=True)
            scores = np.array(data["scores"], copy=True)
            labels = np.array(data[label_key], copy=True)
    except PredictionError:
        raise
    except Exception as exc:  # pragma: no cover - defensive for corrupt archives
        raise PredictionError(f"could not read NPZ: {exc}") from exc
    issues = validate_numpy_predictions(boxes, scores, labels)
    if issues:
        raise PredictionError("invalid prediction arrays: " + ", ".join(issues), issues)
    return boxes, scores, labels.astype(np.int64, copy=False)


def build_predictions_npz(
    path: str | Path,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    keep_indices: np.ndarray,
    oracle_keep: np.ndarray,
    batched_keep: np.ndarray,
    iou_threshold: float,
) -> Path:
    """Write a repaired prediction NPZ (kept detections plus provenance fields)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = np.asarray(keep_indices, dtype=np.int64)
    np.savez(
        path,
        boxes=np.asarray(boxes)[keep],
        scores=np.asarray(scores)[keep],
        labels=np.asarray(labels)[keep],
        keep_indices=keep,
        oracle_keep=np.asarray(oracle_keep, dtype=np.int64),
        batched_keep=np.asarray(batched_keep, dtype=np.int64),
        iou_threshold=np.asarray(iou_threshold, dtype=np.float64),
    )
    return path
