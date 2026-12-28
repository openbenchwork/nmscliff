"""Tests for raw validation, NPZ loading and repaired NPZ output (no NMS calls)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nmscliff.validation import (
    PredictionError,
    build_predictions_npz,
    load_predictions_npz,
    validate_numpy_predictions,
    validate_raw_arrays,
)


def test_validate_raw_arrays_accepts_valid_fixture() -> None:
    boxes = [[10.0, 10.0, 14.0, 14.0], [20.0, 20.0, 24.0, 24.0]]
    scores = [0.9, 0.8]
    labels = [0, 5]
    assert validate_raw_arrays(boxes, scores, labels) == []


def test_validate_raw_arrays_flags_score_ties_and_invalid_values() -> None:
    assert "score_tie" in validate_raw_arrays(
        [[0.0, 0.0, 2.0, 2.0], [5.0, 5.0, 7.0, 7.0]], [0.5, 0.5], [0, 1]
    )
    assert "negative_coordinate" in validate_raw_arrays(
        [[-1.0, 0.0, 2.0, 2.0]], [0.5], [0]
    )
    assert "inverted_box" in validate_raw_arrays([[4.0, 0.0, 2.0, 2.0]], [0.5], [0])
    assert "degenerate_box" in validate_raw_arrays([[2.0, 0.0, 2.0, 3.0]], [0.5], [0])
    assert "nonfinite_coordinate" in validate_raw_arrays(
        [[0.0, 0.0, float("nan"), 2.0]], [0.5], [0]
    )
    assert "nonfinite_score" in validate_raw_arrays(
        [[0.0, 0.0, 2.0, 2.0]], [float("inf")], [0]
    )
    assert "invalid_label" in validate_raw_arrays(
        [[0.0, 0.0, 2.0, 2.0]], [0.5], [-1]
    )
    assert "malformed_scores" in validate_raw_arrays(
        [[0.0, 0.0, 2.0, 2.0]], [0.5, 0.4], [0]
    )


def test_validate_numpy_predictions_checks_shapes_dtypes_and_empty() -> None:
    boxes = np.zeros((2, 4), dtype=np.float32)
    boxes[:, 2:] = 2.0
    scores = np.array([0.9, 0.8], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    assert validate_numpy_predictions(boxes, scores, labels) == []
    assert "malformed_boxes" in validate_numpy_predictions(boxes[:, :3], scores, labels)
    assert "unsupported_box_dtype" in validate_numpy_predictions(
        boxes.astype(np.float16), scores, labels
    )
    assert "unsupported_score_dtype" in validate_numpy_predictions(
        boxes, scores.astype(np.int64), labels
    )
    assert "unsupported_label_dtype" in validate_numpy_predictions(
        boxes, scores, labels.astype(np.float32)
    )
    assert "malformed_boxes" in validate_numpy_predictions(
        np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    )


@pytest.mark.parametrize("label_key", ["labels", "idxs", "category_ids", "class_ids"])
def test_npz_load_roundtrip_with_label_aliases(tmp_path: Path, label_key: str) -> None:
    boxes = np.array([[0.0, 0.0, 2.0, 2.0], [10.0, 0.0, 12.0, 2.0]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    labels = np.array([4, 9], dtype=np.int32)
    path = tmp_path / "preds.npz"
    np.savez(path, boxes=boxes, scores=scores, **{label_key: labels})
    loaded_boxes, loaded_scores, loaded_labels = load_predictions_npz(path)
    assert loaded_boxes.dtype == np.float32
    assert np.array_equal(loaded_boxes, boxes)
    assert np.array_equal(loaded_scores, scores)
    assert loaded_labels.dtype == np.int64
    assert loaded_labels.tolist() == [4, 9]


def test_npz_missing_file_and_missing_keys_raise(tmp_path: Path) -> None:
    with pytest.raises(PredictionError):
        load_predictions_npz(tmp_path / "missing.npz")
    no_scores = tmp_path / "no_scores.npz"
    np.savez(
        no_scores,
        boxes=np.zeros((1, 4), dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    with pytest.raises(PredictionError, match="scores"):
        load_predictions_npz(no_scores)
    no_labels = tmp_path / "no_labels.npz"
    np.savez(
        no_labels,
        boxes=np.zeros((1, 4), dtype=np.float32),
        scores=np.array([0.5], dtype=np.float32),
    )
    with pytest.raises(PredictionError, match="labels"):
        load_predictions_npz(no_labels)
    bad = tmp_path / "bad.npz"
    np.savez(
        bad,
        boxes=np.array([[0.0, 0.0, 0.0, 2.0]], dtype=np.float32),
        scores=np.array([0.5], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    with pytest.raises(PredictionError) as excinfo:
        load_predictions_npz(bad)
    assert "degenerate_box" in excinfo.value.issues


def test_build_predictions_npz_filters_and_records_provenance(tmp_path: Path) -> None:
    boxes = np.array(
        [[0.0, 0.0, 2.0, 2.0], [10.0, 0.0, 12.0, 2.0], [20.0, 0.0, 22.0, 2.0]],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    labels = np.array([3, 4, 3], dtype=np.int64)
    out = tmp_path / "nested" / "repaired.npz"
    build_predictions_npz(
        out, boxes, scores, labels, [0, 2], [0, 2], [0, 1, 2], 0.5
    )
    with np.load(out, allow_pickle=False) as data:
        assert data["boxes"].tolist() == [boxes[0].tolist(), boxes[2].tolist()]
        assert data["scores"].tolist() == [pytest.approx(0.9), pytest.approx(0.7)]
        assert data["labels"].tolist() == [3, 3]
        assert data["keep_indices"].tolist() == [0, 2]
        assert data["oracle_keep"].tolist() == [0, 2]
        assert data["batched_keep"].tolist() == [0, 1, 2]
        assert float(data["iou_threshold"]) == 0.5
