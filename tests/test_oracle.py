"""Tests for the independent float64 greedy IoU oracle (no TorchVision calls)."""

from __future__ import annotations

import math

import torch

from nmscliff.fixtures import build_suite
from nmscliff.oracle import float64_greedy_iou_oracle, iou_f64


def test_iou_f64_known_values() -> None:
    assert iou_f64([0, 0, 2, 2], [0, 0, 2, 2]) == 1.0
    assert iou_f64([0, 0, 2, 2], [5, 5, 7, 7]) == 0.0
    # Identical 3x3 boxes shifted by 1 in x: intersection 6, union 12 -> 0.5.
    assert iou_f64([0.0, 0.0, 3.0, 3.0], [1.0, 0.0, 4.0, 3.0]) == 0.5


def test_oracle_strict_threshold_and_ordering() -> None:
    boxes = torch.tensor(
        [[0.0, 0.0, 3.0, 3.0], [1.0, 0.0, 4.0, 3.0]], dtype=torch.float64
    )
    scores = torch.tensor([0.9, 0.8], dtype=torch.float64)
    labels = torch.tensor([7, 7], dtype=torch.int64)
    # IoU is exactly 0.5; suppression requires strictly greater than threshold.
    assert float64_greedy_iou_oracle(boxes, scores, labels, 0.5) == [0, 1]
    assert float64_greedy_iou_oracle(boxes, scores, labels, 0.499) == [0]


def test_oracle_respects_classes_and_descending_scores() -> None:
    boxes = torch.tensor(
        [
            [0.0, 0.0, 4.0, 4.0],
            [0.5, 0.0, 4.5, 4.0],
            [0.5, 0.0, 4.5, 4.0],
            [10.0, 0.0, 14.0, 4.0],
        ],
        dtype=torch.float64,
    )
    scores = torch.tensor([0.9, 0.6, 0.8, 0.7], dtype=torch.float64)
    labels = torch.tensor([0, 0, 1, 0], dtype=torch.int64)
    # Index 1 is suppressed by 0 (same class, IoU > 0.5); index 2 is kept
    # because it is class 1; output is ordered by descending score: 0, 2, 3.
    assert float64_greedy_iou_oracle(boxes, scores, labels, 0.5) == [0, 2, 3]


def test_oracle_rejects_mismatched_lengths_and_handles_empty() -> None:
    boxes = torch.zeros((0, 4), dtype=torch.float32)
    scores = torch.zeros((0,), dtype=torch.float32)
    labels = torch.zeros((0,), dtype=torch.int64)
    assert float64_greedy_iou_oracle(boxes, scores, labels, 0.5) == []
    try:
        float64_greedy_iou_oracle(
            torch.zeros((2, 4)), torch.zeros((1,)), torch.zeros((2,), dtype=torch.int64), 0.5
        )
    except ValueError as exc:
        assert "matching lengths" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for mismatched lengths")


def test_raw_python_oracle_matches_torch_oracle_on_all_fixtures() -> None:
    from nmscliff.evaluate import raw_oracle_keep

    suite = build_suite()
    rows = list(suite["boundary"]) + list(suite["controls"])
    assert len(rows) == 64
    for row in rows:
        boxes = torch.tensor(row["boxes"], dtype=torch.float32)
        scores = torch.tensor(row["scores"], dtype=torch.float32)
        labels = torch.tensor(row["labels"], dtype=torch.int64)
        expected = float64_greedy_iou_oracle(boxes, scores, labels, 0.5)
        assert raw_oracle_keep(row["boxes"], row["scores"], row["labels"], 0.5) == expected
    assert not any(
        math.isnan(value)
        for row in rows
        for box in row["boxes"]
        for value in box
    )
