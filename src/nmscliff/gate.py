"""Live execution of the nmscliff suite and evidence construction."""

from __future__ import annotations

import platform
from typing import Any

import numpy as np
import torch
import torchvision

from .engines import (
    CPU_NUMEL_SWITCH,
    batched_nms_keep,
    per_class_nms_keep,
    torchvision_cpu_implementation,
)
from .evaluate import (
    CLIFF_SCHEMA,
    FIXTURES_SCHEMA,
    RANDOM_SCHEMA,
    _check_cliff_evidence,
    _check_random_evidence,
    _evaluate_fixture_rows,
    evaluate_evidence,
)
from .fixtures import (
    build_cliff_scenario,
    canonical_input_sha256,
    make_random_sets,
)
from .oracle import float64_greedy_iou_oracle
from .validation import validate_raw_arrays


def runtime_info() -> dict[str, Any]:
    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "batched_nms_cpu_numel_switch": CPU_NUMEL_SWITCH,
    }


def _tensors(
    boxes: list[list[float]], scores: list[float], labels: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(scores, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.int64),
    )


def run_suite(suite: dict[str, Any]) -> dict[str, Any]:
    """Execute the fixture suite with real TorchVision and deterministic oracle.

    Returns the three evidence sections (fixtures, dispatch_cliff, random_repair)
    with raw inputs, real keep-index outputs and recomputed summaries.
    """
    torch.set_num_threads(1)
    threshold = float(suite["iou_threshold"])
    runtime = runtime_info()

    fixture_rows: list[dict[str, Any]] = []
    for fixture in list(suite["boundary"]) + list(suite["controls"]):
        raw_boxes = fixture["boxes"]
        raw_scores = fixture["scores"]
        raw_labels = fixture["labels"]
        boxes, scores, labels = _tensors(raw_boxes, raw_scores, raw_labels)
        batched = batched_nms_keep(boxes, scores, labels, threshold)
        per_class = per_class_nms_keep(boxes, scores, labels, threshold)
        oracle = float64_greedy_iou_oracle(boxes, scores, labels, threshold)
        fixture_rows.append(
            {
                "id": fixture["id"],
                "family": fixture["family"],
                "kind": fixture["kind"],
                "width": fixture["width"],
                "xfrac": fixture["xfrac"],
                "displacement": fixture["displacement"],
                "iou_threshold": fixture["iou_threshold"],
                "target_class": fixture["target_class"],
                "max_coordinate": fixture["max_coordinate"],
                "boxes": raw_boxes,
                "scores": raw_scores,
                "labels": raw_labels,
                "validation_issues": validate_raw_arrays(
                    raw_boxes, raw_scores, raw_labels, cast_float32=True
                ),
                "batched_keep": batched,
                "per_class_keep": per_class,
                "oracle_keep": oracle,
            }
        )
    fixtures_ev: dict[str, Any] = {
        "schema": FIXTURES_SCHEMA,
        "iou_threshold": threshold,
        "runtime": runtime,
        "rows": fixture_rows,
    }
    tmp_issues: list[str] = []
    fixture_summary = _evaluate_fixture_rows(fixture_rows, threshold, tmp_issues)["summary"]
    if tmp_issues:
        raise RuntimeError(
            "live suite produced inconsistent fixture evidence: " + "; ".join(tmp_issues)
        )
    fixtures_ev["summary"] = fixture_summary

    cliff = suite["dispatch_cliff"]
    cliff_rows: list[dict[str, Any]] = []
    for witness_spec in cliff["witnesses"]:
        scenario = build_cliff_scenario(suite, witness_spec)
        base_boxes_raw = scenario["base_boxes"]
        base_scores_raw = scenario["base_scores"]
        base_labels_raw = scenario["base_labels"]
        aug_boxes_raw = scenario["augmented_boxes"]
        aug_scores_raw = scenario["augmented_scores"]
        aug_labels_raw = scenario["augmented_labels"]
        base_boxes, base_scores, base_labels = _tensors(
            base_boxes_raw, base_scores_raw, base_labels_raw
        )
        aug_boxes, aug_scores, aug_labels = _tensors(
            aug_boxes_raw, aug_scores_raw, aug_labels_raw
        )
        base_batched = batched_nms_keep(base_boxes, base_scores, base_labels, threshold)
        base_per_class = per_class_nms_keep(
            base_boxes, base_scores, base_labels, threshold
        )
        base_oracle = float64_greedy_iou_oracle(
            base_boxes, base_scores, base_labels, threshold
        )
        aug_batched = batched_nms_keep(aug_boxes, aug_scores, aug_labels, threshold)
        aug_per_class = per_class_nms_keep(aug_boxes, aug_scores, aug_labels, threshold)
        aug_oracle = float64_greedy_iou_oracle(aug_boxes, aug_scores, aug_labels, threshold)
        cliff_rows.append(
            {
                "id": scenario["id"],
                "source_fixture": scenario["source_fixture"],
                "target_index": scenario["target_index"],
                "added_box": scenario["added_box"],
                "added_score": scenario["added_score"],
                "added_label": scenario["added_label"],
                "base_impl": torchvision_cpu_implementation(len(base_boxes_raw)),
                "augmented_impl": torchvision_cpu_implementation(len(aug_boxes_raw)),
                "base": {
                    "boxes": base_boxes_raw,
                    "scores": base_scores_raw,
                    "labels": base_labels_raw,
                    "batched_keep": base_batched,
                    "per_class_keep": base_per_class,
                    "oracle_keep": base_oracle,
                },
                "augmented": {
                    "batched_keep": aug_batched,
                    "per_class_keep": aug_per_class,
                    "oracle_keep": aug_oracle,
                    "inputs_sha256": canonical_input_sha256(
                        aug_boxes_raw, aug_scores_raw, aug_labels_raw
                    ),
                },
            }
        )
    cliff_ev: dict[str, Any] = {
        "schema": CLIFF_SCHEMA,
        "iou_threshold": threshold,
        "base_count": int(cliff["base_count"]),
        "augmented_count": int(cliff["base_count"]) + int(cliff["added_count"]),
        "witnesses": cliff_rows,
    }
    fixtures_by_id = {row["id"]: row for row in fixture_rows}
    tmp_cliff_issues: list[str] = []
    cliff_summary = _check_cliff_evidence(
        cliff_ev, fixtures_by_id, threshold, tmp_cliff_issues
    )["summary"]
    if tmp_cliff_issues:
        raise RuntimeError(
            "live suite produced inconsistent cliff evidence: "
            + "; ".join(tmp_cliff_issues)
        )
    cliff_ev["summary"] = cliff_summary

    random_sets = make_random_sets(suite["repair"])
    random_rows: list[dict[str, Any]] = []
    for item in random_sets:
        raw_boxes = item["boxes"]
        raw_scores = item["scores"]
        raw_labels = item["labels"]
        boxes, scores, labels = _tensors(raw_boxes, raw_scores, raw_labels)
        random_rows.append(
            {
                "id": item["id"],
                "boxes": raw_boxes,
                "scores": raw_scores,
                "labels": raw_labels,
                "batched_keep": batched_nms_keep(boxes, scores, labels, threshold),
                "per_class_keep": per_class_nms_keep(boxes, scores, labels, threshold),
                "oracle_keep": float64_greedy_iou_oracle(boxes, scores, labels, threshold),
            }
        )
    random_ev: dict[str, Any] = {
        "schema": RANDOM_SCHEMA,
        "seed": int(suite["repair"]["random_seed"]),
        "count": int(suite["repair"]["random_sets"]),
        "iou_threshold": threshold,
        "sets": random_rows,
    }
    tmp_random_issues: list[str] = []
    random_summary = _check_random_evidence(random_ev, threshold, tmp_random_issues)[
        "summary"
    ]
    if tmp_random_issues:
        raise RuntimeError(
            "live suite produced inconsistent random evidence: "
            + "; ".join(tmp_random_issues)
        )
    random_ev["summary"] = random_summary

    return {
        "fixtures": fixtures_ev,
        "dispatch_cliff": cliff_ev,
        "random_repair": random_ev,
        "gate": evaluate_evidence(fixtures_ev, cliff_ev, random_ev),
    }


def evaluate_live_suite(suite: dict[str, Any]) -> dict[str, Any]:
    """Run the suite live and return its gate report."""
    return run_suite(suite)["gate"]
