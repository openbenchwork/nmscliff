"""Deterministic fixture suite generation and cliff scenario construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SUITE_SCHEMA = "nmscliff.suite/v1"
IOU_THRESHOLD = 0.5

WIDTHS = (2, 3, 4, 5)
XFRACS = (0.03, 0.11, 0.23, 0.37, 0.51, 0.71, 0.83, 0.97)
# Offsets from w/3 (rounded to 3 decimals), chosen to bracket the IoU=0.5
# decision boundary for widths 2-5 pixels at class offset 79, max coordinate 8192.
DISPLACEMENT_OFFSETS = (-0.03, 0.0, 0.0, 0.015, 0.0, -0.015, 0.0, 0.03)
CONTROL_XFRACS = (0.03, 0.23, 0.51, 0.83)
TARGET_CLASS = 79
MAX_COORDINATE = 8192.0
MAX_COORDINATE_BOX = [8184.0, 0.0, 8192.0, 8.0]

FILLER_SPEC: dict[str, Any] = {
    "count": 997,
    "origin_x": 300.0,
    "origin_y": 300.0,
    "cols": 50,
    "spacing": 8.0,
    "size": 2.0,
    "label_offset": 2,
    "label_mod": 77,
    "score_start": 0.5,
    "score_step": 0.0001,
    "score_decimals": 4,
}
CLIFF_ADDED: dict[str, Any] = {
    "box": [2.0, 2.0, 4.0, 4.0],
    "score": 0.001,
    "label": 0,
}
CLIFF_WITNESS_SOURCES = (
    "boundary-w2-k0",
    "boundary-w3-k0",
    "boundary-w3-k5",
    "boundary-w4-k6",
    "boundary-w5-k0",
    "boundary-w5-k5",
)
CLIFF_TARGET_INDEX = 1
REPAIR_SPEC: dict[str, Any] = {
    "random_seed": 20261228,
    "random_sets": 200,
    "random_min_boxes": 4,
    "random_max_boxes": 24,
    "random_max_xy1": 8092.0,
    "random_max_size": 100.0,
    "random_class_max": 80,
}


def _boundary_fixtures() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for width in WIDTHS:
        base_displacement = round(width / 3.0, 3)
        for index, (xfrac, offset) in enumerate(zip(XFRACS, DISPLACEMENT_OFFSETS, strict=True)):
            x0 = round(100.0 + 3.0 * width + xfrac, 3)
            displacement = round(base_displacement + offset, 3)
            y0 = 100.0
            boxes = [
                [x0, y0, round(x0 + width, 3), round(y0 + width, 3)],
                [
                    round(x0 + displacement, 3),
                    y0,
                    round(x0 + displacement + width, 3),
                    round(y0 + width, 3),
                ],
                list(MAX_COORDINATE_BOX),
            ]
            rows.append(
                {
                    "id": f"boundary-w{width}-k{index}",
                    "family": "boundary",
                    "kind": "boundary",
                    "width": width,
                    "xfrac": xfrac,
                    "displacement": displacement,
                    "iou_threshold": IOU_THRESHOLD,
                    "target_class": TARGET_CLASS,
                    "max_coordinate": MAX_COORDINATE,
                    "boxes": boxes,
                    "scores": [0.9, 0.8, 0.05],
                    "labels": [TARGET_CLASS, TARGET_CLASS, 1],
                }
            )
    return rows


def _control_fixtures() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for width in WIDTHS:
        for kind, fraction in (("overlap", 0.10), ("separated", 0.75)):
            displacement = round(fraction * width, 3)
            for index, xfrac in enumerate(CONTROL_XFRACS):
                x0 = round(150.0 + 3.0 * width + xfrac, 3)
                y0 = 120.0
                boxes = [
                    [x0, y0, round(x0 + width, 3), round(y0 + width, 3)],
                    [
                        round(x0 + displacement, 3),
                        y0,
                        round(x0 + displacement + width, 3),
                        round(y0 + width, 3),
                    ],
                    list(MAX_COORDINATE_BOX),
                ]
                rows.append(
                    {
                        "id": f"control-w{width}-{kind}-{index}",
                        "family": "control",
                        "kind": kind,
                        "width": width,
                        "xfrac": xfrac,
                        "displacement": displacement,
                        "iou_threshold": IOU_THRESHOLD,
                        "target_class": TARGET_CLASS,
                        "max_coordinate": MAX_COORDINATE,
                        "boxes": boxes,
                        "scores": [0.9, 0.8, 0.05],
                        "labels": [TARGET_CLASS, TARGET_CLASS, 1],
                    }
                )
    return rows


def build_suite() -> dict[str, Any]:
    """Build the deterministic pre-registered suite definition."""
    boundary = _boundary_fixtures()
    boundary_ids = {row["id"] for row in boundary}
    witnesses = []
    for source in CLIFF_WITNESS_SOURCES:
        if source not in boundary_ids:
            raise ValueError(f"unknown cliff source fixture: {source}")
        suffix = source.removeprefix("boundary-")
        witnesses.append(
            {
                "id": f"cliff-{suffix}",
                "source_fixture": source,
                "target_index": CLIFF_TARGET_INDEX,
            }
        )
    return {
        "schema": SUITE_SCHEMA,
        "description": (
            "Deterministic fixture suite for the nmscliff pre-registered gate: "
            "32 near-boundary fixtures, 32 comfortably separated controls, "
            "6 dispatch-cliff witnesses at 1,000 -> 1,001 boxes, and 200 seeded "
            "random repair sets."
        ),
        "iou_threshold": IOU_THRESHOLD,
        "boundary": boundary,
        "controls": _control_fixtures(),
        "dispatch_cliff": {
            "base_count": 1000,
            "added_count": 1,
            "added": dict(CLIFF_ADDED),
            "filler": dict(FILLER_SPEC),
            "witnesses": witnesses,
        },
        "repair": dict(REPAIR_SPEC),
    }


def dumps_suite(suite: dict[str, Any]) -> str:
    return json.dumps(suite, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_suite(path: str | Path, suite: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_suite() if suite is None else suite
    path.write_text(dumps_suite(payload), encoding="utf-8")
    return path


def load_suite(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_cliff_scenario(suite: dict[str, Any], witness: dict[str, Any]) -> dict[str, Any]:
    """Construct raw base (1,000) and augmented (1,001) arrays for one cliff witness."""
    cliff = suite["dispatch_cliff"]
    source_id = witness["source_fixture"]
    source = next((row for row in suite["boundary"] if row["id"] == source_id), None)
    if source is None:
        raise ValueError(f"source fixture not found: {source_id}")
    target_index = int(witness["target_index"])
    if target_index < 0 or target_index >= len(source["boxes"]):
        raise ValueError(f"target_index out of range for {source_id}")
    filler = cliff["filler"]
    count = int(filler["count"])
    cols = int(filler["cols"])
    origin_x = float(filler["origin_x"])
    origin_y = float(filler["origin_y"])
    spacing = float(filler["spacing"])
    size = float(filler["size"])
    base_boxes = [list(box) for box in source["boxes"]]
    base_scores = [float(value) for value in source["scores"]]
    base_labels = [int(value) for value in source["labels"]]
    for index in range(count):
        col = index % cols
        row = index // cols
        x = origin_x + col * spacing
        y = origin_y + row * spacing
        base_boxes.append([x, y, x + size, y + size])
        score = round(
            float(filler["score_start"]) + index * float(filler["score_step"]),
            int(filler["score_decimals"]),
        )
        base_scores.append(score)
        base_labels.append(
            int(filler["label_offset"]) + (index % int(filler["label_mod"]))
        )
    expected_base = int(cliff["base_count"])
    if len(base_boxes) != expected_base:
        raise ValueError(
            f"cliff base has {len(base_boxes)} boxes, expected {expected_base}"
        )
    added = cliff["added"]
    added_box = [float(value) for value in added["box"]]
    added_score = float(added["score"])
    added_label = int(added["label"])
    augmented_boxes = base_boxes + [added_box]
    augmented_scores = base_scores + [added_score]
    augmented_labels = base_labels + [added_label]
    expected_augmented = expected_base + int(cliff["added_count"])
    if len(augmented_boxes) != expected_augmented:
        raise ValueError("augmented cliff box count does not match spec")
    return {
        "id": witness["id"],
        "source_fixture": source_id,
        "target_index": target_index,
        "base_boxes": base_boxes,
        "base_scores": base_scores,
        "base_labels": base_labels,
        "added_box": added_box,
        "added_score": added_score,
        "added_label": added_label,
        "augmented_boxes": augmented_boxes,
        "augmented_scores": augmented_scores,
        "augmented_labels": augmented_labels,
    }


def canonical_input_sha256(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[int],
) -> str:
    payload = {"boxes": boxes, "scores": scores, "labels": labels}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_random_sets(repair_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate seeded random prediction sets deterministically (PCG64)."""
    seed = int(repair_spec["random_seed"])
    count = int(repair_spec["random_sets"])
    min_boxes = int(repair_spec["random_min_boxes"])
    max_boxes = int(repair_spec["random_max_boxes"])
    max_xy1 = float(repair_spec["random_max_xy1"])
    max_size = float(repair_spec["random_max_size"])
    class_max = int(repair_spec["random_class_max"])
    rng = np.random.default_rng(seed)
    sets: list[dict[str, Any]] = []
    for set_index in range(count):
        n = int(rng.integers(min_boxes, max_boxes + 1))
        x1 = rng.uniform(0.0, max_xy1, n)
        y1 = rng.uniform(0.0, max_xy1, n)
        width = rng.uniform(1.0, max_size, n)
        height = rng.uniform(1.0, max_size, n)
        x2 = np.minimum(x1 + width, MAX_COORDINATE)
        y2 = np.minimum(y1 + height, MAX_COORDINATE)
        boxes = np.round(np.stack([x1, y1, x2, y2], axis=1), 3)
        # Guard against rounding a tiny width to a degenerate box.
        boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0] + 0.001)
        boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1] + 0.001)
        base_scores = np.round(np.linspace(0.01, 0.99, n), 4)
        scores = rng.permutation(base_scores)
        labels = rng.integers(0, class_max, n)
        sets.append(
            {
                "id": f"random-{set_index:03d}",
                "boxes": boxes.tolist(),
                "scores": [float(value) for value in scores.tolist()],
                "labels": [int(value) for value in labels.tolist()],
            }
        )
    return sets
