"""Live tests exercising real pinned TorchVision batched_nms / per-class nms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torchvision.ops as ops

from nmscliff.engines import (
    batched_nms_keep,
    compare_keep_sets,
    per_class_nms_keep,
    torchvision_cpu_implementation,
)
from nmscliff.fixtures import build_cliff_scenario, build_suite, make_random_sets
from nmscliff.gate import run_suite
from nmscliff.oracle import float64_greedy_iou_oracle

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


@pytest.fixture(scope="module")
def live_result() -> dict[str, Any]:
    return run_suite(build_suite())


def test_live_suite_gate_passes_and_matches_checked_in_evidence(
    live_result: dict[str, Any],
) -> None:
    gate = live_result["gate"]
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert all(criterion["passed"] for criterion in gate["criteria"])
    assert all(not kill["triggered"] for kill in gate["kill_criteria"])
    checked_gate = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    assert gate["criteria"] == checked_gate["criteria"]
    assert gate["kill_criteria"] == checked_gate["kill_criteria"]
    assert gate["flags"] == checked_gate["flags"]
    checked_fixtures = json.loads((REPORTS / "fixtures.json").read_text(encoding="utf-8"))
    checked_cliff = json.loads(
        (REPORTS / "dispatch_cliff.json").read_text(encoding="utf-8")
    )
    checked_random = json.loads(
        (REPORTS / "random_repair.json").read_text(encoding="utf-8")
    )
    assert live_result["fixtures"]["summary"] == checked_fixtures["summary"]
    assert live_result["dispatch_cliff"]["summary"] == checked_cliff["summary"]
    assert live_result["random_repair"]["summary"] == checked_random["summary"]
    runtime = live_result["fixtures"]["runtime"]
    assert runtime["torch"].startswith("2.7.1")
    assert runtime["torchvision"].startswith("0.22.1")
    assert runtime["device"] == "cpu"


def test_live_batched_nms_disagrees_with_per_class_on_boundary_fixture() -> None:
    suite = build_suite()
    fixture = next(row for row in suite["boundary"] if row["id"] == "boundary-w2-k0")
    boxes = torch.tensor(fixture["boxes"], dtype=torch.float32)
    scores = torch.tensor(fixture["scores"], dtype=torch.float32)
    labels = torch.tensor(fixture["labels"], dtype=torch.int64)
    direct_batched = ops.batched_nms(boxes, scores, labels, 0.5).tolist()
    assert direct_batched == [0, 1, 2]
    assert batched_nms_keep(boxes, scores, labels, 0.5) == [0, 1, 2]
    assert per_class_nms_keep(boxes, scores, labels, 0.5) == [0, 2]
    assert float64_greedy_iou_oracle(boxes, scores, labels, 0.5) == [0, 2]
    assert torchvision_cpu_implementation(1000) == "coordinate_trick"
    assert torchvision_cpu_implementation(1001) == "vanilla"


def test_live_dispatch_cliff_flips_target_survival_with_one_added_box() -> None:
    suite = build_suite()
    witness = suite["dispatch_cliff"]["witnesses"][0]
    scenario = build_cliff_scenario(suite, witness)
    base_boxes = torch.tensor(scenario["base_boxes"], dtype=torch.float32)
    base_scores = torch.tensor(scenario["base_scores"], dtype=torch.float32)
    base_labels = torch.tensor(scenario["base_labels"], dtype=torch.int64)
    aug_boxes = torch.tensor(scenario["augmented_boxes"], dtype=torch.float32)
    aug_scores = torch.tensor(scenario["augmented_scores"], dtype=torch.float32)
    aug_labels = torch.tensor(scenario["augmented_labels"], dtype=torch.int64)
    target = scenario["target_index"]
    base_batched = batched_nms_keep(base_boxes, base_scores, base_labels, 0.5)
    aug_batched = batched_nms_keep(aug_boxes, aug_scores, aug_labels, 0.5)
    aug_per_class = per_class_nms_keep(aug_boxes, aug_scores, aug_labels, 0.5)
    assert target in base_batched
    assert target not in aug_batched
    assert sorted(aug_batched) == sorted(aug_per_class)
    base_oracle = float64_greedy_iou_oracle(base_boxes, base_scores, base_labels, 0.5)
    aug_oracle = float64_greedy_iou_oracle(aug_boxes, aug_scores, aug_labels, 0.5)
    assert target not in base_oracle
    assert [index for index in aug_oracle if index < 1000] == base_oracle


def test_live_controls_have_zero_disagreements() -> None:
    suite = build_suite()
    for fixture in suite["controls"]:
        boxes = torch.tensor(fixture["boxes"], dtype=torch.float32)
        scores = torch.tensor(fixture["scores"], dtype=torch.float32)
        labels = torch.tensor(fixture["labels"], dtype=torch.int64)
        result = compare_keep_sets(boxes, scores, labels, 0.5)
        assert result["batched_equals_per_class"] is True
        assert result["per_class_equals_oracle"] is True


def test_live_seeded_random_sets_repair_matches_oracle() -> None:
    suite = build_suite()
    sets = make_random_sets(suite["repair"])
    checked = 0
    for item in sets[:50]:
        boxes = torch.tensor(item["boxes"], dtype=torch.float32)
        scores = torch.tensor(item["scores"], dtype=torch.float32)
        labels = torch.tensor(item["labels"], dtype=torch.int64)
        per_class = per_class_nms_keep(boxes, scores, labels, 0.5)
        oracle = float64_greedy_iou_oracle(boxes, scores, labels, 0.5)
        assert sorted(per_class) == sorted(oracle)
        checked += 1
    assert checked == 50
