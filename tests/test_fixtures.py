"""Fixture determinism, gate freshness and checked-in report integrity (offline)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

from nmscliff.fixtures import (
    build_cliff_scenario,
    build_suite,
    dumps_suite,
    make_random_sets,
)
from nmscliff.validation import validate_raw_arrays

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = ["fixtures.json", "dispatch_cliff.json", "random_repair.json", "findings.md"]


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("nmscliff_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suite_counts_and_boundary_invariants() -> None:
    suite = build_suite()
    assert suite["schema"] == "nmscliff.suite/v1"
    assert len(suite["boundary"]) == 32
    assert len(suite["controls"]) == 32
    boundary = suite["boundary"]
    for width in (2, 3, 4, 5):
        subset = [row for row in boundary if row["width"] == width]
        assert len(subset) == 8
        for row in subset:
            assert row["target_class"] == 79
            assert row["max_coordinate"] == 8192.0
            assert row["iou_threshold"] == 0.5
            assert row["boxes"][2][2] == 8192.0
            assert row["labels"] == [79, 79, 1]
            assert len(set(row["scores"])) == 3
            displacement = row["displacement"]
            assert abs(displacement - width / 3.0) <= 0.032
            assert validate_raw_arrays(row["boxes"], row["scores"], row["labels"]) == []
    controls = suite["controls"]
    assert {row["kind"] for row in controls} == {"overlap", "separated"}
    for row in controls:
        assert validate_raw_arrays(row["boxes"], row["scores"], row["labels"]) == []


def test_checked_in_fixture_file_matches_deterministic_generation() -> None:
    expected = dumps_suite(build_suite())
    actual = (ROOT / "fixtures" / "nms.json").read_text(encoding="utf-8")
    assert actual == expected


def test_cliff_scenario_has_1000_then_1001_boxes_and_unrelated_added_box() -> None:
    suite = build_suite()
    assert len(suite["dispatch_cliff"]["witnesses"]) == 6
    for witness in suite["dispatch_cliff"]["witnesses"]:
        scenario = build_cliff_scenario(suite, witness)
        assert len(scenario["base_boxes"]) == 1000
        assert len(scenario["augmented_boxes"]) == 1001
        source = next(
            row for row in suite["boundary"] if row["id"] == witness["source_fixture"]
        )
        assert scenario["base_boxes"][:3] == source["boxes"]
        assert scenario["base_scores"][:3] == source["scores"]
        assert scenario["base_labels"][:3] == source["labels"]
        assert scenario["augmented_boxes"][:1000] == scenario["base_boxes"]
        assert scenario["augmented_boxes"][1000] == scenario["added_box"]
        assert scenario["added_score"] < min(scenario["base_scores"])
        assert scenario["added_label"] not in scenario["base_labels"]
        assert validate_raw_arrays(
            scenario["augmented_boxes"],
            scenario["augmented_scores"],
            scenario["augmented_labels"],
        ) == []


def test_random_sets_are_deterministic_and_valid() -> None:
    suite = build_suite()
    spec = suite["repair"]
    first = make_random_sets(spec)
    second = make_random_sets(spec)
    assert first == second
    assert len(first) == 200
    assert [item["id"] for item in first[:3]] == ["random-000", "random-001", "random-002"]
    for item in first:
        assert 4 <= len(item["boxes"]) <= 24
        assert validate_raw_arrays(item["boxes"], item["scores"], item["labels"]) == []
        assert len(set(item["scores"])) == len(item["scores"])
        for box in item["boxes"]:
            assert 0.0 <= box[0] < box[2] <= 8192.0001
            assert 0.0 <= box[1] < box[3] <= 8192.0001


def test_gate_is_fresh_passing_and_observed_from_evidence() -> None:
    module = _load_gate_module()
    gate = module.build_gate()
    assert module.render_gate(gate) == (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert gate["schema"] == "nmscliff.gate/v1"
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert [c["id"] for c in gate["criteria"]] == ["S1", "S2", "S3", "S4"]
    assert [k["id"] for k in gate["kill_criteria"]] == ["K1", "K2", "K3", "K4"]
    assert all(c["passed"] for c in gate["criteria"])
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert module.main(["--check"]) == 0
    observed = {item["id"]: item["observed"] for item in gate["criteria"]}
    assert observed["S1"]["boundary"]["total"] == 32
    assert observed["S1"]["boundary"]["disagreements"] == 13
    assert observed["S1"]["controls"]["total"] == 32
    assert observed["S2"]["dispatch_cliff"]["witnesses"] == 6
    assert observed["S2"]["dispatch_cliff"]["disappeared"] == 6
    assert observed["S3"]["controls"]["false_positives"] == 0
    assert observed["S3"]["fixtures"]["invalid_fixtures"] == 0
    assert observed["S4"]["repair"]["checked"] == 264
    assert observed["S4"]["repair"]["keep_set_mismatches"] == 0
    assert gate["flags"]["evidence_integrity_ok"] is True


def test_reports_are_strict_json_path_free_and_hashes_match() -> None:
    manifest = json.loads((REPORTS / "evidence-sha256.json").read_text(encoding="utf-8"))
    gate = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "nmscliff.evidence-sha256/v1"
    for name in EVIDENCE + ["gate.json", "evidence-sha256.json"]:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text
        assert "/workspaces/" not in text
        assert "/tmp/" not in text
        assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)
        if name.endswith(".json"):
            assert ": NaN" not in text
            assert ": Infinity" not in text
            assert ": -Infinity" not in text
            json.loads(text)
    for name in EVIDENCE:
        digest = hashlib.sha256((REPORTS / name).read_bytes()).hexdigest()
        assert manifest["files"][name] == digest
        assert gate["evidence_sha256"][name] == digest
