"""Gate fail-closed and tamper-detection tests against checked-in evidence (offline)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

from nmscliff.fixtures import canonical_input_sha256

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = ["fixtures.json", "dispatch_cliff.json", "random_repair.json", "findings.md"]
MANIFEST = "evidence-sha256.json"


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("nmscliff_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE + [MANIFEST, "gate.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _rewrite_manifest(tmp_path: Path) -> None:
    files = {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in EVIDENCE
    }
    _write(
        tmp_path / MANIFEST,
        {"schema": "nmscliff.evidence-sha256/v1", "files": files},
    )


def test_tampered_summary_triggers_k4_even_with_passing_rows(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "fixtures.json")
    data["summary"]["boundary_disagreements"] += 1
    _write(tmp_path / "fixtures.json", data)
    _rewrite_manifest(tmp_path)
    gate = module.build_gate()
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is True
    assert gate["gate_passed"] is False
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert kills["K4"]["triggered"] is True
    assert any(
        issue == "summary-mismatch:fixtures"
        for issue in kills["K4"]["observed"]["integrity"]["issues"]
    )


def test_findings_hash_mismatch_fails_closed(tmp_path: Path, monkeypatch: Any) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    with (tmp_path / "findings.md").open("a", encoding="utf-8") as handle:
        handle.write("\ntampered\n")
    gate = module.build_gate()
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is True
    assert gate["gate_passed"] is False
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert kills["K4"]["triggered"] is True
    assert any(
        issue == "hash-mismatch:findings.md"
        for issue in kills["K4"]["observed"]["integrity"]["issues"]
    )
    assert module.main(["--check"]) != 0


def test_missing_reports_fail_closed(tmp_path: Path, monkeypatch: Any) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["all_success_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not criterion["passed"] for criterion in gate["criteria"])
    assert all(kill["triggered"] for kill in gate["kill_criteria"])
    assert gate["flags"]["evidence_integrity_ok"] is False


def test_tampered_boundary_keeps_reduce_disagreements_below_eight(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "fixtures.json")
    changed = 0
    for row in data["rows"]:
        if row["family"] != "boundary":
            continue
        if set(row["batched_keep"]) != set(row["per_class_keep"]) and changed < 6:
            row["batched_keep"] = list(row["per_class_keep"])
            changed += 1
    assert changed == 6
    _write(tmp_path / "fixtures.json", data)
    gate = module.build_gate()
    criteria = {criterion["id"]: criterion for criterion in gate["criteria"]}
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert criteria["S1"]["observed"]["boundary"]["disagreements"] == 7
    assert criteria["S1"]["passed"] is False
    assert kills["K1"]["triggered"] is True
    assert gate["gate_passed"] is False


def test_control_false_positive_fails_s3(tmp_path: Path, monkeypatch: Any) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "fixtures.json")
    control = next(row for row in data["rows"] if row["family"] == "control")
    assert control["batched_keep"] == control["per_class_keep"]
    control["batched_keep"] = [0]
    _write(tmp_path / "fixtures.json", data)
    gate = module.build_gate()
    criteria = {criterion["id"]: criterion for criterion in gate["criteria"]}
    assert criteria["S3"]["observed"]["controls"]["false_positives"] == 1
    assert criteria["S3"]["passed"] is False
    assert gate["gate_passed"] is False


def test_tampered_cliff_original_box_triggers_k2(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "dispatch_cliff.json")
    target_index = data["witnesses"][0]["target_index"]
    box = data["witnesses"][0]["base"]["boxes"][target_index]
    box[0] = round(box[0] + 1.0, 3)
    _write(tmp_path / "dispatch_cliff.json", data)
    gate = module.build_gate()
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert kills["K2"]["triggered"] is True
    assert kills["K2"]["observed"]["changed_original_box_witnesses"] == 1
    assert gate["gate_passed"] is False


def test_tampered_cliff_added_box_overlap_fails_witness_verification(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "dispatch_cliff.json")
    witness = data["witnesses"][0]
    witness["added_box"] = [106.0, 100.0, 108.0, 102.0]
    aug_boxes = witness["base"]["boxes"] + [witness["added_box"]]
    aug_scores = witness["base"]["scores"] + [witness["added_score"]]
    aug_labels = witness["base"]["labels"] + [witness["added_label"]]
    witness["augmented"]["inputs_sha256"] = canonical_input_sha256(
        aug_boxes, aug_scores, aug_labels
    )
    _write(tmp_path / "dispatch_cliff.json", data)
    gate = module.build_gate()
    criteria = {criterion["id"]: criterion for criterion in gate["criteria"]}
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert criteria["S2"]["observed"]["dispatch_cliff"]["witnesses"] == 5
    assert kills["K2"]["observed"]["unrelated_violation_witnesses"] == 1
    assert gate["gate_passed"] is False


def test_tampered_repair_keep_set_fails_s4_and_k3(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "random_repair.json")
    item = data["sets"][0]
    assert len(item["per_class_keep"]) > 0
    item["per_class_keep"] = item["per_class_keep"][1:]
    _write(tmp_path / "random_repair.json", data)
    gate = module.build_gate()
    criteria = {criterion["id"]: criterion for criterion in gate["criteria"]}
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert criteria["S4"]["observed"]["repair"]["keep_set_mismatches"] == 1
    assert criteria["S4"]["passed"] is False
    assert kills["K3"]["triggered"] is True
    assert gate["gate_passed"] is False


def test_tampered_oracle_record_triggers_integrity_kill(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "fixtures.json")
    data["rows"][0]["oracle_keep"] = []
    _write(tmp_path / "fixtures.json", data)
    _rewrite_manifest(tmp_path)
    gate = module.build_gate()
    kills = {kill["id"]: kill for kill in gate["kill_criteria"]}
    assert kills["K4"]["triggered"] is True
    assert any(
        issue.startswith("oracle-record-mismatch:fixture:")
        for issue in kills["K4"]["observed"]["integrity"]["issues"]
    )
    assert gate["gate_passed"] is False


def test_check_mode_detects_stale_or_missing_gate_json(
    tmp_path: Path, monkeypatch: Any
) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    assert module.main(["--check"]) == 0
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(gate_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert module.main(["--check"]) != 0
    gate_path.unlink()
    assert module.main(["--check"]) != 0
