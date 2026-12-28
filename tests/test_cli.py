"""Live CLI tests for gate, scan and repair commands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nmscliff.fixtures import build_suite

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "nmscliff", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _write_fixture_npz(path: Path, fixture: dict) -> None:
    np.savez(
        path,
        boxes=np.array(fixture["boxes"], dtype=np.float32),
        scores=np.array(fixture["scores"], dtype=np.float32),
        labels=np.array(fixture["labels"], dtype=np.int64),
    )


def test_live_cli_gate_matches_checked_in_result() -> None:
    proc = _run("gate", "--suite", "fixtures/nms.json")
    assert proc.returncode == 0, proc.stderr
    gate = json.loads(proc.stdout)
    checked = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert gate["criteria"] == checked["criteria"]
    assert gate["kill_criteria"] == checked["kill_criteria"]
    assert gate["flags"] == checked["flags"]


def test_live_cli_scan_and_repair_npz(tmp_path: Path) -> None:
    suite = build_suite()
    boundary = next(row for row in suite["boundary"] if row["id"] == "boundary-w2-k0")
    boundary_npz = tmp_path / "boundary.npz"
    _write_fixture_npz(boundary_npz, boundary)

    scan = _run("scan", "--predictions", str(boundary_npz))
    assert scan.returncode == 2, scan.stderr
    payload = json.loads(scan.stdout)
    assert payload["disagreement"] is True
    assert payload["batched_keep"] == [0, 1, 2]
    assert payload["per_class_keep"] == [0, 2]
    assert payload["oracle_keep"] == [0, 2]
    assert payload["batched_extra_vs_oracle"] == [1]
    assert payload["per_class_equals_oracle"] is True

    repaired_path = tmp_path / "repaired.npz"
    repair = _run(
        "repair", "--predictions", str(boundary_npz), "--out", str(repaired_path)
    )
    assert repair.returncode == 0, repair.stderr
    repair_payload = json.loads(repair.stdout)
    assert repair_payload["oracle_matches"] is True
    assert repair_payload["repaired_keep"] == [0, 2]
    assert repair_payload["dropped"] == 1
    with np.load(repaired_path, allow_pickle=False) as data:
        assert data["keep_indices"].tolist() == [0, 2]
        assert data["boxes"].shape == (2, 4)
        assert data["labels"].tolist() == [79, 1]
        assert data["scores"].tolist() == pytest.approx([0.9, 0.05])

    control = next(
        row for row in suite["controls"] if row["id"] == "control-w2-separated-0"
    )
    control_npz = tmp_path / "control.npz"
    _write_fixture_npz(control_npz, control)
    clean_scan = _run("scan", "--predictions", str(control_npz))
    assert clean_scan.returncode == 0, clean_scan.stderr
    clean_payload = json.loads(clean_scan.stdout)
    assert clean_payload["disagreement"] is False
    assert clean_payload["batched_equals_per_class"] is True
    assert clean_payload["per_class_equals_oracle"] is True


def test_live_cli_rejects_invalid_npz(tmp_path: Path) -> None:
    bad = tmp_path / "bad.npz"
    np.savez(
        bad,
        boxes=np.array([[1.0, 1.0, 1.0, 4.0]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        labels=np.array([0], dtype=np.int64),
    )
    proc = _run("scan", "--predictions", str(bad))
    assert proc.returncode == 1
    assert "degenerate_box" in proc.stderr
    missing = _run("scan", "--predictions", str(tmp_path / "missing.npz"))
    assert missing.returncode == 1
