"""Recompute the nmscliff gate from checked-in evidence and write reports/gate.json.

All criterion observations are recomputed from raw per-fixture inputs/outputs in
reports/fixtures.json, reports/dispatch_cliff.json and reports/random_repair.json
with the independent pure-Python float64 oracle in nmscliff.evaluate. The
SHA-256 evidence manifest and stored summaries are verified; missing, malformed,
tampered or stale evidence fails closed. ``--check`` verifies freshness of the
checked-in reports/gate.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nmscliff.evaluate import evaluate_evidence  # noqa: E402

REPORTS = ROOT / "reports"
EVIDENCE = ("fixtures.json", "dispatch_cliff.json", "random_repair.json", "findings.md")
JSON_EVIDENCE = ("fixtures.json", "dispatch_cliff.json", "random_repair.json")
MANIFEST_NAME = "evidence-sha256.json"
MANIFEST_SCHEMA = "nmscliff.evidence-sha256/v1"
GATE_SOURCE = (
    "GATE.md (pre-registered, copied from proposals/batch-15-selected.md section 1 nmscliff)"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json_report(name: str, issues: list[str]) -> dict[str, Any] | None:
    path = REPORTS / name
    if not path.is_file():
        issues.append(f"missing:{name}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"malformed-json:{name}:{type(exc).__name__}")
        return None
    if not isinstance(payload, dict):
        issues.append(f"malformed-json:{name}:not-object")
        return None
    return payload


def _verify_manifest(issues: list[str]) -> None:
    manifest_path = REPORTS / MANIFEST_NAME
    if not manifest_path.is_file():
        issues.append(f"missing:{MANIFEST_NAME}")
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"malformed-json:{MANIFEST_NAME}:{type(exc).__name__}")
        return
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        issues.append(f"bad-schema:{MANIFEST_NAME}")
        return
    files = manifest.get("files")
    if not isinstance(files, dict):
        issues.append(f"malformed-manifest-files:{MANIFEST_NAME}")
        return
    for name in EVIDENCE:
        path = REPORTS / name
        if not path.is_file():
            issues.append(f"hash-missing-file:{name}")
            continue
        if name not in files:
            issues.append(f"manifest-missing:{name}")
            continue
        if files[name] != _sha(path):
            issues.append(f"hash-mismatch:{name}")
    for name in sorted(set(files) - set(EVIDENCE)):
        issues.append(f"manifest-extra:{name}")


def build_gate() -> dict[str, Any]:
    issues: list[str] = []
    _verify_manifest(issues)
    fixtures_ev = _load_json_report("fixtures.json", issues)
    cliff_ev = _load_json_report("dispatch_cliff.json", issues)
    random_ev = _load_json_report("random_repair.json", issues)
    gate = evaluate_evidence(
        fixtures_ev, cliff_ev, random_ev, external_issues=issues
    )
    payload = dict(gate)
    payload["gate_source"] = GATE_SOURCE
    return payload


def render_gate(gate: dict[str, Any]) -> str:
    payload = dict(gate)
    payload["evidence_sha256"] = {
        name: _sha(REPORTS / name)
        for name in EVIDENCE
        if (REPORTS / name).is_file()
    }
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write_manifest() -> None:
    files = {
        name: _sha(REPORTS / name)
        for name in EVIDENCE
        if (REPORTS / name).is_file()
    }
    payload = {"schema": MANIFEST_SCHEMA, "files": files}
    (REPORTS / MANIFEST_NAME).write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    out = REPORTS / "gate.json"
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        gate = build_gate()
        text = render_gate(gate)
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    if all((REPORTS / name).is_file() for name in EVIDENCE):
        _write_manifest()
    gate = build_gate()
    text = render_gate(gate)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for criterion in gate["criteria"]:
        observed = json.dumps(criterion["observed"], sort_keys=True)
        print(f"  {criterion['id']}: passed={criterion['passed']} observed={observed}")
    for kill in gate["kill_criteria"]:
        observed = json.dumps(kill["observed"], sort_keys=True)
        print(f"  {kill['id']}: triggered={kill['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
