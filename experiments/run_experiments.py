"""Run the real pinned TorchVision suite and write checked-in raw evidence reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nmscliff.fixtures import load_suite  # noqa: E402
from nmscliff.gate import run_suite  # noqa: E402

REPORTS = ROOT / "reports"
SUITE_PATH = ROOT / "fixtures" / "nms.json"


def write_report(name: str, payload: Any) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def main() -> int:
    suite = load_suite(SUITE_PATH)
    result = run_suite(suite)
    write_report("fixtures.json", result["fixtures"])
    write_report("dispatch_cliff.json", result["dispatch_cliff"])
    write_report("random_repair.json", result["random_repair"])
    gate = result["gate"]
    summary = {
        "gate_passed": gate["gate_passed"],
        "all_success_passed": gate["all_success_passed"],
        "kill_triggered": gate["kill_triggered"],
        "criteria": {
            criterion["id"]: criterion["passed"] for criterion in gate["criteria"]
        },
        "fixtures_summary": result["fixtures"]["summary"],
        "cliff_summary": result["dispatch_cliff"]["summary"],
        "random_summary": result["random_repair"]["summary"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
