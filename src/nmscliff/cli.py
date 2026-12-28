"""Command-line interface for nmscliff."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .engines import scan_predictions
from .fixtures import load_suite
from .gate import evaluate_live_suite
from .validation import (
    PredictionError,
    build_predictions_npz,
    load_predictions_npz,
)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


def _cmd_gate(args: argparse.Namespace) -> int:
    try:
        suite = load_suite(args.suite)
        gate = evaluate_live_suite(suite)
    except Exception as exc:
        print(f"nmscliff gate error: {exc}", file=sys.stderr)
        return 1
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(gate, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    _print_json(gate)
    return 0 if gate["gate_passed"] else 2


def _cmd_scan(args: argparse.Namespace) -> int:
    try:
        boxes, scores, labels = load_predictions_npz(args.predictions)
        result = scan_predictions(boxes, scores, labels, float(args.threshold))
    except (PredictionError, ValueError) as exc:
        print(f"nmscliff scan error: {exc}", file=sys.stderr)
        return 1
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    _print_json(result)
    return 2 if result["disagreement"] else 0


def _cmd_repair(args: argparse.Namespace) -> int:
    try:
        boxes, scores, labels = load_predictions_npz(args.predictions)
        result = scan_predictions(boxes, scores, labels, float(args.threshold))
    except (PredictionError, ValueError) as exc:
        print(f"nmscliff repair error: {exc}", file=sys.stderr)
        return 1
    per_class_keep = result["per_class_keep"]
    oracle_keep = result["oracle_keep"]
    batched_keep = result["batched_keep"]
    matches = sorted(per_class_keep) == sorted(oracle_keep)
    try:
        out_path = build_predictions_npz(
            args.out,
            boxes,
            scores,
            labels,
            [int(index) for index in per_class_keep],
            [int(index) for index in oracle_keep],
            [int(index) for index in batched_keep],
            float(args.threshold),
        )
    except OSError as exc:
        print(f"nmscliff repair error: {exc}", file=sys.stderr)
        return 1
    summary = {
        "predictions": str(args.predictions),
        "repaired_npz": str(out_path),
        "iou_threshold": float(args.threshold),
        "num_boxes": result["num_boxes"],
        "kept": len(per_class_keep),
        "dropped": result["num_boxes"] - len(per_class_keep),
        "oracle_keep": oracle_keep,
        "batched_keep": batched_keep,
        "repaired_keep": per_class_keep,
        "oracle_matches": matches,
        "batched_disagreement": result["disagreement"],
    }
    _print_json(summary)
    return 0 if matches else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nmscliff",
        description=(
            "Find object-detection decisions that change under TorchVision batched_nms "
            "class-offset rounding or the 1,000-box CPU dispatch threshold."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gate_parser = subparsers.add_parser(
        "gate", help="execute the pre-registered fixture suite gate"
    )
    gate_parser.add_argument(
        "--suite", required=True, help="path to the JSON fixture suite"
    )
    gate_parser.add_argument(
        "--report", default=None, help="optional path to write gate JSON"
    )
    gate_parser.set_defaults(func=_cmd_gate)

    scan_parser = subparsers.add_parser(
        "scan", help="compare batched_nms, per-class nms and float64 oracle on an NPZ dump"
    )
    scan_parser.add_argument(
        "--predictions", required=True, help="NPZ with boxes, scores and labels"
    )
    scan_parser.add_argument(
        "--threshold", type=float, default=0.5, help="IoU threshold (default 0.5)"
    )
    scan_parser.add_argument(
        "--output", default=None, help="optional path to write the JSON scan report"
    )
    scan_parser.set_defaults(func=_cmd_scan)

    repair_parser = subparsers.add_parser(
        "repair",
        help="write a per-class-repaired prediction NPZ and verify it against the oracle",
    )
    repair_parser.add_argument(
        "--predictions", required=True, help="NPZ with boxes, scores and labels"
    )
    repair_parser.add_argument(
        "--out", required=True, help="output NPZ path for repaired predictions"
    )
    repair_parser.add_argument(
        "--threshold", type=float, default=0.5, help="IoU threshold (default 0.5)"
    )
    repair_parser.set_defaults(func=_cmd_repair)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
