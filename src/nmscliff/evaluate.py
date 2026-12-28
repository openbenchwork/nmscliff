"""Pure-Python evaluation of checked-in nmscliff evidence and gate decision.

This module does not call TorchVision. It independently recomputes the float64
greedy IoU oracle from raw fixture arrays (rounding coordinates through
IEEE-754 binary32 first, matching the float32 tensors executed by TorchVision),
recomputes agreement/disagreement counts, validates cliff witnesses, and builds
the gate report. Any missing, malformed, inconsistent or tampered evidence
fails closed.
"""

from __future__ import annotations

import math
from typing import Any

from .fixtures import canonical_input_sha256
from .validation import f32, validate_raw_arrays

GATE_SCHEMA = "nmscliff.gate/v1"
FIXTURES_SCHEMA = "nmscliff.fixtures-evidence/v1"
CLIFF_SCHEMA = "nmscliff.cliff-evidence/v1"
RANDOM_SCHEMA = "nmscliff.random-evidence/v1"
REGISTERED_THRESHOLD = 0.5
CPU_NUMEL_SWITCH = 4000
EXPECTED_BOUNDARY = 32
EXPECTED_CONTROLS = 32
EXPECTED_REPAIR_CHECKED = 264
EXPECTED_RANDOM_SETS = 200
MIN_DISAGREEMENTS = 8
MIN_WITNESSES = 4
CLIFF_BASE_COUNT = 1000
CLIFF_AUGMENTED_COUNT = 1001


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _keep_list_valid(keep: Any, size: int) -> bool:
    if not isinstance(keep, list):
        return False
    if any(not _is_int(item) for item in keep):
        return False
    if len(set(keep)) != len(keep):
        return False
    return all(0 <= item < size for item in keep)


def _box_intersection_area(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def raw_oracle_keep(
    boxes: Any,
    scores: Any,
    labels: Any,
    iou_threshold: float,
) -> list[int]:
    """Independent float64 greedy IoU oracle over raw JSON arrays.

    Coordinates and scores are rounded to IEEE-754 binary32 (the dtype fed to
    TorchVision), then IoU arithmetic is performed in Python float64.
    """
    n = len(boxes)
    box_rows = [[f32(float(value)) for value in row] for row in boxes]
    score_rows = [f32(float(value)) for value in scores]
    label_rows = [int(value) for value in labels]
    if len(box_rows) != n or len(score_rows) != n or len(label_rows) != n:
        raise ValueError("mismatched prediction array lengths")
    for row in box_rows:
        if len(row) != 4:
            raise ValueError("box row must have four coordinates")
    order = sorted(range(n), key=lambda index: (-score_rows[index], index))
    suppressed = [False] * n
    kept: list[int] = []
    for position, index in enumerate(order):
        if suppressed[index]:
            continue
        kept.append(index)
        for other in order[position + 1 :]:
            if suppressed[other] or label_rows[other] != label_rows[index]:
                continue
            ax1, ay1, ax2, ay2 = box_rows[index]
            bx1, by1, bx2, by2 = box_rows[other]
            inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
                0.0, min(ay2, by2) - max(ay1, by1)
            )
            area_a = (ax2 - ax1) * (ay2 - ay1)
            area_b = (bx2 - bx1) * (by2 - by1)
            union = area_a + area_b - inter
            if union > 0.0 and inter / union > iou_threshold:
                suppressed[other] = True
    return kept


def expected_cpu_implementation(num_boxes: int) -> str:
    return "vanilla" if num_boxes * 4 > CPU_NUMEL_SWITCH else "coordinate_trick"


def _fixture_issue_flags(issues: list[str]) -> dict[str, bool]:
    coordinate_codes = {
        "malformed_boxes",
        "nonfinite_coordinate",
        "negative_coordinate",
        "inverted_box",
    }
    score_codes = {"malformed_scores", "nonfinite_score"}
    label_codes = {"malformed_labels", "invalid_label"}
    return {
        "invalid": bool(issues),
        "score_tie": "score_tie" in issues,
        "invalid_coordinate": any(code in issues for code in coordinate_codes),
        "degenerate_box": "degenerate_box" in issues,
        "invalid_score": any(code in issues for code in score_codes),
        "invalid_label": any(code in issues for code in label_codes),
        "issues": list(issues),
    }


def _evaluate_fixture_rows(
    rows: list[dict[str, Any]],
    threshold: float,
    internal_issues: list[str],
) -> dict[str, Any]:
    boundary_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    invalid_fixtures = 0
    score_tie_fixtures = 0
    invalid_coordinate_fixtures = 0
    degenerate_box_fixtures = 0
    invalid_score_fixtures = 0
    invalid_label_fixtures = 0
    oracle_record_mismatches = 0
    repair_mismatches = 0
    boundary_disagreements = 0
    control_disagreements = 0
    batched_keep_extra = 0
    batched_suppressed_extra = 0
    batched_oracle_fixture_mismatches = 0
    detail_rows: list[dict[str, Any]] = []

    for row in rows:
        if not isinstance(row, dict):
            internal_issues.append("malformed-fixture-row")
            invalid_fixtures += 1
            continue
        fixture_id = str(row.get("id", "unknown"))
        family = row.get("family")
        boxes = row.get("boxes")
        scores = row.get("scores")
        labels = row.get("labels")
        issues = validate_raw_arrays(boxes, scores, labels, cast_float32=True)
        flags = _fixture_issue_flags(issues)
        if flags["invalid"]:
            invalid_fixtures += 1
        if flags["score_tie"]:
            score_tie_fixtures += 1
        if flags["invalid_coordinate"]:
            invalid_coordinate_fixtures += 1
        if flags["degenerate_box"]:
            degenerate_box_fixtures += 1
        if flags["invalid_score"]:
            invalid_score_fixtures += 1
        if flags["invalid_label"]:
            invalid_label_fixtures += 1
        n = len(boxes) if isinstance(boxes, list) else 0
        try:
            oracle = raw_oracle_keep(boxes, scores, labels, threshold)
        except Exception:
            internal_issues.append(f"malformed-fixture-arrays:{fixture_id}")
            oracle = []
        recorded_oracle = row.get("oracle_keep")
        if recorded_oracle != oracle:
            oracle_record_mismatches += 1
            internal_issues.append(f"oracle-record-mismatch:fixture:{fixture_id}")
        batched = row.get("batched_keep")
        per_class = row.get("per_class_keep")
        if not _keep_list_valid(batched, n):
            internal_issues.append(f"invalid-keep-list:batched:{fixture_id}")
            batched_valid = []
        else:
            batched_valid = batched
        if not _keep_list_valid(per_class, n):
            internal_issues.append(f"invalid-keep-list:per_class:{fixture_id}")
            per_class_valid = []
        else:
            per_class_valid = per_class
        batched_set = set(batched_valid)
        per_class_set = set(per_class_valid)
        oracle_set = set(oracle)
        if per_class_set != oracle_set:
            repair_mismatches += 1
        if batched_set != oracle_set:
            batched_oracle_fixture_mismatches += 1
        if family == "boundary":
            boundary_rows.append(row)
            if flags["invalid"] or not _keep_list_valid(batched, n) or not _keep_list_valid(per_class, n):
                pass
            elif batched_set != per_class_set:
                boundary_disagreements += 1
                batched_keep_extra += len(batched_set - per_class_set)
                batched_suppressed_extra += len(per_class_set - batched_set)
        elif family == "control":
            control_rows.append(row)
            if flags["invalid"] is False and batched_set != per_class_set:
                control_disagreements += 1
        else:
            internal_issues.append(f"unknown-fixture-family:{fixture_id}:{family}")
        detail_rows.append(
            {
                "id": fixture_id,
                "family": family,
                "width": row.get("width"),
                "kind": row.get("kind"),
                "issues": issues,
                "disagreement": batched_set != per_class_set,
                "batched_keep": batched_valid,
                "per_class_keep": per_class_valid,
                "oracle_keep": oracle,
            }
        )
    summary = {
        "boundary_total": len(boundary_rows),
        "control_total": len(control_rows),
        "boundary_disagreements": boundary_disagreements,
        "control_disagreements": control_disagreements,
        "invalid_fixtures": invalid_fixtures,
        "score_tie_fixtures": score_tie_fixtures,
        "invalid_coordinate_fixtures": invalid_coordinate_fixtures,
        "degenerate_box_fixtures": degenerate_box_fixtures,
        "invalid_score_fixtures": invalid_score_fixtures,
        "invalid_label_fixtures": invalid_label_fixtures,
        "oracle_record_mismatches": oracle_record_mismatches,
        "repair_mismatches": repair_mismatches,
    }
    return {
        "summary": summary,
        "boundary_total": len(boundary_rows),
        "control_total": len(control_rows),
        "boundary_disagreements": boundary_disagreements,
        "control_disagreements": control_disagreements,
        "batched_keep_extra": batched_keep_extra,
        "batched_suppressed_extra": batched_suppressed_extra,
        "invalid_fixtures": invalid_fixtures,
        "score_tie_fixtures": score_tie_fixtures,
        "invalid_coordinate_fixtures": invalid_coordinate_fixtures,
        "degenerate_box_fixtures": degenerate_box_fixtures,
        "invalid_score_fixtures": invalid_score_fixtures,
        "invalid_label_fixtures": invalid_label_fixtures,
        "oracle_record_mismatches": oracle_record_mismatches,
        "repair_mismatches": repair_mismatches,
        "batched_oracle_fixture_mismatches": batched_oracle_fixture_mismatches,
        "details": detail_rows,
    }


def _check_cliff_witness(
    witness: dict[str, Any],
    cliff_ev: dict[str, Any],
    fixtures_by_id: dict[str, dict[str, Any]],
    threshold: float,
    internal_issues: list[str],
) -> dict[str, Any]:
    witness_id = str(witness.get("id", "unknown"))
    failures: dict[str, list[str]] = {
        "invalid_coordinate": [],
        "score_tie": [],
        "changed_original_box": [],
        "unrelated_violation": [],
        "survival": [],
        "invalid_keep": [],
        "dispatch": [],
    }
    base = witness.get("base")
    augmented = witness.get("augmented")
    if not isinstance(base, dict) or not isinstance(augmented, dict):
        failures["survival"].append("missing_base_or_augmented")
        return {
            "id": witness_id,
            "verified": False,
            "disappeared": False,
            "failures": failures,
            "base_count": 0,
            "augmented_count": 0,
            "target_index": None,
        }
    base_boxes = base.get("boxes")
    base_scores = base.get("scores")
    base_labels = base.get("labels")
    if not (
        isinstance(base_boxes, list)
        and isinstance(base_scores, list)
        and isinstance(base_labels, list)
    ):
        failures["invalid_coordinate"].append("malformed_base_arrays")
        return {
            "id": witness_id,
            "verified": False,
            "disappeared": False,
            "failures": failures,
            "base_count": 0,
            "augmented_count": 0,
            "target_index": None,
        }
    base_count = len(base_boxes)
    added_box = witness.get("added_box")
    added_score = witness.get("added_score")
    added_label = witness.get("added_label")
    target_index = witness.get("target_index")
    if not isinstance(added_box, list) or len(added_box) != 4:
        failures["unrelated_violation"].append("malformed_added_box")
        added_box = [float("nan")] * 4
    if not isinstance(target_index, int) or isinstance(target_index, bool):
        failures["survival"].append("invalid_target_index")
        target_index = -1
    aug_boxes = list(base_boxes) + [list(added_box)]
    aug_scores = list(base_scores) + [added_score]
    aug_labels = list(base_labels) + [added_label]
    aug_count = len(aug_boxes)
    if aug_count != base_count + 1:
        failures["survival"].append("augmented_not_base_plus_one")
    recorded_count = cliff_ev.get("base_count")
    recorded_aug_count = cliff_ev.get("augmented_count")
    if recorded_count != base_count or recorded_aug_count != aug_count:
        internal_issues.append(f"cliff-count-mismatch:{witness_id}")
        failures["survival"].append("cliff_count_field_mismatch")
    if base_count != CLIFF_BASE_COUNT or aug_count != CLIFF_AUGMENTED_COUNT:
        failures["survival"].append(
            f"count_not_1000_to_1001:{base_count}->{aug_count}"
        )

    base_issues = validate_raw_arrays(base_boxes, base_scores, base_labels, cast_float32=True)
    aug_issues = validate_raw_arrays(aug_boxes, aug_scores, aug_labels, cast_float32=True)
    for issue in base_issues:
        if issue == "score_tie":
            failures["score_tie"].append("base_score_tie")
        elif issue in {"malformed_boxes", "nonfinite_coordinate", "negative_coordinate", "inverted_box"}:
            failures["invalid_coordinate"].append(f"base:{issue}")
        elif issue == "degenerate_box":
            failures["invalid_coordinate"].append("base:degenerate_box")
    for issue in aug_issues:
        if issue == "score_tie":
            failures["score_tie"].append("augmented_score_tie")
        elif issue in {"malformed_boxes", "nonfinite_coordinate", "negative_coordinate", "inverted_box"}:
            failures["invalid_coordinate"].append(f"augmented:{issue}")
        elif issue == "degenerate_box":
            failures["invalid_coordinate"].append("augmented:degenerate_box")

    source_id = witness.get("source_fixture")
    source = fixtures_by_id.get(source_id) if isinstance(source_id, str) else None
    if source is None:
        failures["changed_original_box"].append("missing_source_fixture")
    else:
        source_boxes = source.get("boxes")
        source_scores = source.get("scores")
        source_labels = source.get("labels")
        source_n = len(source_boxes) if isinstance(source_boxes, list) else 0
        if (
            base_count < source_n
            or base_boxes[:source_n] != source_boxes
            or base_scores[:source_n] != source_scores
            or base_labels[:source_n] != source_labels
        ):
            failures["changed_original_box"].append("source_originals_changed")
        if 0 <= target_index < source_n:
            if base_boxes[target_index] != source_boxes[target_index]:
                failures["changed_original_box"].append("target_box_changed")
            if base_scores[target_index] != source_scores[target_index]:
                failures["changed_original_box"].append("target_score_changed")
            if base_labels[target_index] != source_labels[target_index]:
                failures["changed_original_box"].append("target_label_changed")
        else:
            failures["changed_original_box"].append("target_index_outside_source")

    expected_aug_digest = canonical_input_sha256(aug_boxes, aug_scores, aug_labels)
    if augmented.get("inputs_sha256") != expected_aug_digest:
        failures["changed_original_box"].append("augmented_inputs_digest_mismatch")
        internal_issues.append(f"cliff-augmented-digest-mismatch:{witness_id}")

    target_ok = 0 <= target_index < base_count
    if not target_ok:
        failures["survival"].append("target_index_out_of_range")
    target_label = base_labels[target_index] if target_ok else None
    if target_ok:
        if not isinstance(added_label, int) or isinstance(added_label, bool):
            failures["unrelated_violation"].append("malformed_added_label")
            failures["invalid_coordinate"].append("invalid_added_label")
        else:
            if added_label == target_label:
                failures["unrelated_violation"].append("added_label_equals_target_label")
            if added_label in set(base_labels):
                failures["unrelated_violation"].append("added_label_present_in_base")
        if added_box in base_boxes:
            failures["unrelated_violation"].append("added_box_duplicates_base")
        added_box_issues = validate_raw_arrays(
            [added_box], [1.0], [0], cast_float32=True
        )
        if any(
            code
            in {
                "malformed_boxes",
                "nonfinite_coordinate",
                "negative_coordinate",
                "inverted_box",
                "degenerate_box",
            }
            for code in added_box_issues
        ):
            failures["unrelated_violation"].append("added_box_invalid")
        if (
            not isinstance(added_score, (int, float))
            or isinstance(added_score, bool)
            or not math.isfinite(float(added_score))
        ):
            failures["unrelated_violation"].append("malformed_added_score")
        else:
            numeric_base_scores = [float(value) for value in base_scores]
            if float(added_score) >= min(numeric_base_scores):
                failures["unrelated_violation"].append("added_score_not_low_confidence")
            if f32(float(added_score)) in {f32(value) for value in numeric_base_scores}:
                failures["unrelated_violation"].append("added_score_ties_base")
        try:
            for index, original_box in enumerate(base_boxes):
                if _box_intersection_area(added_box, original_box) > 0.0:
                    failures["unrelated_violation"].append(f"added_overlaps_original:{index}")
                    break
        except Exception:
            failures["unrelated_violation"].append("added_overlap_check_failed")

    base_batched = base.get("batched_keep")
    base_per_class = base.get("per_class_keep")
    base_oracle_record = base.get("oracle_keep")
    aug_batched = augmented.get("batched_keep")
    aug_per_class = augmented.get("per_class_keep")
    aug_oracle_record = augmented.get("oracle_keep")
    for name, keep, size in (
        ("base_batched", base_batched, base_count),
        ("base_per_class", base_per_class, base_count),
        ("base_oracle", base_oracle_record, base_count),
        ("aug_batched", aug_batched, aug_count),
        ("aug_per_class", aug_per_class, aug_count),
        ("aug_oracle", aug_oracle_record, aug_count),
    ):
        if not _keep_list_valid(keep, size):
            failures["invalid_keep"].append(f"invalid_{name}")
            internal_issues.append(f"invalid-keep-list:{witness_id}:{name}")
    try:
        oracle_base = raw_oracle_keep(base_boxes, base_scores, base_labels, threshold)
    except Exception:
        failures["invalid_coordinate"].append("oracle_base_failed")
        internal_issues.append(f"malformed-cliff-base:{witness_id}")
        oracle_base = []
    try:
        oracle_aug = raw_oracle_keep(aug_boxes, aug_scores, aug_labels, threshold)
    except Exception:
        failures["invalid_coordinate"].append("oracle_augmented_failed")
        internal_issues.append(f"malformed-cliff-augmented:{witness_id}")
        oracle_aug = []
    if base_oracle_record != oracle_base:
        internal_issues.append(f"oracle-record-mismatch:cliff-base:{witness_id}")
        failures["invalid_keep"].append("base_oracle_record_mismatch")
    if aug_oracle_record != oracle_aug:
        internal_issues.append(f"oracle-record-mismatch:cliff-augmented:{witness_id}")
        failures["invalid_keep"].append("augmented_oracle_record_mismatch")

    base_batched_present = target_index in base_batched if _keep_list_valid(base_batched, base_count) else False
    aug_batched_present = target_index in aug_batched if _keep_list_valid(aug_batched, aug_count) else False
    survival_changed = target_ok and (base_batched_present != aug_batched_present)
    if target_ok and not survival_changed:
        failures["survival"].append("target_survival_unchanged")
    if _keep_list_valid(base_batched, base_count) and _keep_list_valid(base_per_class, base_count):
        if sorted(base_batched) == sorted(base_per_class):
            failures["survival"].append("base_batched_equals_per_class")
    if _keep_list_valid(aug_batched, aug_count) and _keep_list_valid(aug_per_class, aug_count):
        if sorted(aug_batched) != sorted(aug_per_class):
            failures["survival"].append("augmented_batched_not_per_class")
    if _keep_list_valid(aug_batched, aug_count) and oracle_aug:
        if sorted(aug_batched) != sorted(oracle_aug):
            failures["survival"].append("augmented_batched_not_oracle")
    if _keep_list_valid(base_per_class, base_count) and oracle_base:
        if sorted(base_per_class) != sorted(oracle_base):
            failures["survival"].append("base_per_class_not_oracle")
    if _keep_list_valid(aug_per_class, aug_count) and oracle_aug:
        if sorted(aug_per_class) != sorted(oracle_aug):
            failures["survival"].append("augmented_per_class_not_oracle")
    if oracle_base and oracle_aug:
        if [index for index in oracle_aug if index < base_count] != oracle_base:
            failures["survival"].append("oracle_original_survival_changed")
    if _keep_list_valid(base_per_class, base_count) and _keep_list_valid(aug_per_class, aug_count):
        if [index for index in aug_per_class if index < base_count] != base_per_class:
            failures["survival"].append("per_class_original_survival_changed")

    if witness.get("base_impl") != expected_cpu_implementation(base_count):
        failures["dispatch"].append("base_impl_mismatch")
    if witness.get("augmented_impl") != expected_cpu_implementation(aug_count):
        failures["dispatch"].append("augmented_impl_mismatch")
    if expected_cpu_implementation(base_count) != "coordinate_trick":
        failures["dispatch"].append("base_not_coordinate_trick")
    if expected_cpu_implementation(aug_count) != "vanilla":
        failures["dispatch"].append("augmented_not_vanilla")

    verified = all(not items for items in failures.values())
    disappeared = bool(target_ok and base_batched_present and not aug_batched_present)
    return {
        "id": witness_id,
        "verified": verified,
        "disappeared": disappeared,
        "failures": failures,
        "base_count": base_count,
        "augmented_count": aug_count,
        "target_index": target_index if target_ok else None,
        "base_target_kept": bool(target_ok and base_batched_present),
        "augmented_target_kept": bool(target_ok and aug_batched_present),
    }


def _check_cliff_evidence(
    cliff_ev: dict[str, Any],
    fixtures_by_id: dict[str, dict[str, Any]],
    threshold: float,
    internal_issues: list[str],
) -> dict[str, Any]:
    witnesses = cliff_ev.get("witnesses")
    if not isinstance(witnesses, list):
        internal_issues.append("malformed-cliff-witnesses")
        witnesses = []
    rows = [
        _check_cliff_witness(witness, cliff_ev, fixtures_by_id, threshold, internal_issues)
        for witness in witnesses
        if isinstance(witness, dict)
    ]
    if len(rows) != len(witnesses):
        internal_issues.append("malformed-cliff-witness-row")
    category_counts = {
        "invalid_coordinate": 0,
        "score_tie": 0,
        "changed_original_box": 0,
        "unrelated_violation": 0,
        "survival": 0,
        "invalid_keep": 0,
        "dispatch": 0,
    }
    failure_list: list[str] = []
    for row in rows:
        for category, items in row["failures"].items():
            if items:
                category_counts[category] += 1
                for item in items:
                    failure_list.append(f"{row['id']}:{category}:{item}")
    verified = sum(1 for row in rows if row["verified"])
    disappeared = sum(1 for row in rows if row["verified"] and row["disappeared"])
    base_counts = sorted({row["base_count"] for row in rows})
    augmented_counts = sorted({row["augmented_count"] for row in rows})
    summary = {
        "witnesses_checked": len(rows),
        "witnesses_verified": verified,
        "witnesses_disappeared": disappeared,
        "base_count": cliff_ev.get("base_count"),
        "augmented_count": cliff_ev.get("augmented_count"),
    }
    return {
        "witnesses_checked": len(rows),
        "witnesses_verified": verified,
        "witnesses_disappeared": disappeared,
        "base_counts": base_counts,
        "augmented_counts": augmented_counts,
        "category_counts": category_counts,
        "failures": failure_list,
        "rows": rows,
        "summary": summary,
    }


def _check_random_evidence(
    random_ev: dict[str, Any],
    threshold: float,
    internal_issues: list[str],
) -> dict[str, Any]:
    sets = random_ev.get("sets")
    if not isinstance(sets, list):
        internal_issues.append("malformed-random-sets")
        sets = []
    mismatches = 0
    oracle_record_mismatches = 0
    batched_oracle_mismatches = 0
    total_boxes = 0
    for item in sets:
        if not isinstance(item, dict):
            internal_issues.append("malformed-random-set-row")
            mismatches += 1
            continue
        set_id = str(item.get("id", "unknown"))
        boxes = item.get("boxes")
        scores = item.get("scores")
        labels = item.get("labels")
        issues = validate_raw_arrays(boxes, scores, labels, cast_float32=True)
        if issues:
            internal_issues.append(f"invalid-random-input:{set_id}:{','.join(issues)}")
        n = len(boxes) if isinstance(boxes, list) else 0
        total_boxes += n
        try:
            oracle = raw_oracle_keep(boxes, scores, labels, threshold)
        except Exception:
            internal_issues.append(f"malformed-random-arrays:{set_id}")
            oracle = []
        if item.get("oracle_keep") != oracle:
            oracle_record_mismatches += 1
            internal_issues.append(f"oracle-record-mismatch:random:{set_id}")
        per_class = item.get("per_class_keep")
        if not _keep_list_valid(per_class, n):
            internal_issues.append(f"invalid-keep-list:random:per_class:{set_id}")
            per_class_set: set[int] = set()
            mismatches += 1
        else:
            per_class_set = set(per_class)
            if per_class_set != set(oracle):
                mismatches += 1
        batched = item.get("batched_keep")
        if not _keep_list_valid(batched, n):
            internal_issues.append(f"invalid-keep-list:random:batched:{set_id}")
        elif set(batched) != set(oracle):
            batched_oracle_mismatches += 1
    summary = {
        "sets_checked": len(sets),
        "keep_set_mismatches": mismatches,
        "total_boxes": total_boxes,
        "oracle_record_mismatches": oracle_record_mismatches,
        "batched_oracle_mismatches": batched_oracle_mismatches,
    }
    return {
        "sets_checked": len(sets),
        "keep_set_mismatches": mismatches,
        "total_boxes": total_boxes,
        "oracle_record_mismatches": oracle_record_mismatches,
        "batched_oracle_mismatches": batched_oracle_mismatches,
        "summary": summary,
    }


def _fail_closed_gate(issues: list[str]) -> dict[str, Any]:
    criteria = [
        {
            "id": "S1",
            "description": (
                "Execute all 32 near-boundary fixtures and 32 comfortably separated controls. "
                "Find at least eight genuine disagreements between batched and per-class NMS "
                "on the boundary fixtures."
            ),
            "threshold": (
                "boundary.total == 32, boundary.disagreements >= 8, controls.total == 32"
            ),
            "observed": {
                "boundary": {"total": 0, "disagreements": 0},
                "controls": {"total": 0},
            },
            "passed": False,
        },
        {
            "id": "S2",
            "description": (
                "Demonstrate at least four cases where moving from 1,000 to 1,001 boxes "
                "changes an original detection's survival solely through an added unrelated box."
            ),
            "threshold": "dispatch_cliff.witnesses >= 4",
            "observed": {"dispatch_cliff": {"witnesses": 0, "checked": 0}},
            "passed": False,
        },
        {
            "id": "S3",
            "description": (
                "Produce zero false alarms on controls and zero fixtures with score ties, "
                "invalid coordinates or degenerate boxes."
            ),
            "threshold": "controls.false_positives == 0, invalid_fixtures == 0",
            "observed": {
                "controls": {"total": 0, "false_positives": 0},
                "fixtures": {"total": 0, "invalid_fixtures": 0},
            },
            "passed": False,
        },
        {
            "id": "S4",
            "description": (
                "Verify the per-class repair against the independent oracle on all 64 fixtures "
                "and 200 seeded random prediction sets."
            ),
            "threshold": "repair.checked == 264, repair.keep_set_mismatches == 0",
            "observed": {"repair": {"checked": 0, "keep_set_mismatches": 0}},
            "passed": False,
        },
    ]
    kills = [
        {
            "id": "K1",
            "description": "boundary.disagreements < 8 or dispatch_cliff.witnesses < 4",
            "observed": {"boundary_disagreements": 0, "dispatch_cliff_witnesses": 0},
            "triggered": True,
        },
        {
            "id": "K2",
            "description": (
                "Any witness depends on invalid coordinates, tied scores or a changed original box"
            ),
            "observed": {"witness_issues": ["evidence-unavailable"]},
            "triggered": True,
        },
        {
            "id": "K3",
            "description": "Any remaining repaired keep-set disagreement",
            "observed": {"repair_keep_set_mismatches": 0, "evidence_unavailable": True},
            "triggered": True,
        },
        {
            "id": "K4",
            "description": (
                "Checked-in evidence is missing, malformed, hash-mismatched, or "
                "summary-inconsistent; gate fails closed"
            ),
            "observed": {"integrity": {"ok": False, "issues": list(issues)}},
            "triggered": True,
        },
    ]
    return {
        "schema": GATE_SCHEMA,
        "criteria": criteria,
        "kill_criteria": kills,
        "flags": {
            "evidence_integrity_ok": False,
            "gate_passed": False,
        },
        "all_success_passed": False,
        "kill_triggered": True,
        "gate_passed": False,
    }


def evaluate_evidence(
    fixtures_ev: dict[str, Any] | None,
    cliff_ev: dict[str, Any] | None,
    random_ev: dict[str, Any] | None,
    external_issues: list[str] | None = None,
) -> dict[str, Any]:
    """Recompute all criteria and kill criteria from raw checked-in evidence."""
    integrity_issues: list[str] = list(external_issues or [])
    try:
        if not isinstance(fixtures_ev, dict):
            raise ValueError("fixtures evidence is missing or malformed")
        if not isinstance(cliff_ev, dict):
            raise ValueError("dispatch-cliff evidence is missing or malformed")
        if not isinstance(random_ev, dict):
            raise ValueError("random-repair evidence is missing or malformed")
        if fixtures_ev.get("schema") != FIXTURES_SCHEMA:
            integrity_issues.append("bad-schema:fixtures")
        if cliff_ev.get("schema") != CLIFF_SCHEMA:
            integrity_issues.append("bad-schema:dispatch_cliff")
        if random_ev.get("schema") != RANDOM_SCHEMA:
            integrity_issues.append("bad-schema:random_repair")
        thresholds = {
            "fixtures": fixtures_ev.get("iou_threshold"),
            "cliff": cliff_ev.get("iou_threshold"),
            "random": random_ev.get("iou_threshold"),
        }
        for name, value in thresholds.items():
            if value != REGISTERED_THRESHOLD:
                integrity_issues.append(f"unexpected-iou-threshold:{name}:{value}")
        threshold = REGISTERED_THRESHOLD

        rows = fixtures_ev.get("rows")
        if not isinstance(rows, list):
            integrity_issues.append("malformed-fixtures-rows")
            rows = []
        fixture_result = _evaluate_fixture_rows(rows, threshold, integrity_issues)
        fixtures_by_id = {
            str(row.get("id")): row for row in rows if isinstance(row, dict)
        }
        fixture_summary_recorded = fixtures_ev.get("summary")
        if fixture_summary_recorded != fixture_result["summary"]:
            integrity_issues.append("summary-mismatch:fixtures")

        cliff_result = _check_cliff_evidence(
            cliff_ev, fixtures_by_id, threshold, integrity_issues
        )
        cliff_summary_recorded = cliff_ev.get("summary")
        if cliff_summary_recorded != cliff_result["summary"]:
            integrity_issues.append("summary-mismatch:dispatch_cliff")
        if cliff_ev.get("base_count") != CLIFF_BASE_COUNT:
            integrity_issues.append("unexpected-cliff-base-count")
        if cliff_ev.get("augmented_count") != CLIFF_AUGMENTED_COUNT:
            integrity_issues.append("unexpected-cliff-augmented-count")

        random_result = _check_random_evidence(random_ev, threshold, integrity_issues)
        random_summary_recorded = random_ev.get("summary")
        if random_summary_recorded != random_result["summary"]:
            integrity_issues.append("summary-mismatch:random_repair")
        if random_ev.get("seed") not in (None, 20261228):
            integrity_issues.append("unexpected-random-seed")

        boundary_total = fixture_result["boundary_total"]
        control_total = fixture_result["control_total"]
        boundary_disagreements = fixture_result["boundary_disagreements"]
        control_false_positives = fixture_result["control_disagreements"]
        invalid_fixtures = fixture_result["invalid_fixtures"]
        clf_verified = cliff_result["witnesses_verified"]
        repair_checked = fixture_result["boundary_total"] + fixture_result["control_total"] + random_result["sets_checked"]
        fixture_count = fixture_result["boundary_total"] + fixture_result["control_total"]
        repair_mismatches = fixture_result["repair_mismatches"] + random_result["keep_set_mismatches"]
        oracle_record_mismatches = (
            fixture_result["oracle_record_mismatches"] + random_result["oracle_record_mismatches"]
        )

        s1 = boundary_total == EXPECTED_BOUNDARY and boundary_disagreements >= MIN_DISAGREEMENTS and control_total == EXPECTED_CONTROLS
        s2 = clf_verified >= MIN_WITNESSES
        s3 = control_false_positives == 0 and invalid_fixtures == 0
        s4 = repair_checked == EXPECTED_REPAIR_CHECKED and repair_mismatches == 0

        k1 = not (boundary_disagreements >= MIN_DISAGREEMENTS and clf_verified >= MIN_WITNESSES)
        k2 = bool(
            cliff_result["category_counts"]["invalid_coordinate"]
            or cliff_result["category_counts"]["score_tie"]
            or cliff_result["category_counts"]["changed_original_box"]
        )
        k3 = repair_mismatches > 0
        k4 = bool(integrity_issues)

        criteria = [
            {
                "id": "S1",
                "description": (
                    "Execute all 32 near-boundary fixtures and 32 comfortably separated controls. "
                    "Find at least eight genuine disagreements between batched and per-class NMS "
                    "on the boundary fixtures."
                ),
                "threshold": (
                    "boundary.total == 32, boundary.disagreements >= 8, controls.total == 32"
                ),
                "observed": {
                    "boundary": {
                        "total": boundary_total,
                        "disagreements": boundary_disagreements,
                        "batched_keep_extra": fixture_result["batched_keep_extra"],
                        "batched_suppressed_extra": fixture_result["batched_suppressed_extra"],
                        "batched_oracle_mismatches": fixture_result["batched_oracle_fixture_mismatches"],
                    },
                    "controls": {"total": control_total},
                },
                "passed": bool(s1),
            },
            {
                "id": "S2",
                "description": (
                    "Demonstrate at least four cases where moving from 1,000 to 1,001 boxes "
                    "changes an original detection's survival solely through an added unrelated box."
                ),
                "threshold": "dispatch_cliff.witnesses >= 4",
                "observed": {
                    "dispatch_cliff": {
                        "witnesses": clf_verified,
                        "checked": cliff_result["witnesses_checked"],
                        "disappeared": cliff_result["witnesses_disappeared"],
                        "base_counts": cliff_result["base_counts"],
                        "augmented_counts": cliff_result["augmented_counts"],
                        "failures": cliff_result["failures"],
                    }
                },
                "passed": bool(s2),
            },
            {
                "id": "S3",
                "description": (
                    "Produce zero false alarms on controls and zero fixtures with score ties, "
                    "invalid coordinates or degenerate boxes."
                ),
                "threshold": "controls.false_positives == 0, invalid_fixtures == 0",
                "observed": {
                    "controls": {
                        "total": control_total,
                        "false_positives": control_false_positives,
                        "false_positive_rate": (
                            control_false_positives / control_total if control_total else 0.0
                        ),
                    },
                    "fixtures": {
                        "total": len(rows),
                        "invalid_fixtures": invalid_fixtures,
                        "score_ties": fixture_result["score_tie_fixtures"],
                        "invalid_coordinates": fixture_result["invalid_coordinate_fixtures"],
                        "degenerate_boxes": fixture_result["degenerate_box_fixtures"],
                        "invalid_scores": fixture_result["invalid_score_fixtures"],
                        "invalid_labels": fixture_result["invalid_label_fixtures"],
                    },
                },
                "passed": bool(s3),
            },
            {
                "id": "S4",
                "description": (
                    "Verify the per-class repair against the independent oracle on all 64 fixtures "
                    "and 200 seeded random prediction sets."
                ),
                "threshold": "repair.checked == 264, repair.keep_set_mismatches == 0",
                "observed": {
                    "repair": {
                        "checked": repair_checked,
                        "fixtures_checked": fixture_count,
                        "random_sets_checked": random_result["sets_checked"],
                        "keep_set_mismatches": repair_mismatches,
                        "fixture_mismatches": fixture_result["repair_mismatches"],
                        "random_mismatches": random_result["keep_set_mismatches"],
                        "oracle_record_mismatches": oracle_record_mismatches,
                        "batched_vs_oracle_fixture_mismatches": fixture_result[
                            "batched_oracle_fixture_mismatches"
                        ],
                        "batched_vs_oracle_random_mismatches": random_result[
                            "batched_oracle_mismatches"
                        ],
                    }
                },
                "passed": bool(s4),
            },
        ]
        witness_issues = cliff_result["failures"]
        kills = [
            {
                "id": "K1",
                "description": "boundary.disagreements < 8 or dispatch_cliff.witnesses < 4",
                "observed": {
                    "boundary_disagreements": boundary_disagreements,
                    "dispatch_cliff_witnesses": clf_verified,
                },
                "triggered": bool(k1),
            },
            {
                "id": "K2",
                "description": (
                    "Any witness depends on invalid coordinates, tied scores or a changed original box"
                ),
                "observed": {
                    "invalid_coordinate_witnesses": cliff_result["category_counts"][
                        "invalid_coordinate"
                    ],
                    "score_tie_witnesses": cliff_result["category_counts"]["score_tie"],
                    "changed_original_box_witnesses": cliff_result["category_counts"][
                        "changed_original_box"
                    ],
                    "unrelated_violation_witnesses": cliff_result["category_counts"][
                        "unrelated_violation"
                    ],
                    "witness_issues": witness_issues,
                },
                "triggered": bool(k2),
            },
            {
                "id": "K3",
                "description": "Any remaining repaired keep-set disagreement",
                "observed": {
                    "repair_keep_set_mismatches": repair_mismatches,
                    "fixture_mismatches": fixture_result["repair_mismatches"],
                    "random_mismatches": random_result["keep_set_mismatches"],
                },
                "triggered": bool(k3),
            },
            {
                "id": "K4",
                "description": (
                    "Checked-in evidence is missing, malformed, hash-mismatched, or "
                    "summary-inconsistent; gate fails closed"
                ),
                "observed": {
                    "integrity": {
                        "ok": not integrity_issues,
                        "issues": list(integrity_issues),
                    }
                },
                "triggered": bool(k4),
            },
        ]
        all_success = all(criterion["passed"] for criterion in criteria)
        kill_triggered = any(kill["triggered"] for kill in kills)
        gate_passed = bool(all_success and not kill_triggered)
        flags = {
            "boundary_disagreements_ge_8": boundary_disagreements >= MIN_DISAGREEMENTS,
            "cliff_witnesses_ge_4": clf_verified >= MIN_WITNESSES,
            "controls_zero_false_positives": control_false_positives == 0,
            "fixtures_valid": invalid_fixtures == 0,
            "repair_checked_264": repair_checked == EXPECTED_REPAIR_CHECKED,
            "repair_zero_mismatches": repair_mismatches == 0,
            "evidence_integrity_ok": not integrity_issues,
            "gate_passed": gate_passed,
        }
        return {
            "schema": GATE_SCHEMA,
            "criteria": criteria,
            "kill_criteria": kills,
            "flags": flags,
            "all_success_passed": bool(all_success),
            "kill_triggered": bool(kill_triggered),
            "gate_passed": gate_passed,
        }
    except Exception as exc:  # fail closed on any unexpected malformed evidence
        integrity_issues.append(f"evaluation-error:{type(exc).__name__}:{exc}")
        return _fail_closed_gate(integrity_issues)
