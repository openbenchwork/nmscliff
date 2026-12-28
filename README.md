# nmscliff

Find object detections whose non-maximum-suppression (NMS) decisions change when
an unrelated box enters `torchvision.ops.batched_nms`, reproduce the smallest
triggering inputs, and verify a numerically safer per-class repair against an
independent float64 IoU oracle.

`nmscliff` is CPU-only, runs offline at runtime, and uses real pinned
`torch==2.7.1` (CPU wheel) + `torchvision==0.22.1` (CPU wheel) — no images,
detector, model weights, GPU, paid APIs or network calls.

## Pre-registered gate (passed)

The gate was copied verbatim into [`GATE.md`](GATE.md) before implementation.
The automated check is `experiments/check_gate.py`, with checked-in result
[`reports/gate.json`](reports/gate.json):

| Criterion | Threshold | Observed | Passed |
|---|---|---|---|
| S1: execute 32 near-boundary fixtures + 32 controls; find ≥8 genuine batched-vs-per-class disagreements on boundary fixtures | `boundary.total == 32`, `boundary.disagreements >= 8`, `controls.total == 32` | `boundary.total=32`, `boundary.disagreements=13`, `controls.total=32` | yes |
| S2: ≥4 cases where moving from 1,000 to 1,001 boxes changes an original detection's survival solely through an added unrelated box | `dispatch_cliff.witnesses >= 4` | `witnesses=6` (6/6 checked, 6 disappeared) | yes |
| S3: zero control false alarms and zero fixtures with score ties, invalid coordinates or degenerate boxes | `controls.false_positives == 0`, `invalid_fixtures == 0` | `false_positives=0/32`, `invalid_fixtures=0/64` | yes |
| S4: verify per-class repair against independent oracle on 64 fixtures + 200 seeded random sets | `repair.checked == 264`, `repair.keep_set_mismatches == 0` | `checked=264`, `keep_set_mismatches=0` | yes |

Kill criteria: K1–K3 not triggered; K4 (fail-closed evidence-integrity check
added by the harness) not triggered. `gate_passed=true`,
`all_success_passed=true`, `kill_triggered=false`.

## Snapshot findings

Pinned runtime recorded in reports: Python 3.12.13, `torch==2.7.1+cpu`,
`torchvision==0.22.1+cpu`, `numpy==2.2.6`.

- **13 of 32** near-boundary fixtures changed suppression between real
  `batched_nms` and real per-class `nms` (gate asks ≥8). Breakdown by target
  width: 2 px → 4/8, 3 px → 2/8, 4 px → 3/8, 5 px → 4/8. In 7 cases batched NMS
  kept a low-score box that per-class/oracle suppressed; in 6 cases it
  suppressed a box that per-class/oracle kept. All 13 match the independent
  float64 oracle's decision for per-class NMS; batched NMS disagrees with the
  oracle on the same 13 fixtures.
- **6 of 6** dispatch-cliff witnesses: a class-79 pair embedded in 1,000 boxes
  is run with the coordinate trick (4,000 CPU elements). Adding one unrelated
  low-confidence class-0 box at `[2, 2, 4, 4]` (score 0.001, zero overlap with
  every original box) makes 1,001 boxes (4,004 elements), switching
  TorchVision 0.22.1 to its vanilla per-class loop; the original detection
  disappears (kept → suppressed). Verified with original boxes/scores/labels
  unchanged and oracle/per-class survival identical before and after adding the
  box.
- **0 of 32** comfortably separated controls raised false alarms; **0 of 64**
  fixtures had score ties, invalid coordinates, degenerate boxes, invalid
  scores or invalid labels.
- **264/264** repair checks matched the independent oracle with **0**
  keep-set mismatches: 64 suite fixtures + 200 seeded random prediction sets
  (seed `20261228`, 2,729 boxes). The repair is real per-class
  `torchvision.ops.nms` called independently per class in float64, sorted by
  descending score, so no class-identity offset is ever added to coordinates.
  On the 200 random sets, batched NMS also happened to match the oracle
  (0/200); the failures are geometrically near-boundary cases.

Full narrative and tables: [`reports/findings.md`](reports/findings.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (pinned in
`.python-version`; `uv` resolves the locked CPU environment).

```bash
uv sync --locked --extra dev

# Pre-registered gate command (prints gate JSON; exit 0 iff passed)
uv run python -m nmscliff gate --suite fixtures/nms.json

# Tests (30 offline + 8 live, zero skipped) and lint
uv run pytest -q
uv run ruff check .

# Regenerate fixtures/reports deterministically and verify gate freshness
make gate
uv run python experiments/check_gate.py --check
uv build
```

The pre-registered command in `GATE.md` is
`python -m nmscliff gate --suite fixtures/nms.json`; inside the locked
environment use `uv run python -m nmscliff gate --suite fixtures/nms.json` (or
`uv run nmscliff gate ...`).

## CLI

### `nmscliff gate --suite fixtures/nms.json [--report PATH]`

Executes all boundary/control fixtures, dispatch-cliff witnesses and 200 seeded
random repair sets with real TorchVision, recomputes the gate from raw results,
prints gate JSON, optionally writes it to `PATH`, and exits `0` if
`gate_passed` is true, `2` if the gate fails, `1` on error.

### `nmscliff scan --predictions preds.npz [--threshold 0.5] [--output PATH]`

Loads an NPZ prediction dump, validates it, compares real
`torchvision.ops.batched_nms`, real per-class `torchvision.ops.nms` and the
independent float64 greedy IoU oracle, and prints JSON containing
`batched_keep`, `per_class_keep`, `oracle_keep`, `batched_missing_vs_oracle`,
`batched_extra_vs_oracle`, `disagreement`, etc. Exit codes: `0` all agree,
`2` batched NMS disagrees with the oracle (exit code `2` is also useful in CI),
`1` invalid/missing input.

### `nmscliff repair --predictions preds.npz --out repaired.npz [--threshold 0.5]`

Writes a repaired NPZ containing the kept detections (`boxes`, `scores`,
`labels` filtered by per-class repair), plus `keep_indices`, `oracle_keep`,
`batched_keep` and `iou_threshold`, and prints a JSON summary. Exits `0` when
the per-class repair matches the oracle, `2` otherwise, `1` on invalid input.

### NPZ contract

Required keys: `boxes` `(N, 4)` `float32` or `float64` XYXY coordinates
(finite, nonnegative, `x1 < x2`, `y1 < y2`), `scores` `(N,)` `float32` or
`float64` (finite, pairwise distinct), `labels` `(N,)` integer (nonnegative).
`labels` may also be stored as `idxs`, `category_ids` or `class_ids`. Invalid
dumps are rejected with structured issue codes rather than silently processed.

## Python API

```python
import numpy as np
from nmscliff import (
    load_predictions_npz,
    scan_predictions,
    per_class_nms_keep,
    float64_greedy_iou_oracle,
    build_predictions_npz,
)

boxes, scores, labels = load_predictions_npz("preds.npz")
report = scan_predictions(boxes, scores, labels, iou_threshold=0.5)
print(report["batched_keep"], report["per_class_keep"], report["oracle_keep"])

# Note: scan_predictions is the NumPy-facing entry point; engines work on CPU tensors:
import torch
from nmscliff import batched_nms_keep, per_class_nms_keep
boxes_t = torch.tensor(boxes, dtype=torch.float64)
scores_t = torch.tensor(scores, dtype=torch.float64)
labels_t = torch.tensor(labels, dtype=torch.int64)
keep = per_class_nms_keep(boxes_t, scores_t, labels_t, 0.5)
oracle = float64_greedy_iou_oracle(boxes_t, scores_t, labels_t, 0.5)
build_predictions_npz("repaired.npz", boxes, scores, labels, keep, oracle,
                      batched_nms_keep(boxes_t, scores_t, labels_t, 0.5), 0.5)
```

Key exports (`nmscliff.__all__`): `batched_nms_keep`, `per_class_nms_keep`
(alias `repair_keep_set`), `float64_greedy_iou_oracle`, `iou_f64`,
`scan_predictions`, `compare_keep_sets`, `torchvision_cpu_implementation`,
`validate_raw_arrays`, `validate_numpy_predictions`, `load_predictions_npz`,
`build_predictions_npz`, `PredictionError`.

## How it works

TorchVision 0.22.1 `torchvision/ops/boxes.py` implements `batched_nms` on CPU
with two branches:

- `boxes.numel() <= 4000` (≤ 1,000 XYXY boxes): `_batched_nms_coordinate_trick`
  adds `idxs * (max_coordinate + 1)` to every coordinate in the boxes' float32
  dtype and runs one `nms` call. At class 79 and max coordinate 8,192 the offset
  is 647,247, where float32 spacing is 0.0625 px; rounding small 2–5 px boxes
  can move IoU across the 0.5 suppression threshold.
- `boxes.numel() > 4000` (≥ 1,001 boxes): `_batched_nms_vanilla` loops over
  classes and runs `nms` separately per class, never adding the offset.

`nmscliff` compares three implementations on every fixture:

1. **Real `torchvision.ops.batched_nms`** on CPU.
2. **Real per-class `torchvision.ops.nms`** on CPU, once per class, with
   coordinates/scores cast to float64 (the repair).
3. **Independent pure-Python float64 greedy IoU oracle** (`nmscliff.oracle`),
   which orders by descending score and suppresses a same-class box when
   `IoU > threshold` (strict, matching TorchVision NMS), with coordinates
   rounded through IEEE-754 binary32 first to mirror float32 tensors.

The gate check (`experiments/check_gate.py`) does not trust TorchVision or the
library oracle for recomputation: it re-implements the float64 greedy oracle in
`nmscliff.evaluate` directly over raw evidence arrays, verifies every recorded
keep list and summary, and fails closed on missing/malformed/tampered/hash-
mismatched/stale evidence. Evidence files are bound by
`reports/evidence-sha256.json` and `reports/gate.json`.

## Reports and deterministic regeneration

Checked-in artifacts:

- `GATE.md` — pre-registered criteria and kill criteria (copied before code).
- `fixtures/nms.json` — deterministic 32 boundary + 32 control fixtures,
  dispatch-cliff spec, random-repair seed/config.
- `reports/fixtures.json` — raw boxes/scores/labels and real batched/per-class/
  oracle keep indices for all 64 fixtures.
- `reports/dispatch_cliff.json` — raw 1,000-box bases, added box, real keep
  indices and verification inputs for 6 cliff witnesses.
- `reports/random_repair.json` — raw 200 seeded random sets and real keep
  indices.
- `reports/findings.md` — deterministic narrative generated from those reports.
- `reports/gate.json` — per-criterion `{id, description, threshold, observed,
  passed}`, kill criteria `{id, description, observed, triggered}`, flags,
  `all_success_passed`, `kill_triggered`, `gate_passed`, `evidence_sha256`.
- `reports/evidence-sha256.json` — SHA-256 manifest of evidence reports.

`make gate` regenerates everything from real pinned runs and verifies
byte-for-byte reproducibility; CI runs `git diff --exit-code -- reports/`.
No timestamps, absolute paths, weights, caches or secrets are committed.

## Prior art and honesty

- TorchVision 0.22.1 [`boxes.py`](https://raw.githubusercontent.com/pytorch/vision/v0.22.1/torchvision/ops/boxes.py)
  contains both `batched_nms` branches and the 4,000-element CPU switch.
- [TorchVision issue #1311](https://github.com/pytorch/vision/issues/1311)
  discusses computational complexity and compares combined suppression with
  per-class processing; the source comment cites the benchmark thresholds.
- [TorchVision `batched_nms` docs](https://docs.pytorch.org/vision/0.22/generated/torchvision.ops.batched_nms.html)
  specify the class-aware contract and valid nonnegative coordinates.
- [OpenCV issue #26269](https://github.com/opencv/opencv/issues/26269) reports
  discrepancies between NMS implementations.

**The underlying TorchVision behavior is known upstream, not a new discovery.**
This project does not claim maintainer confirmation of any bug and does not
claim exhaustive novelty. Its contribution is a bounded, reproducible checker
that turns the behavior into pre-registered fixtures, a 1,000→1,001
irrelevant-box dispatch-cliff witness, and an oracle-verified per-class repair
for existing prediction dumps. Novelty assessment is bounded to the
2026-12-28 search log in `GATE.md`.

### Limitations

- Synthetic 2D XYXY fixtures only; no images, detectors, model weights or GPU.
- Verified only for pinned CPU `torch==2.7.1` / `torchvision==0.22.1`, XYXY
  four-coordinate boxes, float32/float64 inputs and threshold 0.5. Other
  TorchVision versions/devices may have different dispatch thresholds or
  kernels; pass `--threshold` for user dumps but the pre-registered gate uses
  0.5.
- Tied scores, invalid coordinates, degenerate boxes and malformed NPZ arrays
  are rejected, not repaired.
- The repair is verified against the float64 oracle on 64 fixtures and 200
  seeded random sets, not formally proven for all floating-point inputs.
- There is no general delta-debugging minimizer: fixture witnesses are compact
  by construction (3-box boundary fixtures; one added box for the cliff), while
  `scan` reports exact changed detection indices for user NPZ dumps without
  shrinking them.
- Reports record raw 1,000-box cliff arrays, making `dispatch_cliff.json`
  ~1.3 MB; this keeps every gate observation independently recomputable.

## Layout

```
src/nmscliff/       validation, oracle, TorchVision engines, fixtures, evaluate, gate, CLI
fixtures/nms.json   deterministic suite
experiments/        generate_fixtures.py, run_experiments.py, render_findings.py, check_gate.py
reports/            checked-in evidence, manifest, findings, gate.json
tests/              30 offline + 8 live pytest tests (zero skipped)
docs/methodology.md detailed methodology and evidence design
GATE.md             pre-registered success and kill criteria
```

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).
