# nmscliff methodology

## 1. Question

Object detectors emit class-labelled boxes and per-box confidence scores; a
class-aware NMS postprocessor keeps the boxes that survive greedy suppression
(`IoU > iou_threshold` for same-class boxes, processed from highest to lowest
score). TorchVision 0.22.1 implements class-aware NMS on CPU in two ways
(`torchvision/ops/boxes.py`):

- `boxes.numel() <= 4000` (≤ 1,000 XYXY boxes): `_batched_nms_coordinate_trick`
  computes `max_coordinate = boxes.max()`, adds
  `offsets = idxs * (max_coordinate + 1)` to every coordinate in the boxes'
  dtype, and calls `nms` once on the shifted boxes.
- `boxes.numel() > 4000` (≥ 1,001 XYXY boxes): `_batched_nms_vanilla` loops over
  each class and calls `nms` on that class's unshifted boxes.

`nmscliff` tests two failure modes that follow directly from this code:

1. **Class-offset rounding:** float32 addition of a large class offset changes
   small box coordinates enough to flip an IoU decision near the threshold.
2. **Dispatch cliff:** adding a single unrelated low-confidence box can move a
   prediction set from 1,000 to 1,001 boxes, switching implementations and
   changing whether an original detection survives, even though the original
   box, score and class never changed and the added box does not overlap any
   original box.

The bounded MVP does not require images, a detector, weights, a GPU or a
network connection.

## 2. Pinned environment

- Python 3.12.13 (`.python-version`), locked with `uv.lock`.
- `torch==2.7.1` resolved from the PyTorch CPU index as `2.7.1+cpu`.
- `torchvision==0.22.1` resolved from the PyTorch CPU index as `0.22.1+cpu`.
- `numpy==2.2.6` (NPZ I/O and deterministic PCG64 random generation).
- `pytest` and `ruff` only as dev extras.
- All NMS runs are CPU-only; `torch.set_num_threads(1)` is set before the suite.
- Reported runtime in `reports/fixtures.json`:
  `{"torch": "2.7.1+cpu", "torchvision": "0.22.1+cpu", "numpy": "2.2.6",
  "python": "3.12.13", "device": "cpu", "batched_nms_cpu_numel_switch": 4000}`.

## 3. Three implementations compared

For every fixture/random set with threshold `0.5`:

1. **Real batched NMS:** `torchvision.ops.batched_nms(boxes, scores, labels,
   0.5)` on CPU float32 tensors. Keep indices are returned in TorchVision's
   descending-score order.
2. **Real per-class repair:** for each distinct class (ascending), call
   `torchvision.ops.nms(boxes[class].to(float64), scores[class].to(float64),
   0.5)`, union the kept original indices, and sort by descending score (ties by
   index). Casting to float64 makes the per-class IoU arithmetic double
   precision and avoids any float32 class offset; this is the numerically safer
   replacement verified in S4. TorchVision's CPU `nms` operator supports float64
   in the pinned release.
3. **Independent float64 greedy IoU oracle:** pure Python, no TorchVision calls.
   Inputs are rounded coordinate-wise and score-wise to IEEE-754 binary32 (the
   values actually stored in the float32 tensors given to TorchVision), then
   boxes are sorted by descending score. Each kept box suppresses every
   remaining same-class box with float64 `IoU > iou_threshold` (strict, matching
   the TorchVision contract). Different classes never suppress each other. The
   oracle returns kept indices in descending-score order.

The oracle is implemented twice on purpose: `src/nmscliff/oracle.py` (used
during live suite execution and the `scan`/`repair` CLI) and independently in
`src/nmscliff/evaluate.py` (used by the gate check over raw checked-in JSON
arrays). On all 64 fixtures the two oracles agree; the live generator asserts
that the recorded fixture oracle outputs equal the evaluator's recomputation.

A "disagreement" is a difference between the **set** of indices kept by
`batched_nms` and the set kept by the per-class repair. Scores are unique in
every fixture and random set, so ordering is deterministic; the gate compares
kept-index sets (and verifies every keep list has unique in-range indices).

## 4. Suite design (`fixtures/nms.json`)

Generated deterministically by `src/nmscliff/fixtures.py` and checked by
`experiments/generate_fixtures.py --check`.

### 4.1 32 near-boundary fixtures

For each width `w ∈ {2, 3, 4, 5}` and variant `k ∈ {0..7}`:

- `x0 = round(100 + 3w + xfrac, 3)` with
  `xfrac ∈ (0.03, 0.11, 0.23, 0.37, 0.51, 0.71, 0.83, 0.97)`.
- `d = round(round(w/3, 3) + offset, 3)` with offsets from `w/3`:
  `(-0.03, 0.0, 0.0, 0.015, 0.0, -0.015, 0.0, 0.03)`.
- Box A (score 0.9, class 79): `[x0, 100, x0+w, 100+w]`.
- Box B (score 0.8, class 79): `[x0+d, 100, x0+d+w, 100+w]`.
- Unrelated box (score 0.05, class 1): `[8184, 0, 8192, 8]`, which sets
  `max_coordinate = 8192` without sharing the target class.
- Threshold 0.5. For equal-size boxes shifted horizontally by `d`, true
  `IoU = (w-d)/(w+d)`; `d ≈ w/3` puts IoU at or within ~0.03 of 0.5. At class
  79 and `max_coordinate = 8192`, the additive offset is
  `79 * 8193 = 647,247`, where float32 spacing is 0.0625 px, so rounding of the
  four x-coordinates shifts the computed overlap across the threshold.

With the labels `[79, 79, 1]`, every fixture has three distinct scores, valid
nonnegative nondegenerate boxes and a unique maximum coordinate of 8,192.
Actual execution of the pinned release yields **13 disagreements across the 32
boundary fixtures** (widths 2/3/4/5: 4/2/3/4). In 7 cases batched NMS kept the
low-score box that per-class/oracle suppressed; in 6 cases batched NMS
suppressed the low-score box that per-class/oracle kept.

### 4.2 32 comfortably separated controls

For each width `w ∈ {2,3,4,5}` and `kind ∈ {overlap, separated}` with four
`xfrac` values `(0.03, 0.23, 0.51, 0.83)`:

- Same construction at `x0 = round(150 + 3w + xfrac, 3)`, `y = 120`.
- `overlap`: `d = round(0.10 * w, 3)` → true IoU ≈ 0.818, clearly suppressed.
- `separated`: `d = round(0.75 * w, 3)` → true IoU ≈ 0.1429, clearly kept.
- Same scores `[0.9, 0.8, 0.05]`, labels `[79, 79, 1]`, max coordinate 8,192.

A control false alarm is any control where real batched NMS and real per-class
NMS keep different index sets. Actual execution gives **0/32** false alarms;
controls are also checked for validity in S3.

### 4.3 Six dispatch-cliff witnesses

Six disagreeing boundary fixtures are selected as sources:
`boundary-w2-k0`, `boundary-w3-k0`, `boundary-w3-k5`, `boundary-w4-k6`,
`boundary-w5-k0`, `boundary-w5-k5`. Each witness builds:

- **Base (1,000 boxes):** the 3 source boxes (target pair + max-coordinate box)
  followed by 997 disjoint 2×2 filler boxes on an 8 px grid starting at
  `(300, 300)` in 50 columns, classes `2 + (i mod 77)` (2..78), scores
  `round(0.5 + i * 0.0001, 4)` (0.5000..0.5996), all valid and unique.
  `4 * 1000 = 4000` elements, so TorchVision 0.22.1 takes the coordinate-trick
  branch.
- **Augmented (1,001 boxes):** base plus one added class-0 box
  `[2, 2, 4, 4]` with score 0.001. Class 0 does not appear in the base;
  the box does not intersect any original box (zero intersection area with all
  1,000 boxes) and its score is below every original score. `4 * 1001 = 4004`
  elements, so TorchVision takes the vanilla per-class branch.

Witness verification in `evaluate.py` requires all of:

1. Counts are exactly 1,000 base → 1,001 augmented; augmented raw inputs equal
   base + added box, verified by a SHA-256 digest over the canonical
   augmented inputs; `base_impl == "coordinate_trick"` and
   `augmented_impl == "vanilla"` under the 4,000-element rule.
2. Base and augmented arrays pass validation (no score ties, invalid
   coordinates or degenerate boxes).
3. The witness's first 3 boxes/scores/labels match its source boundary fixture
   exactly, and the target index (1) box/score/label are unchanged.
4. The added box is valid, its class is absent from the base, its score is
   lower than all base scores and not tied, and it has zero intersection area
   with every original box.
5. Target survival flips between real batched NMS on base and real batched NMS
   on augmented.
6. In the oracle and in per-class NMS, restricting the augmented keep set to
   original indices equals the base keep set, so the added box does not change
   any original detection's oracle/per-class survival; base per-class equals
   base oracle; augmented per-class equals augmented oracle; real batched NMS
   on the augmented set equals per-class NMS (the vanilla branch).
7. Every recorded keep list is valid; recorded oracle outputs equal the
   evaluator's recomputed oracle.

All six selected witnesses pass every check and all six show the low-score
original detection disappearing (kept by batched NMS at 1,000 boxes, suppressed
at 1,001 boxes).

### 4.4 200 seeded random repair sets

`make_random_sets` uses `numpy.random.default_rng(20261228)` (PCG64):

- 200 sets; box count `n` uniform integer in 4..24.
- `x1, y1 ~ U(0, 8092)`, width/height `~ U(1, 100)`, XYXY rounded to 3
  decimals; coordinates stay nonnegative, nondegenerate and ≤ 8,192.
- Scores are a random permutation of `round(linspace(0.01, 0.99, n), 4)` (all
  distinct); labels are uniform integers in 0..79.
- The suite executes real batched NMS, real per-class repair and oracle on all
  200 sets (2,729 boxes total). No labels/scores/coordinates are filtered based
  on observed NMS outcomes; the seed and generation code are checked in.

S4 repair checked count is `64 fixtures + 200 random sets = 264`, with
`keep_set_mismatches = 0` required.

## 5. Gate decision and fail-closed integrity

`reports/gate.json` schema (`nmscliff.gate/v1`):

- `criteria`: S1–S4, each `{id, description, threshold, observed, passed}`,
  using the exact thresholds from `GATE.md`.
- `kill_criteria`: K1–K3 from `GATE.md`, each
  `{id, description, observed, triggered}`, plus **K4**, a harness-added
  fail-closed integrity criterion (not a proposal criterion and never used to
  weaken K1–K3): missing/malformed/hash-mismatched/summary-inconsistent
  evidence triggers K4 and makes `gate_passed=false`.
- `all_success_passed`, `kill_triggered`, `gate_passed` (`all_success_passed
  and not kill_triggered`).
- `flags`, `gate_source`, `evidence_sha256` (added by `check_gate.py`).

`experiments/check_gate.py`:

1. Loads `reports/fixtures.json`, `reports/dispatch_cliff.json`,
   `reports/random_repair.json` and verifies `reports/evidence-sha256.json`
   against all four evidence files including `reports/findings.md`.
2. Recomputes every oracle keep set from raw arrays in `evaluate.py` (binary32
   rounding + Python float64 IoU), checks recorded oracle outputs and keep-list
   validity, recomputes summaries, and compares stored summaries.
3. Computes S1–S4, K1–K4 and flags from the recomputed values; nothing is
   hard-coded from expected outcomes.
4. Writes `reports/gate.json`; `--check` verifies the checked-in
   `reports/gate.json` equals a fresh render and `gate_passed=true`.

`python -m nmscliff gate --suite fixtures/nms.json` executes the same suite
live with real TorchVision and evaluates it with the same `evaluate_evidence`
function, so the CLI gate and checked-in gate agree (verified in live tests and
CI). The CLI prints gate JSON to stdout and does not overwrite checked-in
reports unless `--report` is given.

## 6. Reproducibility and CI

- `experiments/generate_fixtures.py --check` proves `fixtures/nms.json` matches
  deterministic generation.
- `make gate` runs `generate --check`, `run_experiments.py`,
  `render_findings.py`, `check_gate.py`, and `check_gate.py --check`.
- Reports are strict JSON (`allow_nan=False`), path-free (no `/home`, `/tmp`,
  `/workspaces`), timestamp-free and byte-for-byte reproducible across runs.
- CI (`.github/workflows/ci.yml`, `ubuntu-latest`) has three jobs:
  - `offline`: locked CPU sync, `ruff check .`, `pytest -q -m "not live"`,
    `uv build`.
  - `live`: locked CPU sync, `pytest -q -m live` (real `batched_nms` / `nms`,
    dispatch cliff, 50 seeded random sets, CLI gate/scan/repair).
  - `gate`: locked CPU sync, `check_gate.py --check`, `make gate`, and
    `git diff --exit-code -- reports/` to prove deterministic regeneration.
- All tests are offline at runtime; the `live` marker means "exercises real
  TorchVision NMS operators", not "uses the network".

## 7. Bounded scope (what was and was not run)

Run: pinned CPU TorchVision `batched_nms` and `nms` over 64 deterministic
fixtures, 6 × (1,000 + 1,001)-box cliff scenarios with repeated per-class/oracle
runs, and 200 seeded random sets; plus 38 pytest tests (30 offline + 8 live);
CI runs on ubuntu-latest.

Not run: GPU NMS, other TorchVision/PyTorch versions, other thresholds,
images/detectors/model weights, tied-score inputs, NPZ prediction dumps from
external datasets, or general witness minimization on arbitrary dumps.

## 8. Prior art

- TorchVision v0.22.1 `torchvision/ops/boxes.py` (both `batched_nms` branches
  and the 4,000 CPU element switch).
- TorchVision issue #1311 (complexity benchmark comparing combined suppression
  with per-class processing; cited by the source comment).
- TorchVision `batched_nms` contract docs (class-aware suppression, valid
  nonnegative boxes in `(x1, y1, x2, y2)` format).
- OpenCV issue #26269 (reported discrepancies between NMS implementations).

The behavior is known upstream; this project's bounded contribution is the
pre-registered locally verified fixture suite, dispatch-cliff witness
verification, and oracle-checked per-class repair on NPZ prediction dumps.
The novelty statement is bounded to the 2026-12-28 search log in `GATE.md`;
no maintainer confirmation or exhaustive prior-art claim is made.
