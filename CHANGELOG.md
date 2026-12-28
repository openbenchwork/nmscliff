# Changelog

## v0.1.0 — 2026-12-28

Initial gated MVP release.

### Added

- Pre-registered gate `GATE.md` (S1–S4 success criteria and K1–K3 kill criteria
  copied from batch-15 proposal section 1; harness fail-closed K4 integrity).
- Deterministic fixture suite `fixtures/nms.json`:
  - 32 near-boundary fixtures (widths 2–5 px, displacement near w/3, class 79,
    max coordinate 8,192, threshold 0.5);
  - 32 comfortably separated overlap/separated controls;
  - 6 dispatch-cliff specs at 1,000 → 1,001 boxes (997 disjoint fillers plus
    one unrelated class-0 low-confidence added box);
  - 200 seeded random repair sets (seed 20261228, 2,729 boxes).
- Real pinned TorchVision engines: `torch==2.7.1` CPU + `torchvision==0.22.1`
  CPU (`2.7.1+cpu` / `0.22.1+cpu`), real `batched_nms` and per-class `nms`.
- Independent pure-Python float64 greedy IoU oracle, implemented separately for
  live execution (`nmscliff.oracle`) and evidence evaluation
  (`nmscliff.evaluate`).
- Per-class float64 repair verified against the oracle on 264 prediction sets
  (64 fixtures + 200 random sets) with 0 keep-set mismatches.
- CLI `nmscliff gate --suite fixtures/nms.json`, `nmscliff scan --predictions
  preds.npz`, `nmscliff repair --predictions preds.npz --out repaired.npz`;
  `python -m nmscliff` entry point; NPZ prediction-dump support with strict
  validation and structured errors.
- Checked-in evidence reports (`fixtures.json`, `dispatch_cliff.json`,
  `random_repair.json`, `findings.md`, `evidence-sha256.json`, `gate.json`)
  with deterministic regeneration (`make gate`) and fail-closed tamper check
  (`experiments/check_gate.py --check`).
- 38 tests (30 offline + 8 live) covering oracle math, validation, NPZ I/O,
  fixture determinism, gate freshness/tamper detection, real TorchVision
  disagreements, dispatch cliff survival flips, seeded random repair and CLI.
- Documentation: README, AGENTS.md, docs/methodology.md, reports/findings.md.
- CI workflow with offline, live and gate-freshness jobs on ubuntu-latest.

### Gate result

`gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`.

- S1: `boundary.total=32`, `boundary.disagreements=13` (≥8),
  `controls.total=32`.
- S2: `dispatch_cliff.witnesses=6` (≥4), 6 disappeared, 6 checked.
- S3: `controls.false_positives=0`, `invalid_fixtures=0`.
- S4: `repair.checked=264`, `repair.keep_set_mismatches=0`.

### Notes

- Reproduces known TorchVision 0.22.1 CPU `batched_nms` behavior (class-offset
  float32 rounding and the 4,000-element implementation switch); not a new
  upstream discovery and not maintainer-confirmed.
- Known limitations: synthetic fixtures only, pinned CPU versions, threshold
  0.5, no general delta-debugging minimizer for arbitrary prediction dumps.
