# AGENTS.md — nmscliff

## Project

Find object-detection NMS decisions that change under TorchVision 0.22.1
`batched_nms` class-offset float32 rounding or its 1,000→1,001-box CPU dispatch
threshold, and verify a per-class repair against an independent float64 greedy
IoU oracle. Public repo `openbenchwork/nmscliff` (Apache-2.0), Python 3.12,
pinned CPU `torch==2.7.1` (`2.7.1+cpu`), `torchvision==0.22.1` (`0.22.1+cpu`),
`numpy==2.2.6`. CPU-only, offline at runtime.

## Rules

- Work only in this repo. No model weights, GPU, paid APIs, secrets, services
  or network calls at package runtime. PyTorch/TorchVision must resolve from
  the pinned PyTorch CPU index in `pyproject.toml`/`uv.lock`.
- Pre-registered gate is `GATE.md` (copied verbatim from
  `proposals/batch-15-selected.md` section `1. nmscliff` before
  implementation). Never weaken S1–S4 or kills K1–K3. K4 is the harness-added
  fail-closed evidence-integrity enforcement (not a proposal criterion).
- Evidence must come from real TorchVision calls in `experiments/`. Do not mock
  or replace `torchvision.ops.batched_nms` / `torchvision.ops.nms`.
  `experiments/check_gate.py` recomputes every observed value from raw per-row
  inputs/outputs with an independent pure-Python float64 oracle
  (`nmscliff.evaluate`), verifies the SHA-256 manifest and summaries, and fails
  closed on missing/malformed/tampered/stale evidence.
- Keep reports path-free and deterministic (strict JSON, `allow_nan=False`, no
  timestamps/runtime randomness/absolute paths). Fixtures regenerate
  byte-for-byte (`experiments/generate_fixtures.py --check`); CI runs
  `make gate` and `git diff --exit-code -- reports/`.
- Fixtures must remain valid (distinct scores, finite nonnegative coordinates
  with `x1 < x2`, `y1 < y2`, valid labels): no score ties, invalid coordinates
  or degenerate boxes. Do not filter random sets by observed NMS outcomes.
- Per-class repair must use real `torchvision.ops.nms` independently per class
  (float64-cast coordinates/scores, merged sorted by descending score) and must
  be checked against the independent oracle on all 64 fixtures + 200 seeded
  random sets (264 checks, 0 keep-set mismatches).

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q                      # 38 tests (30 offline + 8 live), zero skipped
uv run pytest -q -m "not live"        # offline tests
uv run pytest -q -m live              # real TorchVision NMS tests
uv run python experiments/generate_fixtures.py --check
uv run python experiments/check_gate.py --check
uv run python -m nmscliff gate --suite fixtures/nms.json
make gate                             # regenerate fixtures/reports + verify freshness
uv build
```

## Snapshot (checked-in reports, torch 2.7.1+cpu, torchvision 0.22.1+cpu)

- S1: 32 boundary fixtures → 13 discrete disagreements (≥8; widths 2/3/4/5:
  4/2/3/4; 7 batched-kept-extra, 6 batched-suppressed-kept); 32 controls.
- S2: 6/6 verified dispatch-cliff witnesses (1,000→1,001 boxes; all 6 disappear
  after one unrelated class-0 box `[2,2,4,4]` score 0.001 is added); 0 failures.
- S3: 32/32 controls → 0 false positives; 64 fixtures → 0 invalid
  (0 score ties, 0 invalid coordinates, 0 degenerate boxes).
- S4: 264/264 per-class repair checks match oracle (64 fixtures + 200 seeded
  random sets, 2,729 random boxes); 0 keep-set mismatches, 0 oracle-record
  mismatches.
- K1–K3 clear; K4 integrity issues empty; `gate_passed=true`.

Known upstream behavior (TorchVision 0.22.1 `boxes.py`, issue #1311, OpenCV
#26269), not a new discovery and not maintainer-confirmed. Limitations:
synthetic fixtures only; pinned CPU versions and threshold 0.5; no general
minimizer for arbitrary prediction dumps; repair verified on the suite +
seeded random sets, not formally proven for all floats.

## Layout

- `src/nmscliff/` — validation, oracle, real TorchVision engines, fixture
  generation, pure-Python evidence evaluator (`evaluate.py`), live gate
  (`gate.py`), CLI.
- `fixtures/nms.json` — deterministic 32 boundary + 32 controls + cliff spec +
  repair seed/config.
- `experiments/` — `generate_fixtures.py`, `run_experiments.py`,
  `render_findings.py`, `check_gate.py`.
- `reports/` — `fixtures.json`, `dispatch_cliff.json`, `random_repair.json`,
  `findings.md`, `evidence-sha256.json`, `gate.json`.
- `tests/` — offline tests and `live`-marked real TorchVision tests.
- `docs/methodology.md`, `README.md`, `CHANGELOG.md`, `GATE.md`.
