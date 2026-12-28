# nmscliff — Pre-registered Gate

Copied verbatim from `/home/moy/workspaces/proposals/batch-15-selected.md`
(section `## 1. nmscliff`) before implementation. Thresholds are frozen and are
not weakened.

## 1. `nmscliff`

**Find detections that disappear when unrelated boxes enter non-maximum suppression.**

### Problem and impact

**AI/ML relevance: direct — object-detection inference correctness.**

Detection engineers commonly apply class-aware non-maximum suppression to thousands of predictions. TorchVision has two implementations of batched NMS. One offsets coordinates according to class identity and runs a combined suppression operation. The other handles classes separately.

Floating-point rounding during those offsets can change IoU decisions. Adding an unrelated, low-confidence detection can also move execution across the implementation threshold.

A successful tool would let serving engineers identify exactly which detections change, reproduce the smallest triggering input and verify a numerically safer postprocessor using their existing prediction dumps.

### Prior art and remaining gap

- [TorchVision 0.22.1 implementation](https://raw.githubusercontent.com/pytorch/vision/v0.22.1/torchvision/ops/boxes.py) switches CPU implementations above 4,000 box tensor elements, corresponding to 1,000 four-coordinate boxes.
- [TorchVision issue #1311](https://github.com/pytorch/vision/issues/1311) investigates computational complexity and compares combined suppression with per-class processing.
- [TorchVision batched_nms contract](https://docs.pytorch.org/vision/0.22/generated/torchvision.ops.batched_nms.html) specifies class-aware suppression and valid nonnegative coordinates.
- [OpenCV issue #26269](https://github.com/opencv/opencv/issues/26269) reports discrepancies between NMS implementations.

**Gap:** I found implementations, performance investigations and individual discrepancies. I did not find a user-facing checker that establishes suppression invariance under unrelated detections, isolates floating-point witnesses and verifies a replacement against the original prediction set.

### Bounded MVP and machine fit

Pin `torch==2.7.1` CPU and `torchvision==0.22.1`, an officially paired release.

Accept NPZ files containing boxes, scores and category IDs. Compare:

1. Real `torchvision.ops.batched_nms`.
2. Real per-class `torchvision.ops.nms`.
3. An independent float64 greedy IoU implementation.

Generate valid boxes with deliberately distinct scores, small widths, high class IDs and an unrelated box establishing a large maximum coordinate.

For example, use widths 2–5 pixels, horizontal displacement near one-third of the width, threshold 0.5, class 79 and maximum coordinate 8,192. A read-only float32 arithmetic check during scouting predicted **13 changed suppression decisions across 32 such cases**. Actual TorchVision execution remains a mandatory gate.

No images, detector or GPU are required. Expected working memory is dominated by PyTorch imports.

### Pre-registered gate

Command: `python -m nmscliff gate --suite fixtures/nms.json`

| Success criterion | Automated evidence |
|---|---|
| Execute all 32 near-boundary fixtures and 32 comfortably separated controls. Find at least eight genuine disagreements between batched and per-class NMS on the boundary fixtures. | `boundary.total == 32`, `boundary.disagreements >= 8`, `controls.total == 32` |
| Demonstrate at least four cases where moving from 1,000 to 1,001 boxes changes an original detection's survival solely through an added unrelated box. | `dispatch_cliff.witnesses >= 4` |
| Produce zero false alarms on controls and zero fixtures with score ties, invalid coordinates or degenerate boxes. | `controls.false_positives == 0`, `invalid_fixtures == 0` |
| Verify the per-class repair against the independent oracle on all 64 fixtures and 200 seeded random prediction sets. | `repair.checked == 264`, `repair.keep_set_mismatches == 0` |

**Kill criteria**

- `boundary.disagreements < 8` or `dispatch_cliff.witnesses < 4`.
- Any witness depends on invalid coordinates, tied scores or a changed original box.
- Any remaining repaired keep-set disagreement.

**Novelty confidence: high.** Invalidate this assessment if an existing public tool already performs irrelevant-box metamorphic testing, returns minimized NMS decision witnesses and verifies a runtime repair on user predictions.

**Search log — 2026-12-28:** `batched_nms precision float32 offset class torchvision incorrect indices`, `batched_nms 4000 boxes results different threshold`, `batched_nms numerical precision class offset audit`. Main results were TorchVision source, issue #1311, OpenCV #26269 and MMCV implementations.

## Post-release distribution (not gate criteria)

After the local gate passes: public repo `openbenchwork/nmscliff` (Apache-2.0),
CI green, tag/release `v0.1.0`. Distribution and adoption are post-release
activities only and are not part of the gate.
