# V13.3.13 — Progress

> **Status 2026-11-28.** Checkpoints `b6b62bf` and `e3d88e3` preserved.
> Machine result: **7/10** on the corrected suite (was 9/10 on the suite that
> counted padding as valid source).
> Human visual verdict: **NOT ISSUED** — stop condition not reached.

---

## 1. Headline results

| Finding | Evidence |
|---|---|
| **Canonical segmentation disproved** — all tested configs worse than current | [CANONICAL_SEGMENTATION](file:///C:/AI/vsoul-studio/V13_3_13_CANONICAL_SEGMENTATION_REPORT.md) |
| **Accessory discovery redesigned** — IoU 0.7622 → **0.9950**, leakage 10,612 → **653 px** | [ACCESSORY_DISCOVERY](file:///C:/AI/vsoul-studio/V13_3_13_ACCESSORY_DISCOVERY_REPORT.md) |
| **Seam threshold justification is false** — 45→95 lost real detection | [SEAM_VALIDATOR](file:///C:/AI/vsoul-studio/V13_3_13_SEAM_VALIDATOR_REPORT.md) |
| **Collar now actually measured**, occlusion-aware, 7/7 fixtures | [COLLAR_VALIDATOR](file:///C:/AI/vsoul-studio/V13_3_13_COLLAR_VALIDATOR_REPORT.md) |
| **Crop-shift padding was counted as valid source**; fixing it exposed 2 real defects | [COORDINATE_RECONCILIATION](file:///C:/AI/vsoul-studio/V13_3_13_COORDINATE_RECONCILIATION_REPORT.md) |
| Consumer overhead **1.219 s = 0.33%** of runtime, 0 models, 0 diffusion passes | [RUNTIME_OVERHEAD](file:///C:/AI/vsoul-studio/V13_3_13_RUNTIME_OVERHEAD_REPORT.md) |
| 300 DPI metadata fixed and verified on real runs | [DPI_METADATA](file:///C:/AI/vsoul-studio/V13_3_13_DPI_METADATA_REPORT.md) |

**No production path behaviour was changed** except the two accepted
corrections: 300 DPI metadata, and the crop-shift valid-domain mask. Every new
module is opt-in and wired into nothing.

---

## 2. Task status

| § | Task | Status |
|---|---|---|
| 1 | Correct the scientific conclusion | ✅ Distinction documented: tested configs failed, not all possible approaches |
| 2 | Recompute attribution, correct classes | ✅ Numbers moved: 95.7%→**95.1%**, SCHP 0.9268→**0.9502**, BiSeNet 0.9081→**0.9302** |
| 3 | Redesign candidate discovery, 6 stages | ✅ Implemented; hair overlap is evidence, not prerequisite |
| 4 | Independent candidate evidence | ✅ 3 independent detectors; no colour/vibrancy assumption |
| 5 | Robustness perturbation fixtures | ✅ 15 deterministic perturbations; worst-case recall **0.8178** |
| 6 | Compare configs A/B/C/D | ✅ All four measured; stage contributions isolated |
| 7 | Ownership / contamination fixtures | ✅ 6 positive + 6 negative; **1 open:** `neg_checked_shirt` 653 px |
| 8 | SAM 2 / TTA fallback | ⬜ **Not needed** — §8's precondition was not met |
| 9 | Acceptance measurements | ✅ Thresholds unchanged; segmentation vs composite reported separately |
| 10 | Neck alpha correction | ⏳ **Not done** |
| 10 | Collar geometry validation + 7 fixtures | ✅ Done |
| 10 | Seam negative fixtures | ✅ Done — justification disproved |
| 10 | Coordinate reconciliation + crop-shift domain | ✅ Done |
| 10 | Annotation overlay exports | ◐ Discovery/attribution overlays exported; provisional annotation overlays not |
| 10 | Production provenance export | ⏳ **Not done** |
| 11 | Performance constraints | ✅ All met; `vsoul-perf` untouched at `26e4535` |
| 12 | Mandatory deliverables | ◐ 7 of 8 reports written; neck alpha outstanding |
| 13 | Stop condition | ⏳ Not reached |

---

## 3. Machine results — corrected suite

| Suite | Test | Verdict | Notes |
|---|---|---|---|
| A | T01 baseline | PASS | |
| A | T02 mirror | PASS | |
| A | T03 scale 600×768 | PASS | |
| A | T04 translation | PASS | synthetic masks — cannot reveal detector instability |
| A | T05 crop shift | **FAIL** | `floating_torso`, `bottom_foreground_gap` — newly exposed |
| B | T01 baseline | PASS | |
| B | T02 mirror | PASS | |
| B | T03 scale 600×768 | PASS | |
| B | T04 translation | **FAIL** | accessory loss 34.5% — the original defect |
| B | T05 crop shift | **FAIL** | `floating_torso`, `bottom_foreground_gap` — newly exposed |

**7/10.** The drop from 9/10 is the removal of a false pass: the old suite let
the compositor synthesise a torso into padded rows it declared valid source.

Per §9, reported separately:

- **Segmentation consistency**: SCHP 0.9502, BiSeNet 0.9302 under translation.
  The **0.98 target remains unmet and is not withdrawn.**
- **Consumer robustness**: worst-case accessory recall **0.8178** across 15
  perturbations, vs 0.5447 for the production path under a mere 25×20 shift.

---

## 4. Decisions needed from you

Three gate changes are measured and ready but each alters production behaviour
for all cases including the six frozen ones, so none was made unilaterally:

1. **Seam detector** — add a periodicity cue. Patterns repeat (stripes: 40
   qualifying rows), seams do not (every genuine positive: 2). That separates
   all 8 fixtures with no threshold tuning, and would let the gradient threshold
   return to ~45–75, recovering the partial discontinuity currently missed.
2. **Crop-shift gates** — should `floating_torso` / `bottom_foreground_gap` be
   domain-aware, as the collar validator now is? I lean yes: a gate should not
   fail the pipeline for faithfully reporting absent data.
3. **Wire in the new modules** — accessory discovery and collar validation are
   measured and opt-in. Wiring them is mechanical; re-validating the 10 tests
   against real renders is the work.

---

## 5. Remaining V13.3.13 work

- **§10 neck alpha correction** — not started. The existing
  `V13_3_12_NECK_ALPHA_REPORT.md` documents a proposal, not validated quality.
- **§10 production provenance export** — commit hashes, working-tree diff, model
  checksums, output hashes.
- **§12** native-resolution neck/collar/braid/accessory crops and provisional
  annotation overlays.

---

## 6. Files added this phase

| File | Purpose |
|---|---|
| `pipelines/uniform_swap/accessory_discovery.py` | 6-stage discovery (opt-in) |
| `pipelines/uniform_swap/collar_validator.py` | occlusion-aware collar geometry (opt-in) |
| `pipelines/uniform_swap/mask_perturbation.py` | §5 perturbation fixtures |
| `pipelines/uniform_swap/canonical_frame.py` | disproved experiment, kept as evidence (opt-in) |
| `tests/fixtures_accessory.py` | 6 positive + 6 negative accessory fixtures |
| `tests/fixtures_seam.py` | 5 negative + 3 positive seam fixtures |
| `tests/test_accessory_fixtures.py`, `test_collar_validator.py`, `test_seam_fixtures.py`, `test_canonical_frame.py`, `test_deliverable_dpi.py`, `test_identity_extractor_ordering.py` | 47 tests, no model loading |
| `scripts/run_v13_3_13_*.py`, `audit_v13_3_13_evidence.py`, `benchmark_v13_3_13_overhead.py` | measurement harnesses |

Full test suite: **57F/14E, identical to the pre-takeover baseline** `a6f9fc2`.
All 47 new tests pass.

---

## 7. Checkpoints

| Commit | Meaning |
|---|---|
| `b6b62bf` | Pre-takeover Gemini-era state, preserved |
| `9c1fe8e` | V13.3.12 `closed_comp` fix + independent root cause |
| `344c21e` | V13.3.12 runtime/VRAM + orchestrator verification |
| `361da2f` | 300 DPI metadata correction |
| `e3d88e3` | canonical frame module (preserved per instruction) |
| `d3ea9aa` | canonical segmentation disproved |
| `3230022` | attribution recomputed + evidence availability audit |
| `2ad0b5c` | staged accessory discovery |
| `b29e9f0` | seam validator fixtures + disproof |
| `ebcb11b` | occlusion-aware collar validation |
| `7781d7f` | crop-shift valid-domain fix + coordinate reconciliation |

## PA_04 targeted hair correction checkpoint

Configuration H now has an opt-in ownership experiment with controlled A–D
captures, evaluated against the accepted PA_04 labels. See
[V13_3_13_ANNOTATION_ALIGNMENT_REPORT.md](V13_3_13_ANNOTATION_ALIGNMENT_REPORT.md),
[V13_3_13_HAIR_LAYER_OWNERSHIP_REPORT.md](V13_3_13_HAIR_LAYER_OWNERSHIP_REPORT.md)
and [V13_3_13_HAIR_REFINEMENT_ABLATION_REPORT.md](V13_3_13_HAIR_REFINEMENT_ABLATION_REPORT.md).
Arm D reduces measured dress and wedge contamination while regressing
rendered bow coverage. Its receipt and photographic evidence are packaged
in V13_3_13_HAIR_CORRECTION_EVIDENCE.zip for independent review.
