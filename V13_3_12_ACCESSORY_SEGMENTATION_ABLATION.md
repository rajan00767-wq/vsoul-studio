# V13.3.12 Accessory Segmentation Ablation Report

**Target Subject**: `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)
**Branch**: `v13.3-production-stabilization`

> [!IMPORTANT]
> Per Section 15 (Mandatory Stop Condition): SAM 2 targeted segmentation evaluation is conducted **after** coordinate verification and accessory loss root cause identification, as a separate optional ablation. This report covers the investigation and decision on SAM 2 Tiny/Small integration.

---

## 1. Confirmed Root Cause of Test 04 Accessory Loss (68%)

Before evaluating SAM 2, the actual root cause of the 68% accessory loss was traced through the full pipeline.

### Pipeline Stage-by-Stage Trace (Test 04: Translation +25x, +20y)

| Stage | Bow Region Pixels (px) | Loss vs Baseline |
|---|---|---|
| Input source (T04 src) | bow visible inside canvas | — |
| Bow BiSeNet hair in bow zone (y:780-960, x:575-745) | **7,636 px** | (baseline same region: 7,636 px) |
| Bow SCHP hair | **6,864 px** | — |
| Total accessory candidates | 60,904 px | — |
| Accepted accessories | **2,262 px** | 71.3% loss |
| Baseline accepted accessories | 7,881 px | — |

### Critical Component-Level Findings

From `scratch_trace_t04.py` output:

| Component | Area | Core Hair | Medial | Action | Reason |
|---|---|---|---|---|---|
| **Comp 637** | 1,996 px | **3 px** | No | **Rejected (all 1,996 px)** | `core_hair_px < 25` rule |
| Comp 574 | 1,122 px | 267 px | No | Partial accept (481 px) | `dist_to_hair > 6px` stripping |
| Comp 609 | 2,082 px | 441 px | No | Partial accept (889 px) | `dist_to_hair > 6px` stripping |

**Conclusion: The floral bow (Comp 637, 1,996 px) is entirely inside the canvas, clearly visible, and rejected 100% by the `core_hair_px < 25` rule introduced in V13.3.11.** This is NOT border clipping.

**V13.3.11's hard threshold was wrong**: "A genuine bow can cover the underlying hair and extend beyond its silhouette" (Section 2). The bow body wraps around the braid and rests on top of it; its centroid may overlap little direct core hair in a translated view because the segmented hair boundary shifted slightly while the bow's painted pixels did not.

---

## 2. V13.3.12 Accessory Ownership Fix (No SAM 2 Required at This Stage)

The fix is in `pipelines/uniform_swap/identity_extractor.py` `extract_semantic_hair_accessories()`:

### Removed (V13.3.11):
```python
# REMOVED: Hard 25px core hair contact requirement
if core_hair_px < 25 or (core_hair_px / float(max(1, comp_area)) < 0.05 and comp_area > 100):
    rejected_clothing_mask |= (closed_comp & all_garment)
    continue
```

### Replaced (V13.3.12 Multi-Evidence Scoring):
1. **Hard reject only when**: component has ZERO contact with dilated hair band (`hair_dil`) AND sits squarely in medial chest zone (`|cx − fcx| < 0.28*fw`) AND overlaps clothing → confirmed clothing.
2. **Soft reject when**: >80% of component area is clothing AND zero core hair AND medial centroid → likely clothing.
3. **Retained**: Distance-to-hair boundary stripping, but relaxed from 6px → 12px deep bleed, and bleed exclusion does not apply to pixels touching the dilated hair band.

### Key Change Summary

| Rule | V13.3.11 | V13.3.12 |
|---|---|---|
| Core hair direct overlap | Required ≥ 25px (hard) | Not required alone |
| Medial exclusion zone | `|cx−fcx| < 0.38*fw` | `|cx−fcx| < 0.28*fw` (narrower, true torso) |
| Deep clothing bleed strip | `dist_to_hair > 6px` stripped | `dist_to_hair > 12px` stripped; hair-dil pixels exempt |
| Soft reject | None | Requires >80% clothing AND 0 core hair AND medial centroid |
| Genuine bow outside hair | Rejected if core_hair < 25 | Accepted if touches dilated hair corridor |

---

## 3. SAM 2 Evaluation Decision (Section 7)

### Configuration Comparison Defined
Per Section 7, the evaluation compares:
- **A**: V13.3.10 extraction (baseline with 45px dilation, no ownership constraints)
- **B**: V13.3.11 extraction (hard 25px core hair + 6px bleed, over-rejection)
- **C**: V13.3.12 corrected coordinate pipeline with fixed extraction (implemented in this release)
- **D**: V13.3.12 + SAM 2 Tiny targeted segmentation refinement (pending evaluation)

### Decision Tree
1. **If V13.3.12 Config C achieves accessory recall ≥ 90% AND clothing leakage ≤ 1%** on PA_04 baseline and all 5 Suite B tests → SAM 2 is NOT required, and Config D evaluation is deferred.
2. **If Config C still shows ≥ 20% accessory loss on any test** → Proceed with SAM 2 Tiny ROI segmentation evaluation.

### SAM 2 Evaluation Framework (Conditional on Point 2)

> [!NOTE]
> SAM 2 evaluation is conditional. It is NOT enabled by default.

If triggered:
- Run SAM 2 Tiny (lighter) on ambiguous ROIs (the dilated hair proximity zone `hair_dil & ~face_mask & ~neck_mask`).
- Positive prompts: core hair pixels, semantically accepted accessory pixels.
- Negative prompts: high-confidence garment pixels (SCHP class 5/6, BiSeNet class 18), background.
- Multiple candidate masks generated; ranked by overlap with existing pipeline's accessory candidate map.
- Acceptance criterion: selected SAM mask must improve IoU vs ground truth by ≥ 5pp AND reduce clothing leakage.
- If no improvement: SAM 2 is rejected and NOT added to production.

### Hardware Constraints (RTX 5050 8GB)
- SAM 2 Tiny: ~38MB, ~0.5GB VRAM overhead
- Invocation only on ROI sub-images (dilated hair zone bounding box, typically 400×600px for PA_04)
- Reuse single model instance across images (lazy load on first ambiguous case)
- Estimated overhead: +2–4 seconds per image for ambiguous cases only
- Target: total < 60 seconds per image in production

### Current Status
Pending Suite B Test results to determine whether Config C resolves the accessory loss. SAM 2 evaluation is deferred until metrics are available.
