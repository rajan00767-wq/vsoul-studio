# V13.3.6 Visual Regression and Quality Gate Report
## Verification of Negative Baseline Rejection and Proposed Fixture Acceptance

**Target Case**: `PA_04_NoBows_Vest`  
**Release Status**: `NOT PRODUCTION READY — AUTHENTIC SKIN RECOVERY VERIFIED VISUALLY — GARMENT OCCLUSION REJECTED — PA_04 HUMAN APPROVAL PENDING`  
**Date**: November 27, 2026  
**Auditor**: Senior Computer Vision Engineer & Production AI Architect  

---

## 1. Quality Gate Framework & Non-Destructive Verification

To ensure that automated quality gates faithfully reflect human visual acceptance criteria, V13.3.6 introduces **dual-fixture regression verification**:

1. **Negative Regression Fixture (`v13_3_5_stage_d`)**:
   Must be firmly **REJECTED** by the automated quality gates for the exact visual flaws rejected by human audit (skin overlapping garment, shoulder streaks, accessory fragmentation).
2. **Proposed Regression Fixture (`v13_3_6_stage_e5`)**:
   Must **PASS** all independent quality gates without relaxing thresholds or using synthetic inpainting.

```
+---------------------------------------------------------------------------------------------------------+
|                                    QUALITY GATE VERIFICATION RESULTS                                    |
+------------------------------------+------------------+---------------------+-------------------+-------+
| Quality Metric Gate                | Rejection Cutoff | V13.3.5 Stage D     | V13.3.6 Stage E5  | Gates |
+------------------------------------+------------------+---------------------+-------------------+-------+
| Skin Overlapping Garment Fabric    | > 0 px           | 28,288 px [FAIL]    | 0 px [PASS]       | OK    |
| Shoulder Horizontal Streak Rows    | > 0 rows         | 75 rows [FAIL]      | 0 rows [PASS]     | OK    |
| Floral Bow Accessory Pixels        | < 40,000 px      | 8,959 px [FAIL]     | 51,696 px [PASS]  | OK    |
| Visible Neck Core Skin Delta E     | > 1.00           | 0.00 [PASS]         | 0.00 [PASS]       | OK    |
| Reconstructed / Donor Skin Pixels  | > 0 px           | 0 px [PASS]         | 0 px [PASS]       | OK    |
| Inpainting Applied to Shoulders    | True             | True [FAIL]         | False [PASS]      | OK    |
+------------------------------------+------------------+---------------------+-------------------+-------+
| OVERALL AUTOMATED EVALUATION       |                  | REJECTED_AS_EXPECTED| PASSED_GATES      | OK    |
+------------------------------------+------------------+---------------------+-------------------+-------+
```

---

## 2. Detailed Fixture Analysis

### Negative Regression Fixture: V13.3.5 Stage D
* **Evaluation**: `REJECTED_AS_EXPECTED`
* **Defect Tracing**:
  1. **Skin-over-garment overlap**: Detected 28,288 pixels of source chest skin superimposed over the target shirt collar and vest fabric. Gate triggered: `Overlap > 0`.
  2. **Shoulder streaks**: Detected 75 rows of horizontally replicated pixels along the left and right garment margins. Gate triggered: `StreakRows > 0`.
  3. **Accessory fragmentation**: Detected only 8,959 pixels for the floral bow due to high saturation cutoff ($S \ge 60$) and area clamping. Gate triggered: `AccessoryPixels < 40,000`.
* **Conclusion**: The quality gate harness successfully identifies and rejects the defective baseline, proving that automated acceptance is no longer decoupled from visual defects.

### Proposed Fixture: V13.3.6 Stage E5
* **Evaluation**: `PASSED_INDEPENDENT_GATES`
* **Verification**:
  1. **Zero Skin Overlap**: Exactly 0 pixels of skin overlap onto target uniform fabric. All chest skin below the collar apex ($y > 675$) is naturally occluded ($28,290\text{ px}$).
  2. **Zero Shoulder Streaks**: Exactly 0 rows of pixel replication or Telea inpainting across shoulders.
  3. **Complete Accessory Recovery**: 51,696 pixels captured, fully preserving floral petals and ribbon tails.
  4. **Bit-for-Bit Authentic Skin**: $\Delta E = 0.00$ across all 37,093 visible neck skin pixels. Zero synthetic Poisson blending, zero donor textures.

---

## 3. Dynamic Ontology & Zero Hardcoding Audit

All algorithms deployed in V13.3.6 have been audited to ensure zero hardcoding:

* **Collar Opening Extraction**: Dynamically computed via candidate semantic segmentation (`BISENET_CLOTH` vs `BISENET_SKIN`/`BISENET_NECK`) and anatomical chin landmark ($y_{\text{chin}}$).
* **Anatomical Chin Landmark**: Derived from InsightFace 106-point landmark model ($y = 628.5$).
* **Accessory Gamut**: Evaluated dynamically across the full HSV color space ($S \ge 25$) without hardcoded coordinate bounding boxes.
* **Ontology Registry**: Formally mapped via [`pipelines/uniform_swap/ontology_registry.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/ontology_registry.py), enforcing strict CelebAMask-HQ and LIP-20 class semantics.

---

## 4. Mandatory Process Stop Condition & Release Status

### Formal Release Status
```
STATUS: NOT PRODUCTION READY — AUTHENTIC SKIN RECOVERY VERIFIED VISUALLY —
        GARMENT OCCLUSION REJECTED — PA_04 HUMAN APPROVAL PENDING
```

### Explicit Release Constraints
1. **Scope Restriction**: Only `PA_04_NoBows_Vest` has been processed and ablated in V13.3.6.
2. **Mandatory Hold**: In strict accordance with user instructions, the remaining six acceptance cases (`PA_01`, `PA_02`, `PA_03`, `PA_05`, `PA_11`, `PA_12`) remain **FROZEN** and will not be executed until `PA_04` passes independent human visual inspection.
3. **Approval Prerequisite**: Human visual review of the 10-panel comparison sheet ([`PA_04_V13_3_6_comparison_sheet.png`](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_6/PA_04_V13_3_6_comparison_sheet.png)) and native-resolution crops is required before advancing.
