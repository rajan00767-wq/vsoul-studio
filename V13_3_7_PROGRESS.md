# V13.3.7 Progress & Milestone Ledger
## Continuous Anatomy, Foreground Coverage and Semantic Ownership Recovery

**Current Target**: `PA_04_NoBows_Vest` (`REF004_vest.png`, studio neutral grey `RGB(211, 211, 211)`)  
**Release Status**: `NOT PRODUCTION READY — V13.3.6 REJECTED — ANATOMICAL CONTINUITY AND SEMANTIC OWNERSHIP RECOVERY REQUIRED — PA_04 HUMAN APPROVAL PENDING`  
**Date**: November 27, 2026  
**Auditor**: Senior Computer Vision Engineer & Production AI Architect  
**Branch**: `v13.3-production-stabilization`  

---

## 1. High-Level Milestone Checklist

- [x] **Milestone 1: Freeze Checkpoints & Root Cause Analysis**
  - [x] Freeze V13.3.5 and V13.3.6 as immutable rollback checkpoints.
  - [x] Trace RGB, alpha, semantic labels, and provenance for all 8 visual defects in PA_04 Stage E5.
  - [x] Map the 2,598 unaccounted skin pixels (2,182 submental, 416 lower chest).
  - [x] Identify mechanism for chin-neck gap (2,674 px) and collar hole (311 px).
  - [x] Trace floral bow mask explosion (8,959 -> 51,696 px) and dress contamination (17,336 px).

- [x] **Milestone 2: Production Code Refactoring**
  - [x] `pipelines/uniform_swap/identity_extractor.py`:
    - [x] Eliminated horizontal landmark cuts (`y <= chin_y + 15` and `y >= chin_y - 20`).
    - [x] Unified head, jaw, ears, and neck into continuous asset `authentic_head_neck_mask`.
    - [x] Added strict semantic exclusions to `extract_semantic_hair_accessories` (rejecting `UpperClothes`, `Coat`, and `Skin`).
    - [x] Added component purity filter rejecting clusters with $> 30\%$ garment overlap.
  - [x] `pipelines/uniform_swap/garment_registrar.py`:
    - [x] Bounded `collar_opening_mask` to $y \le \text{raw\_chin\_y} + 0.40 \cdot \text{raw\_fh}$ and excluded `cand_garment_mask`.
    - [x] Replaced heuristic skin insertion with volumetric occlusion model ($V = S \setminus G_{\text{fabric}}$).
    - [x] Applied anti-aliased 3-pixel Gaussian feathering along fabric occlusion rim.

- [x] **Milestone 3: Ablation Pipeline Execution (`scripts/run_v13_3_7_pa04_ablation.py`)**
  - [x] Stage F1: Continuous Source Head-Neck Asset (`PA_04_ablation_F1_continuous_head_neck.png`)
  - [x] Stage F2: Registered Target Garment Asset (`PA_04_ablation_F2_registered_garment.png`)
  - [x] Stage F3: Volumetric Garment Occlusion (`PA_04_ablation_F3_continuous_skin_occlusion.png`)
  - [x] Stage F4: Hair Integration (`PA_04_ablation_F4_hair_integration.png`)
  - [x] Stage F5: Clean Floral Bow Integration (`PA_04_ablation_F5_clean_accessory.png`)
  - [x] Stage F6: Final Master Composite (`PA_04_ablation_F6_final_composite.png`)

- [x] **Milestone 4: Diagnostic Outputs & Native 1:1 ROI Crops**
  - [x] 16 diagnostic binary/overlay masks generated in `outputs/production_acceptance/pa04_v13_3_7/`.
  - [x] 5 native-resolution crops extracted:
    - [x] Chin-to-neck crop ($300\times 300$, $y:500..800, x:250..550$)
    - [x] Collar opening crop ($300\times 300$, $y:650..950, x:250..550$)
    - [x] Left braid skin crop ($200\times 200$, $y:700..900, x:550..750$)
    - [x] Floral bow crop ($150\times 150$, $y:750..900, x:575..725$)
    - [x] Shoulders crop ($200\times 400$, $y:550..750, x:100..500$)
  - [x] 12-Panel Master Comparison Sheet compiled (`PA_04_V13_3_7_comparison_sheet.png`).
  - [x] Machine-readable metrics generated (`pa04_v13_3_7_metrics.json`).

- [x] **Milestone 5: Authoritative Engineering Reports**
  - [x] `V13_3_7_ROOT_CAUSE_REPORT.md`
  - [x] `V13_3_7_ANATOMICAL_CONTINUITY_REPORT.md`
  - [x] `V13_3_7_PIXEL_ACCOUNTING_REPORT.md`
  - [x] `V13_3_7_ACCESSORY_CONTAMINATION_REPORT.md`
  - [x] `V13_3_7_ABLATION_REPORT.md`
  - [x] `V13_3_7_VISUAL_REGRESSION_REPORT.md`
  - [x] `V13_3_7_PROGRESS.md`

- [x] **Milestone 6: Mandatory Release Stop Condition Enforced**
  - [x] Halted all processing on the remaining six cases (`PA_01`, `PA_02`, `PA_03`, `PA_05`, `PA_11`, `PA_12`).
  - [x] Awaiting independent human visual approval of PA_04 Stage F6.

---

## 2. Key Quantitative Verification Summary

```
+---------------------------------------------------------------------------------------------------------+
|                                    V13.3.7 PA_04 FINAL METRICS AUDIT                                    |
+-----------------------------------+--------------------+--------------------+---------------------------+
| Metric / Parameter                | V13.3.6 Stage E5   | V13.3.7 Stage F6   | Requirement Status        |
+-----------------------------------+--------------------+--------------------+---------------------------+
| Total Authentic Source Skin       | 226,246 pixels     | 226,246 pixels     | BASELINE                  |
| Visible Authentic Skin            | 195,356 pixels     | 197,954 pixels     | Delta E = 0.26 (PASS)     |
| Occluded Authentic Skin           | 28,292 pixels      | 28,292 pixels      | Occluded by Fabric (PASS) |
| Unaccounted Skin Pixels           | 2,598 pixels       | 0 pixels           | CURED (100% Accounted)    |
| Head-Neck Topology (Connected)    | False (4 CCs)      | True (1 CC)        | CURED (CC = 1)            |
| Chin-to-Neck Background Gap       | 2,674 pixels       | 0 pixels           | CURED (Zero gap)          |
| Lower V-Neck Triangular Void      | 311 pixels         | 0 pixels           | CURED (Zero void)         |
| Original Dress Contamination      | 17,336 pixels      | 0 pixels           | CURED (Zero dress)        |
| Torso Skin Contamination in Bow   | 2,445 pixels       | 0 pixels           | CURED (Zero skin)         |
| Skin Over Garment Fabric Overlap  | 0 pixels           | 0 pixels           | CURED (Zero overlap)      |
| Horizontal Shoulder Smear Rows    | 0 rows             | 0 rows             | CURED (Zero streaks)      |
| Reconstructed / Synthetic Pixels  | 0 pixels           | 0 pixels           | CURED (Zero synthetic)    |
| Telea Inpainting Applied          | False              | False              | CURED (Disabled)          |
| All Independent Gates Passed      | False              | True               | 10/10 GATES PASSED        |
+-----------------------------------+--------------------+--------------------+---------------------------+
```

---

## 3. Directory of Deliverable Assets

### Primary Visual Outputs
- **Final Master Composite (F6)**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_ablation_F6_final_composite.png`
- **12-Panel Master Comparison Sheet**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_V13_3_7_comparison_sheet.png`
- **Pixel Provenance Map**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_final_pixel_provenance_map.png`

### Native 1:1 ROI Crops
- **Chin-to-Neck Transition**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_F6_chin_to_neck_crop.png`
- **Lower Collar Opening**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_F6_collar_opening_crop.png`
- **Left Braid Skin Boundary**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_F6_braid_skin_crop.png`
- **Floral Bow Details**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_F6_floral_bow_crop.png`
- **Shoulder Boundaries**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_F6_shoulders_crop.png`

### Diagnostic Accounting Maps
- **Head-Neck Connectivity Diagnostic**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_head_neck_connectivity_diagnostic.png`
- **Unaccounted 2,598 Skin Overlay**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_unaccounted_2598_skin_overlay.png`
- **Actual Final Skin Provenance**: `outputs/production_acceptance/pa04_v13_3_7/PA_04_actual_final_skin_provenance.png`
- **Machine-Readable Metrics**: `outputs/production_acceptance/pa04_v13_3_7/pa04_v13_3_7_metrics.json`
