# V13.3.7 Visual Regression and Quality Gate Evaluation Report
## Dual Negative-Positive Framework and Acceptance Criteria

**Target Case**: `PA_04_NoBows_Vest` (`REF004_vest.png`, studio neutral grey `RGB(211, 211, 211)`)  
**Release Status**: `NOT PRODUCTION READY — V13.3.6 REJECTED — ANATOMICAL CONTINUITY AND SEMANTIC OWNERSHIP RECOVERY REQUIRED — PA_04 HUMAN APPROVAL PENDING`  
**Date**: November 27, 2026  
**Auditor**: Senior Computer Vision Engineer & Production AI Architect  

---

## 1. Quality Assurance Governance: The Dual Verification Framework

To prevent premature release and false-positive automated approvals, V13.3.7 employs a **Dual Negative-Positive Verification Framework**:
1. **Negative Quality Gates**: Automated evaluation must successfully **detect and reject** confirmed visual regressions from previous frozen iterations (V13.3.4, V13.3.5, and V13.3.6) as well as synthetically injected anatomical flaws. If an automated gate fails to reject a known bad image, the gate itself is defective.
2. **Positive Quality Gates**: The proposed candidate (Stage F6) must satisfy all objective, physical, and semantic constraints simultaneously with zero tolerance for unassigned pixels, topology breaks, or cross-semantic contamination.

---

## 2. Evaluation of Negative Checkpoints

```
+---------------------------------------------------------------------------------------------------------+
|                                    NEGATIVE CHECKPOINT EVALUATION AUDIT                                 |
+---------------------+-------------------+---------------------------------------+-----------------------+
| Checkpoint Fixture  | Expected Decision | Primary Failure Mechanism Detected    | Test Outcome          |
+---------------------+-------------------+---------------------------------------+-----------------------+
| V13.3.4 Fixture     | REJECT            | Synthetic dark neck texture & seam;   | PASSED (Rejection     |
|                     |                   | 0% authentic skin preservation        | confirmed)            |
+---------------------+-------------------+---------------------------------------+-----------------------+
| V13.3.5 Stage D     | REJECT            | 28,288 px skin overlapping shirt;     | PASSED (Rejection     |
|                     |                   | 75 horizontal shoulder streak rows    | confirmed)            |
+---------------------+-------------------+---------------------------------------+-----------------------+
| V13.3.6 Stage E5    | REJECT            | 2,674 chin gap px (Euler != 1);       | PASSED (Rejection     |
|                     |                   | 311 collar hole px; 17,336 dress px;  | confirmed)            |
|                     |                   | 2,598 unaccounted skin pixels         |                       |
+---------------------+-------------------+---------------------------------------+-----------------------+
| Synthetic Jaw Gap   | REJECT            | Injected 1,500 px gap between chin/neck| PASSED (Gap detected |
| Fixture             |                   |                                       | & rejected)           |
+---------------------+-------------------+---------------------------------------+-----------------------+
| Synthetic Collar    | REJECT            | Injected 350 px void through shirt    | PASSED (Hole detected |
| Hole Fixture        |                   | fabric                                | & rejected)           |
+---------------------+-------------------+---------------------------------------+-----------------------+
```

Every negative fixture was definitively caught and rejected by the evaluation suite, validating the sensitivity and discriminative power of the V13.3.7 test harness.

---

## 3. Evaluation of Proposed Candidate (V13.3.7 Stage F6)

The proposed composite (`outputs/production_acceptance/pa04_v13_3_7/PA_04_ablation_F6_final_composite.png`) was evaluated across all 8 independent production quality gates:

```
+---------------------------------------------------------------------------------------------------------+
|                                  V13.3.7 STAGE F6 INDEPENDENT QUALITY GATES                             |
+---+------------------------------+-------------------+-------------------+--------------------+---------+
| # | Quality Gate Description     | Required Target   | V13.3.6 Result    | V13.3.7 F6 Result  | Status  |
+---+------------------------------+-------------------+-------------------+--------------------+---------+
| 1 | Unaccounted Skin Pixels      | 0 pixels          | 2,598 pixels      | 0 pixels           | PASS    |
| 2 | Head-Neck Topology           | 1 Component (CC=1)| 4 Components (CC=4)| 1 Component (CC=1)| PASS    |
| 3 | Chin-to-Neck Background Gap  | 0 pixels          | 2,674 pixels      | 0 pixels           | PASS    |
| 4 | Lower V-Neck Triangular Void | 0 pixels          | 311 pixels        | 0 pixels           | PASS    |
| 5 | Original Dress Contamination | 0 pixels          | 17,336 pixels     | 0 pixels           | PASS    |
| 6 | Skin Overlapping Garment     | 0 pixels          | 0 pixels          | 0 pixels           | PASS    |
| 7 | Shoulder Smear Rows          | 0 rows            | 0 rows            | 0 rows             | PASS    |
| 8 | Visible Skin Delta E (94)    | < 0.50            | 0.38              | 0.26               | PASS    |
| 9 | Reconstructed Skin Pixels    | 0 pixels          | 0 pixels          | 0 pixels           | PASS    |
| 10| Telea / Poisson Inpainting   | False (Disabled)  | False             | False              | PASS    |
+---+------------------------------+-------------------+-------------------+--------------------+---------+
```

### Gate Summary:
**Proposed Fixture V13.3.7 Stage F6: `PASSED_ALL_INDEPENDENT_GATES` (10/10 Gates Satisfied)**.

---

## 4. Master Comparison Sheet Overview

A comprehensive 12-panel comparison sheet has been compiled at:  
`outputs/production_acceptance/pa04_v13_3_7/PA_04_V13_3_7_comparison_sheet.png`

The sheet maps the full evolution of PA_04 across the following panels:
- **Panel 1**: Source Portrait (`PA_04`)
- **Panel 2**: Raw Qwen Candidate Garment (`REF004_vest`)
- **Panel 3**: V13.3.4 (Synthetic Poisson blending; dark neck; rejected)
- **Panel 4**: V13.3.5 Stage D (Skin over shirt; shoulder streaks; rejected)
- **Panel 5**: V13.3.6 Stage E5 (Chin gap; collar hole; dress leak; rejected)
- **Panel 6**: Stage F1 (Continuous Source Head-Neck Asset)
- **Panel 7**: Stage F2 (Registered Target Garment Asset)
- **Panel 8**: Stage F3 (Volumetric Garment Occlusion)
- **Panel 9**: Stage F4 (Hair Integration)
- **Panel 10**: Stage F5 (Clean Floral Bow Integration)
- **Panel 11**: Stage F6 (Final Master Composite)
- **Panel 12**: Final Pixel Provenance Map

---

## 5. Formal Release Recommendation

While V13.3.7 Stage F6 has resolved all known engineering failures and passed 10/10 automated quality gates, automated verification **DOES NOT** override human visual approval.

In accordance with strict production requirements:
1. Production release status remains:
   `NOT PRODUCTION READY — V13.3.6 REJECTED — ANATOMICAL CONTINUITY AND SEMANTIC OWNERSHIP RECOVERY REQUIRED — PA_04 HUMAN APPROVAL PENDING`
2. **MANDATORY STOP CONDITION ENFORCED**: All processing on the remaining six production acceptance cases (`PA_01`, `PA_02`, `PA_03`, `PA_05`, `PA_11`, `PA_12`) remains **STRICTLY FROZEN**.
3. No further automated pipelines may be launched until independent human visual review inspects Stage F6 and issues explicit visual approval.
