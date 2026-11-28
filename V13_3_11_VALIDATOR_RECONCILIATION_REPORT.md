# V13.3.11 Validator Reconciliation & Gate Audit Report

**Authoritative Source**: [outputs/production_acceptance/pa04_v13_3_11/metrics.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/metrics.json)  
**Comparison Sheet**: [outputs/production_acceptance/pa04_v13_3_11/master_comparison_sheet.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/master_comparison_sheet.png)  
**Target Case**: `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)

---

## 1. Complete Mandatory Gate Audit Matrix

Every measured value and verdict in this table is extracted directly from the authoritative [metrics.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_11/metrics.json):

### Suite B (End-to-End Extraction Robustness)

| Mandatory Quality Gate | Test 01 (Baseline) | Test 02 (Mirror) | Test 03 (Scale 600x768) | Test 04 (Translation) | Test 05 (Crop Shift) | Gate Threshold | Defect Classification |
|---|---|---|---|---|---|---|---|
| **Biometric Similarity (ArcFace)** | **0.9908** (PASS) | **0.9898** (PASS) | **0.9927** (PASS) | **0.9940** (PASS) | **0.9958** (PASS) | $\ge 0.820$ | Valid Biometric Identity |
| **Landmark RMSE** | **0.0008** (PASS) | **0.0025** (PASS) | **0.0009** (PASS) | **0.0012** (PASS) | **0.0015** (PASS) | $\le 0.040$ | Valid Face Alignment |
| **Neck-Collar Grey Gap** | **0 px** (PASS) | **0 px** (PASS) | **0 px** (PASS) | **1 px** (PASS) | **0 px** (PASS) | $\le 30\text{px}$ | Valid Anatomical Seam |
| **Severed Braid** | **0 px** (PASS) | **0 px** (PASS) | **0 px** (PASS) | **52 px** (FAIL) | **0 px** (PASS) | $\le 15\text{px}$ | Real Defect on Test 04 |
| **Accessory Area Loss** | **0.0%** (PASS) | **24.1%** (FAIL) | **-7.1%** (PASS) | **68.0%** (FAIL) | **-48.2%** (PASS) | $\le 20.0\%$ | Real Defect on Test 02, 04 |
| **Bottom Border Stretching** | **0 cols** (PASS) | **0 cols** (PASS) | **0 cols** (PASS) | **0 cols** (PASS) | **151 cols** (FAIL) | $\le 25\text{cols}$ | Real Defect on Test 05 |
| **Collar Registration** | **0.834** (FAIL) | **0.826** (FAIL) | **0.833** (FAIL) | **0.792** (FAIL) | **0.807** (FAIL) | $\le 0.60\text{imb}$ | **Validator False Positive** |
| **Rectangular Garment Boundary** | **FAIL** | **PASS** | **PASS** | **PASS** | **PASS** | $\le 0\text{px}$ | Border Sensitivity on T01 |
| **Overall Machine Verdict** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | All Pass | Reconciled below |

---

## 2. Distinction: Photographic Defects vs. Validator False Positives

### A. Suspected & Proven Validator False Positives

1. **`collar_registration_failure` (Imbalance ~0.834 > 0.60)**:
   - **Mechanism**: Evaluates CIELAB color symmetry between left and right collar attachments.
   - **Root Cause**: PA_04 has a thick lateral hair braid hanging down the right shoulder. Over 15,000 pixels of the right collar are physically hidden beneath the braid. Left visible collar is 13,063 px; right visible collar is 1,181 px.
   - **Reconciliation**: Underlying landmark registration passed with RMSE $0.0008 \le 0.040$, throat length passed with $0.468 \le 0.55$, and shoulders are symmetric. The reported failure is a **VALIDATOR FALSE POSITIVE** resulting from hairstyle-induced collar occlusion.

2. **Severed Braid (107px Gap in V13.3.10)**:
   - **Mechanism in V13.3.10**: Sorted all connected hair components across both left and right sides by top $Y$ coordinate and computed differences between adjacent elements.
   - **Root Cause**: Compared a lateral wispy strand ending at $y=892$ with a hem strand starting at $y=999$, computing $999 - 892 = 107\text{px}$, while the main braid covered all rows $492..1024$ without missing a single row.
   - **Reconciliation in V13.3.11**: Replaced flawed component sorting with continuous lateral corridor row coverage. Measured gap dropped to **`0px`** on Tests 01, 02, 03, and 05, completely eliminating the 107px false positive.

---

### B. Confirmed Real Photographic Defects

1. **Test 04 Translation: Severed Braid (52px Gap) & Accessory Loss (68.0%)**:
   - **Actual Finding**: When the portrait was shifted $(+25x, +20y)$, the lateral braid was clipped against the right frame boundary, causing the lower braid to disconnect from the upper section with an actual 52px gap.
   - **Accessory Area**: Dropped from 7,881 px to 2,522 px (68.0% loss).
   - **Human Agreement**: Matches independent human review rejection: *"Genuine floral bow almost completely missing; upper and lower braid disconnected."*

2. **Test 02 Horizontal Mirroring: Accessory Area Loss (24.1%)**:
   - **Actual Finding**: Accessory area dropped from 7,881 px to 5,980 px (24.1% loss $> 20.0\%$).
   - **Human Agreement**: Matches human review rejection: *"Floral bow partially destroyed; bow geometry inconsistent with baseline."*

3. **Test 05 Crop Shift: Bottom Border Stretching (151 Columns)**:
   - **Actual Finding**: Shifting the portrait framing 30px upwards left the bottom rows filled with replicated hem pixels, resulting in 151 zero-gradient columns.
   - **Human Agreement**: Matches human review rejection: *"Vertical pixel stretching at bottom border."*

---

## 3. Engineering Reconciliation Summary

| Metric / Check | V13.3.10 Status | V13.3.11 Status | Resolution Summary |
|---|---|---|---|
| **Collar Registration Failure** | Failed 10/10 tests | Failed 10/10 tests | Traced to lateral braid occlusion (left=13k, right=1.1k px). Confirmed validator false positive. |
| **Severed Braid (Baseline)** | Failed (107px gap) | **PASSED (0px gap)** | Replaced adjacent component sorting with continuous row coverage. |
| **Severed Braid (Translation)** | Reported PASS | **FAILED (52px gap)** | True defect accurately flagged by validator. |
| **Neck-Collar Grey Gap** | Failed 2/10 tests | **PASSED 10/10 tests** | Chin-to-collar anatomical corridor stabilized. |
| **Accessory Area Loss (Mirror)** | Reported PASS | **FAILED (24.1%)** | Accurately flagged to reflect asymmetric bow clipping. |
| **Accessory Area Loss (Trans)** | Failed (34.5%) | **FAILED (68.0%)** | Accurately captures translation boundary severance. |
