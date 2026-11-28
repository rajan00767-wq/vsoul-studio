# V13.3.8 Ablation Study & Visual Progression Report

**Audit Date:** 2026-11-27  
**Case ID:** `PA_04_NoBows_Vest`  
**Reference Garment:** `REF004_vest.png` (Studio Neutral Grey Backdrop `RGB(211, 211, 211)`)  
**Pipeline Run:** Stages G0 through G6  

---

## 1. Controlled Ablation Architecture (Stages G0 – G6)

To ensure scientific rigor, avoid layer leakage, and preserve frozen baselines, V13.3.8 executes seven distinct, native-resolution stages.

```mermaid
flowchart TD
    G0["Stage G0: Frozen F3 Baseline (Skin + Garment)"] --> G5["Stage G5: F3 + Hair/Bow Asset Composite"]
    G1["Stage G1: Raw Multimodal Semantic Maps"] --> G2["Stage G2: Complete Hair (Scalp + Braid)"]
    G1 --> G3["Stage G3: Genuine Floral Bow (Anchored)"]
    G2 --> G4["Stage G4: Joint Hair-Accessory Asset"]
    G3 --> G4
    G4 --> G5
    G5 --> G6["Stage G6: Final Validated Composite"]
```

### Stage G0: Frozen V13.3.7 Stage F3 Baseline
- **Artifact:** `PA_04_ablation_G0_f3_baseline.png`
- **Verification:** Bit-exact SHA-256 validation against the accepted V13.3.7 skin-and-garment baseline:
  `SHA-256: a7e6aab43c2ce5365913b4a2226a083f781b75a42efc7c68ba96599c5388361b`
- **Content:** Continuous authentic head-neck anatomy ($CC=1$, chin gap = 0, neckline hole = 0) perfectly composited with registered target vest uniform.

### Stage G1: Raw Multimodal Semantic Maps
- **Artifacts:**
  - `PA_04_ablation_G1_raw_semantics.png`
  - `PA_04_raw_bisenet_semantic_map.png`
  - `PA_04_raw_schp_semantic_map.png`
  - `PA_04_raw_birefnet_alpha.png`
- **Content:** Direct visualization of all model predictions without processing. Confirms SCHP LIP-20 class 5 misclassification over the braid and bow.

### Stage G2: Complete Scalp & Braid Extraction (Zero Garment Subtraction)
- **Artifact:** `PA_04_ablation_G2_complete_hair.png`
- **Content:** Complete cranial hair (75,582 px) and continuous braid (46,226 px) totaling 121,808 px. Zero garment subtraction ensures rows 650–830 are 100% populated.

### Stage G3: Genuine Floral Bow Extraction (Braid-Anchored)
- **Artifact:** `PA_04_ablation_G3_genuine_bow.png`
- **Content:** Isolated 3,780 px genuine floral bow. Zero dress leakage. Zero scalp highlights.

### Stage G4: Joint Hair-Accessory Asset
- **Artifact:** `PA_04_ablation_G4_joint_hair_acc.png`
- **Content:** Combined 4-channel RGBA foreground asset on a transparent canvas. Hair and bow merge seamlessly with $CC = 1$.

### Stage G5: F3 Composite with Complete Hair & Accessory Integration
- **Artifact:** `PA_04_ablation_G5_f3_hair_acc.png`
- **Content:** Straight alpha blend of Stage G4 over the frozen Stage G0 baseline. Hair drapes in front of uniform; genuine bow sits naturally on the braid over the vest.

### Stage G6: Final Validated Composite
- **Artifact:** `PA_04_ablation_G6_final_composite.png` (and `PA_04_final_composite.png`)
- **Verification:** `protected_core_diff_pixels = 0`. Exactly 0 pixels of the frozen F3 core outside hair/bow were modified.

---

## 2. Master 12-Panel Comparison Sheet Breakdown

The master comparison sheet [PA_04_V13_3_8_comparison_sheet.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_V13_3_8_comparison_sheet.png) ($2400 \times 1024$) presents the definitive progression:

| Panel | Description | Key Characteristic / Verdict |
| :---: | :--- | :--- |
| **1** | **Source Portrait** | Original `PA_04` subject with long lateral braid and floral bow |
| **2** | **Raw Qwen Garment** | Unregistered buttoned vest uniform (`REF004_vest.png`) |
| **3** | **V13.3.4 (Rejected)** | Destructive Poisson blending, synthetic dark neck, vertical seam |
| **4** | **V13.3.5 D (Rejected)** | Source skin overlapping target shirt fabric by 28,288 px; 75 shoulder streaks |
| **5** | **V13.3.6 E5 (Rejected)** | 2,674 px horizontal chin gap, 311 px lower hole, 17,336 px dress leak |
| **6** | **V13.3.7 F6 (Rejected)** | Anatomical continuity accepted, but missing bow, severed braid, pink scalp |
| **7** | **Stage G0 (Baseline)** | Frozen F3 baseline: continuous neck, clean collar, zero shoulder streaks |
| **8** | **Stage G1 (Semantics)** | Raw BiSeNet 19-class semantic segmentation map |
| **9** | **Stage G2 (Complete Hair)**| Unbroken scalp and lateral braid (0 garment subtraction) |
| **10** | **Stage G3 (Genuine Bow)** | Braid-anchored 3,780 px floral bow (0 torso dress contamination) |
| **11** | **Stage G6 (Final Composite)**| Complete anatomical continuity, unbroken braid, genuine bow on vest |
| **12** | **Provenance Ledger** | 6-class ground truth ledger: 0 scalp errors, 0 dress leaks |

---

## 3. Native 1:1 ROI Crop Directory

All native crops are archived in `outputs/production_acceptance/pa04_v13_3_8/`:
- [PA_04_G6_scalp_hairline_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_scalp_hairline_crop.png) ($300 \times 300$)
- [PA_04_G6_entire_braid_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_entire_braid_crop.png) ($450 \times 200$)
- [PA_04_original_floral_bow_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_original_floral_bow_crop.png) ($150 \times 150$)
- [PA_04_G6_recovered_floral_bow_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_recovered_floral_bow_crop.png) ($150 \times 150$)
- [PA_04_G6_middle_braid_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_middle_braid_crop.png) ($200 \times 200$)
- [PA_04_G6_lower_braid_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_lower_braid_crop.png) ($200 \times 200$)
- [PA_04_G6_hair_uniform_boundary_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_hair_uniform_boundary_crop.png) ($200 \times 300$)
