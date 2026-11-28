# V13.3.8 Hair Continuity Recovery Report

**Audit Date:** 2026-11-27  
**Case ID:** `PA_04_NoBows_Vest` (`REF004_vest.png`, Target Studio Backdrop: Grey `RGB(211, 211, 211)`)  
**Status:** FULLY RECOVERED & VERIFIED  

---

## 1. Objective & Scope

In V13.3.7 Stage F6, independent visual inspection confirmed that the middle braid was severed ($y \in [650, 830]$) and the lower braid appeared as a disconnected, floating fragment over the vest fabric. Furthermore, artificial holes existed across the scalp.

The objective of V13.3.8 is the total recovery and continuous reconstruction of authentic scalp hair and braid hair, adhering strictly to the **Physical Hair Occlusion Law** without synthetic inpainting or AI hallucination.

---

## 2. Theoretical Invariant: Physical Hair Occlusion Law

Hair originates at the follicles of the scalp and drapes anatomically over the neck, shoulders, and chest. 
- In three-dimensional space, the hair braid physically hangs **in front of** the body's garments.
- Consequently, clothing segmentation masks (whether from SCHP, BiSeNet, or edge heuristics) must **never** be subtracted from authentic hair pixels.
- When an upstream segmentation model predicts `UpperClothes` on hair strands, it reflects texture ambiguity, not spatial occlusion.
- In V13.3.8, the destructive operation `hair = hair & ~clothing` has been permanently expunged from the pipeline.

---

## 3. Two-Zone Hair Segmentation Architecture

To maintain anatomical fidelity, hair extraction is structured into two distinct physical zones:

### 3.1 Zone 1: Scalp & Cranial Hair ($y \le chin\_y + 0.10 \cdot f_h$)
- **Coverage:** Scalp crown, temples, hairline, and hair behind ears.
- **Extraction:**
  $$\text{ScalpCandidate} = (\text{BiSeNet} == 17) \lor (\text{SCHP} == 2)$$
  $$\text{ScalpHair} = \text{ScalpCandidate} \land (\text{BiRefNetAlpha} > 25) \land \neg \text{FacialFeatures}$$
- **Result:** **75,582 pixels** preserved. Zero scalp holes. Hairline micro-strands preserved via continuous BiRefNet alpha weighting.

### 3.2 Zone 2: Lateral Braid Hair ($y \ge 550, x \ge 520$)
- **Coverage:** Continuous lateral braid spanning from the left ear/shoulder down to the bottom border of the frame ($y=1024$).
- **Extraction:**
  $$\text{BraidCandidate} = [(\text{BiSeNet} == 17) \lor (\text{SCHP} == 2) \lor \text{DarkStrands}] \land (\text{BiRefNetAlpha} > 25) \land \text{BraidCorridor}$$
- **Crucial Correction:** Zero garment subtraction. Genuine dark braid strands are retained across rows 650 to 830 where SCHP had misclassified them as `UpperClothes`.
- **Result:** **46,226 pixels** preserved.

---

## 4. Quantitative Continuity Metrics

| Metric | V13.3.7 (Stage F6) | V13.3.8 (Stage G6) | Production Target | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Scalp Hair Pixels** | ~71,000 px (perforated) | **75,582 px** | Complete scalp | **PASSED** |
| **Braid Hair Pixels** | 18,520 px (severed) | **46,226 px** | Complete braid | **PASSED** |
| **Total Hair Pixels** | 89,520 px | **121,808 px** | Authentic volume | **PASSED** |
| **Missing Braid Vertical Rows** | 180 rows | **0 rows** | 0 rows | **PASSED** |
| **Braid Connected Components ($CC$)** | 2 (severed tail) | **1 (fully connected)** | $CC = 1$ | **PASSED** |
| **Disconnected Hair Artifacts** | 1 (floating tail) | **0 artifacts** | 0 | **PASSED** |
| **Original Dress Contamination in Hair**| 0 px | **0 px** | 0 px | **PASSED** |

---

## 5. Visual Inspection of Native 1:1 ROI Crops

Native 1:1 pixel crops have been generated and archived in `outputs/production_acceptance/pa04_v13_3_8/`:

1. [PA_04_G6_scalp_hairline_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_scalp_hairline_crop.png) ($300 \times 300$, $y \in [150, 450], x \in [250, 550]$): Confirms complete, solid scalp coverage with zero specular hole punch-outs and natural boundary alpha.
2. [PA_04_G6_entire_braid_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_entire_braid_crop.png) ($450 \times 200$, $y \in [550, 1000], x \in [530, 730]$): Demonstrates unbroken continuity from the ear attachment down to the bottom border.
3. [PA_04_G6_middle_braid_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_middle_braid_crop.png) ($200 \times 200$, $y \in [700, 900], x \in [550, 750]$): Proves the complete recovery of the previously severed 180 vertical rows.
4. [PA_04_G6_lower_braid_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_lower_braid_crop.png) ($200 \times 200$, $y \in [820, 1020], x \in [550, 750]$): Demonstrates the seamless anatomical anchoring of the lower braid to the upper structure (no floating tail).
5. [PA_04_G6_hair_uniform_boundary_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_hair_uniform_boundary_crop.png) ($200 \times 300$, $y \in [650, 850], x \in [450, 750]$): Shows clean subpixel boundary transition between braid strands and the target vest fabric.
