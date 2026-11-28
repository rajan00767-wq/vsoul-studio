# V13.3.9 Hair-Accessory Ownership & Semantic Ambiguity Report

**Audit Date:** 2026-11-27  
**Scope:** Resolution of Hair vs. Accessory Ownership Ambiguity, Model Limitations, and Asset Preservation  
**Target Case:** `PA_04_NoBows_Vest`  

---

## 1. The Stage G2 vs. Stage G3 Ownership Anomaly

In V13.3.8, visual inspection of the ablation progression revealed an unexpected phenomenon:
- **Stage G2 (`PA_04_ablation_G2_complete_hair.png`):** Intended to extract hair only, yet visually contained the bulk of the floral bow petals and knot.
- **Stage G3 (`PA_04_ablation_G3_genuine_bow.png`):** Intended to extract the floral bow, yet contained only peripheral petal fragments and tie margins.

This report investigates the mathematical and architectural origin of this division and formalizes the policy for joint asset preservation.

---

## 2. Root Cause: Model Ontology Limitations on Fabric Accessories

### 2.1 The Absence of an "Accessory Fabric" Semantic Class
Neither BiSeNet (CelebAMask-HQ 19 classes) nor SCHP (LIP-20 classes) possesses a class for hair bows, scrunchies, or ribbons.
- BiSeNet provides: Class 9 (`earring`), Class 15 (`necklace`), Class 18 (`hat`).
- SCHP provides: Class 1 (`hat`), Class 3 (`glove`), Class 4 (`sunglasses`).

When a subject wears a fabric bow directly woven into a hair braid:
1. **BiSeNet Class 17 (`Hair`) Prediction:** BiSeNet operates on bilateral spatial context. Because the floral bow in `PA_04` is embedded in the braid, BiSeNet classified the upper petals and center knot directly as **Class 17 (`Hair`)**.
2. **SCHP Class 5 (`UpperClothes`) Prediction:** SCHP operates on garment texture. Because the floral bow is made of calico dress fabric, SCHP classified the bow as **Class 5 (`UpperClothes`)**.

### 2.2 Trace of Mask Ownership Through Ablation Stages

```mermaid
flowchart TD
    Src["Source Portrait (PA_04)"] --> B17["BiSeNet Class 17 (Hair)"]
    Src --> S5["SCHP Class 5 (UpperClothes)"]
    
    B17 --> G2_Hair["Stage G2: raw_hair_candidates<br/>(Absorbed upper bow petals & knot as 'Hair')"]
    G2_Hair --> G2_Vis["Stage G2 Composite:<br/>Visually displays braid + inner bow"]
    
    S5 --> BowCorridor["Braid Spatial Corridor (is_lateral & cy > chin_y)"]
    BowCorridor --> G3_Raw["Stage G3: Genuine Bow Candidate"]
    G2_Hair --> G3_Sub["G3 applied: bow & ~complete_hair_mask"]
    G3_Sub --> G3_Frag["Stage G3 Composite:<br/>Contains only outer petals not predicted as Hair"]
    
    G2_Hair --> G4_Joint["Stage G4 Joint Asset: complete_hair | genuine_bow"]
    G3_Frag --> G4_Joint
    G4_Joint --> G6_Final["Stage G6 Final Composite:<br/>100% Complete Visual Hair & Bow Asset"]
```

1. **Stage G2 Execution:**  
   `raw_hair_candidates = (BiSeNet == 17) | (SCHP == 2)`. Because BiSeNet predicted Class 17 over the central body of the floral bow, those pixels entered `complete_hair_mask`. Thus, Stage G2 visually showed both the braid and the inner bow.
2. **Stage G3 Execution:**  
   `genuine_floral_bow &= ~complete_hair_mask`. Stage G3 subtracted `complete_hair_mask`. Consequently, every pixel of the bow that BiSeNet had called `Hair` was subtracted out, leaving only the outer petals as Stage G3.
3. **Stage G4 & G6 Execution:**  
   `joint_asset = complete_hair_mask | genuine_floral_bow`. The union restored all pixels of both the braid and the bow into a single, cohesive, 100% complete photographic asset ($CC = 1$).

---

## 3. Four-Tier Ownership Classification

To resolve ownership ambiguity without artificial mask destruction:

| Ownership Class | Physical Meaning | Extraction & Processing Strategy |
| :--- | :--- | :--- |
| **Tier 1: Hair-Only Pixels** | Scalp hair and interior dark braid strands away from accessories. | Segmented via BiSeNet 17 / SCHP 2, preserved with BiRefNet alpha matte. |
| **Tier 2: Genuine Accessory-Only** | Peripheral petals, ribbons, and clips distinguishable from dark hair. | Segmented via chromatic/texture contrast in lateral braid corridor. |
| **Tier 3: Joint Visible Asset** | The combined physical structure of hair + accessory draping over clothing. | Formed by boolean union $\text{Hair} \lor \text{Accessory}$; composited as an atomic layer. |
| **Tier 4: Uncertain Boundary Pixels** | Micro-boundary pixels where hair strands interlace with fabric fibers. | Handled via continuous alpha feathering; never aggressively thresholded. |

---

## 4. Policy Statement on Accessory Manipulation

> [!IMPORTANT]
> **Accessory Removal & Replacement Policy:**  
> Existing segmentation models cannot reliably unmix hair strands from interlaced fabric accessories without synthetic hallucination. Therefore, **accessory removal and accessory replacement are NOT supported** in this release. The pipeline supports **authentic accessory preservation** as part of the student's authentic identity. Any claim of independent accessory editing must be marked as **NOT VALIDATED**.
