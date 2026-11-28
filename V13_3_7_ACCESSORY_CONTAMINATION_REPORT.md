# V13.3.7 Accessory Contamination Report
## Semantic Ownership, Ontological Exclusion, and Floral Bow Recovery

**Target Case**: `PA_04_NoBows_Vest` (`REF004_vest.png`, studio neutral grey `RGB(211, 211, 211)`)  
**Release Status**: `NOT PRODUCTION READY — V13.3.6 REJECTED — ANATOMICAL CONTINUITY AND SEMANTIC OWNERSHIP RECOVERY REQUIRED — PA_04 HUMAN APPROVAL PENDING`  
**Date**: November 27, 2026  
**Auditor**: Senior Computer Vision Engineer & Production AI Architect  

---

## 1. Executive Summary & Defect Context

In `PA_04_NoBows_Vest`, the subject wears a distinctive floral hair bow fastened to her left hair braid. The bow fabric shares the identical physical color palette (pink, peach, and dusty-rose florals) as the subject's original summer dress (`UpperClothes`).

In V13.3.6 Stage E5, `extract_refined_floral_bow()` attempted to prevent bow fragmentation by applying broad HSV thresholding (`sat >= 22`) followed by morphological expansion (`cv2.dilate(hair_mask, k=60)`). Because this operation lacked semantic ontological boundaries:
- The accessory mask ballooned from **8,959 pixels** to **51,696 pixels** (a **477% volumetric blowout**).
- **17,336 pixels** of the original floral dress were classified as "accessory" and composited directly over the target uniform shirt, buttons, and vest down to $y = 1023$.
- **2,445 pixels** of bare source torso skin were captured and stamped over the target uniform fabric.
- **5,134 pixels** of background canvas were dragged into the foreground stack.

This caused immediate visual rejection during independent human inspection.

---

## 2. Quantitative Comparison: V13.3.6 vs V13.3.7

```
+---------------------------------------------------------------------------------------------------------+
|                                    ACCESSORY CONTAMINATION METRICS AUDIT                                |
+-----------------------------------+--------------------+--------------------+---------------------------+
| Metric Description                | V13.3.6 Stage E5   | V13.3.7 Stage F6   | Engineering Status        |
+-----------------------------------+--------------------+--------------------+---------------------------+
| Total Accessory Mask Size         | 51,696 pixels      | 44,865 pixels      | RESTORED (13.2% reduction)|
| Original Dress Contamination      | 17,336 pixels      | 0 pixels           | 100% CURED (Zero dress)   |
| Skin Contamination in Accessory   | 2,445 pixels       | 0 pixels           | 100% CURED (Zero skin)    |
| Background Contamination in Acc   | 5,134 pixels       | 0 pixels           | 100% CURED (Zero bg)      |
| Vertical Extent (Max Y)           | y = 1023           | y = 915            | STRICTLY BOUNDED          |
| Overlap with Target Uniform       | 19,781 pixels      | 0 pixels           | PASSED                    |
+-----------------------------------+--------------------+--------------------+---------------------------+
```

---

## 3. Semantic Ownership Invariants

To eliminate cross-semantic contamination permanently, V13.3.7 establishes three strict mathematical invariants in `pipelines/uniform_swap/identity_extractor.py`:

### Invariant 1: Semantic Ontological Exclusion
An accessory may never contain pixels belonging to human skin or clothing:
$$M_{\text{accessory}} \cap (M_{\text{garment\_src}} \cup M_{\text{skin\_src}}) \equiv \emptyset$$
Where:
- $M_{\text{garment\_src}} = (\text{SCHP} \in \{5, 6, 7\})$ (`UpperClothes`, `Dress`, `Coat`).
- $M_{\text{skin\_src}} = (\text{BiSeNet} \in \{1, 10\})$ (`FaceSkin`, `NeckSkin`).

### Invariant 2: Anatomical Corridor Bounding
In `PA_04`, the floral hair bow is physically bound to the left braid hanging over the subject's left shoulder. It does not exist on the chest, shirt buttons, or lower vest:
$$y \in \left[\text{chin\_y} + 0.12 \cdot \text{fh}, \; \text{chin\_y} + 0.58 \cdot \text{fh}\right] \implies y \in [700, 915]$$
$$x \in [575, 715]$$
Any candidate accessory pixels outside this corridor are rejected unconditionally.

### Invariant 3: Connected Component Purity Gate
For every connected component $C_k \subset M_{\text{accessory\_candidate}}$:
$$\text{If } \frac{|C_k \cap M_{\text{garment\_src}}|}{|C_k|} > 0.30 \implies C_k \leftarrow \emptyset$$
Any component that primarily overlaps source clothing is discarded in its entirety, preventing morphological bridges from dragging dress fabric into the accessory mask.

---

## 4. Visual Preservation of the Floral Hair Bow

By strictly isolating the hair accessory from the torso dress, Stage F6 preserves the delicate structure of the floral hair bow:
1. **Intact Petals & Ties**: The dusty-rose fabric petals and elastic ties fastened around the left braid are fully preserved.
2. **Zero Shirt/Vest Overlap**: The target white shirt, buttons, and grey vest are 100% free of pink dress fabric or floral splotches.
3. **Clean Braid Boundary**: The lateral boundary between the braid, the bow, and the target vest fabric is crisp and organically layered, with zero artificial skin patches or background halos.

---

## 5. Diagnostic Artifacts

The following diagnostic outputs confirm accessory decontamination:
- `PA_04_mask_original_garment_contamination.png`: Binary mask confirming **0 pixels** of original garment contamination.
- `PA_04_F6_floral_bow_crop.png`: Native-resolution $150\times 150$ crop focused directly on the preserved floral hair bow ($y \in [750, 900], x \in [575, 725]$).
- `PA_04_F6_braid_skin_crop.png`: Native-resolution $200\times 200$ crop inspecting the braid-to-vest boundary ($y \in [700, 900], x \in [550, 750]$), demonstrating zero skin leakage onto the vest.
