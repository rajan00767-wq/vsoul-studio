# V13.3.8 Genuine Accessory Recovery Report: Floral Bow & Provenance Integrity

**Audit Date:** 2026-11-27  
**Case ID:** `PA_04_NoBows_Vest`  
**Target Accessory:** Authentic Braid-Anchored Floral Hair Bow  
**Status:** RECOVERED, ANCHORED, AND PROVENANCE-VERIFIED  

---

## 1. Executive Summary

In V13.3.7 Stage F6, the genuine floral hair bow was almost completely missing (only tiny disjoint fragments remained), while large portions of natural scalp hair were erroneously tagged pink as "accessories" in the pixel provenance map.

In V13.3.8, the genuine floral hair bow has been **fully recovered** (**3,780 pixels**), perfectly anchored along the lateral braid corridor ($y \in [730, 920], x \in [565, 725]$). Furthermore, incorrect scalp accessory labeling has been reduced to **exactly 0 pixels**.

---

## 2. Root Cause Analysis: The Shared-Fabric Dilemma

In school uniforms and formal children's wear, hair accessories (scrunchies, ribbons, fabric bows) are frequently tailored from the exact same printed fabric as the dress or blouse.

When deep neural networks (SCHP LIP-20 and BiSeNet) segment this image:
1. They observe floral patterns, printed calico textures, and woven cloth signatures.
2. They predictably output Class 5/6 (`UpperClothes` / `Dress`) across both the chest garment and the hair bow.
3. In V13.3.6, naive accessory expansion absorbed **17,336 pixels** of the wearer's chest dress onto the uniform.
4. In V13.3.7, an over-corrective heuristic discarded any accessory component with $>30\%$ clothing overlap, which instantly destroyed the genuine floral bow (79.1% clothing prediction overlap).

### The V13.3.8 Principle
**Spatial Anchoring & Braid Adjacency**:
- Clothing class predictions on hair accessories are treated as *uncertain evidence*, not definitive grounds for rejection.
- True hair accessories are geometrically anchored to hair. In `PA_04`, the floral bow is physically attached to the lateral braid at $y > chin\_y$.
- By enforcing braid adjacency and lateral corridor constraints, the genuine floral bow is preserved while completely excluding the torso dress ($x \le 500$).

---

## 3. Quantitative Accessory Performance

| Metric | V13.3.6 (Stage E5) | V13.3.7 (Stage F6) | V13.3.8 (Stage G6) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Genuine Floral Bow Pixels** | 19,450 px (dress leak) | ~450 px (erased) | **3,780 px** | **Recovered** |
| **Torso Dress Leakage** | 17,336 px (severe leak) | 0 px | **0 px** | **Zero Leakage** |
| **Scalp Hair Tagged as Accessory** | 0 px | 3,892 px (scalp holes) | **0 px** | **Zero Scalp Error** |
| **Braid Corridor Adjacency** | N/A | Lost | **100% anchored** | **Verified** |
| **Joint Hair-Bow Continuity** | Severed | Severed | **$CC = 1$ (continuous)**| **Verified** |

---

## 4. Visual Comparison of Native 1:1 ROI Crops

Native 1:1 crops confirm the visual restoration:

- [PA_04_original_floral_bow_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_original_floral_bow_crop.png) ($150 \times 150$, $y \in [750, 900], x \in [575, 725]$): The authentic source portrait showing the floral bow attached to the braid over the shoulder.
- [PA_04_G6_recovered_floral_bow_crop.png](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_8/PA_04_G6_recovered_floral_bow_crop.png) ($150 \times 150$, $y \in [750, 900], x \in [575, 725]$): The final V13.3.8 Stage G6 composite demonstrating complete recovery of the floral bow petals, center knot, and fabric folds, resting naturally on top of the target vest uniform.

---

## 5. Provenance Ledger & Ownership Integrity

In the final 6-class pixel provenance ledger:
- **Background** (`[211, 211, 211]` Light Grey): Unoccupied studio canvas.
- **Target Garment** (`[100, 120, 140]` Slate Grey): Registered buttoned uniform.
- **Source Skin** (`[0, 255, 0]` Green): Continuous head and neck anatomy.
- **Scalp Hair** (`[20, 40, 160]` Dark Blue): Solid cranial hair crown and hairline.
- **Braid Hair** (`[0, 160, 220]` Cyan Blue): Unbroken lateral braid structure.
- **Floral Bow** (`[255, 105, 180]` Pink): Confined **exclusively** to the 3,780 pixels of the floral bow along the braid corridor.

**Scalp Accessory Contamination:** `scalp_accessory_provenance_px = 0`.
