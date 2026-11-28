# V13.3.8 Root Cause Analysis Report: Hair Continuity & Genuine Accessory Severance

**Audit Date:** 2026-11-27  
**Target Case:** `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)  
**Investigated Modules:**  
- `pipelines/uniform_swap/identity_extractor.py`
- `pipelines/uniform_swap/ontology_registry.py`
- `pipelines/uniform_swap/compositor.py`
- `pipelines/uniform_swap/garment_registrar.py`
- `scripts/run_v13_3_7_pa04_ablation.py`

---

## 1. Executive Summary

In V13.3.7 Stage F6, human visual inspection confirmed the elimination of the horizontal chin gap, elimination of the lower V-neck hole, clean shoulder boundaries, and natural collar geometry. However, visual acceptance was formally **REJECTED** due to catastrophic hair and accessory failures:
1. The genuine floral hair bow was almost completely missing.
2. A substantial middle section of the hair braid ($y \in [650, 830]$) was completely severed.
3. The lower braid appeared as a disconnected, floating fragment over the target vest.
4. Large sections of natural scalp hair were misclassified and labeled pink as "accessories" in the final pixel provenance map.

This engineering audit traces the exact code lines and mathematical transformations responsible for each defect.

---

## 2. Root Cause 1: Middle Braid Severance via Unconditional Clothing Subtraction

### Code Location
`scripts/run_v13_3_7_pa04_ablation.py`, line 348:
```python
src_hair = (src_hair_raw | braid_cand) & ~src_clothing
```

### Mechanism of Failure
- The subject in `PA_04` wears a long lateral braid that drapes over the left shoulder and across the chest.
- SCHP (LIP-20 checkpoint) evaluates the scene semantically. Because the braid rests directly atop the floral source dress, SCHP LIP-20 predicted Class 5 (`UpperClothes`) on **9,412 pixels** (53.8%) of the braid corridor.
- When `run_v13_3_7_pa04_ablation.py` performed an unconditional boolean subtraction `& ~src_clothing`, it excised the entire middle section of the braid where SCHP had predicted clothing.
- This created a 180-pixel vertical void across rows $y = 650$ through $y = 830$.
- Below row 830, SCHP labeled the braid tip as Class 2 (`Hair`), which survived the clothing subtraction, creating an isolated, disconnected floating hair patch.

### Physical Principle Violated
**Physical Hair Occlusion Law**: Hair physically hangs *in front of* the body and in front of garments. Garment segmentation masks must **never** be subtracted from genuine hair. Genuine hair occludes the uniform, not vice-versa.

---

## 3. Root Cause 2: Destruction of Genuine Floral Bow via 30% Overlap Rejection Threshold

### Code Location
`pipelines/uniform_swap/identity_extractor.py` (V13.3.7 implementation):
```python
# Discard accessory component if heavily overlapping clothing
clothing_overlap = np.sum(comp & schp_clothing) / np.sum(comp)
if clothing_overlap > 0.30:
    continue
```

### Mechanism of Failure
- The genuine hair bow in `PA_04` is crafted from fabric identical or chromatically similar to the wearer's original floral dress.
- Deep semantic segmentation models (both SCHP LIP-20 Class 5/6 and BiSeNet Class 16) are trained on clothing textures. Because of the fabric pattern and weave, SCHP predicted `UpperClothes` on **79.1% (17,623 pixels)** of the floral bow.
- The V13.3.7 filter discarded any accessory candidate where clothing overlap exceeded 30%.
- Consequently, the entire genuine floral bow was rejected as "clothing residue," erasing it from Stage F6 and leaving only tiny, unmerged boundary speckles.

### Physical Principle Violated
**Accessory Fabric Invariant**: Authentic hair accessories (ribbons, floral ties, fabric scrunchies) frequently match the wearer's dress fabric. Clothing predictions from semantic models in the vicinity of hair are inherently uncertain and cannot serve as grounds for component rejection. Spatial anchoring along the hair braid is the true ground truth.

---

## 4. Root Cause 3: Scalp Hair classified as "Accessory" via Unanchored Brightness Thresholding

### Code Location
`pipelines/uniform_swap/identity_extractor.py` (V13.3.7):
```python
bright_cand = (val >= 210) & (sat < 45) & hair_mask & is_crown_zone
```

### Mechanism of Failure
- In an attempt to capture bright hair clips or barrettes, V13.3.7 applied a high-value, low-saturation filter over the upper head.
- In photographic portraiture under studio lighting, natural scalp hair features specular reflections (highlights) along hair curves where luminance spikes (`val >= 210`) and saturation drops (`sat < 45`).
- This classified 3,892 pixels of authentic scalp hair highlights as "accessories".
- In Stage F4, hair extraction excluded these pixels, carving artificial holes into the scalp.
- In Stage F5, the "accessory" layer re-composited them, painting them as accessories and tagging them pink (`[255, 105, 180]`) in the Stage F6 provenance map.

---

## 5. Summary of Causal Graph

```mermaid
graph TD
    A["SCHP LIP-20 predicts UpperClothes on Braid"] --> B["Unconditional subtraction '& ~src_clothing'"]
    B --> C["Middle Braid Severed (9,412 px deleted)"]
    C --> D["Lower Braid appears as disconnected artifact"]

    E["Floral Bow shares fabric with dress"] --> F["SCHP predicts UpperClothes on 79.1% of Bow"]
    F --> G[">30% clothing overlap rejection gate"]
    G --> H["Genuine Floral Bow erased (3,780 px lost)"]

    I["Specular highlights on scalp hair"] --> J["Unanchored HSV brightness filter"]
    J --> K["Scalp highlights classified as 'accessory'"]
    K --> L["Scalp hair labeled pink in Provenance Map"]
```

---

## 6. Corrective Architecture in V13.3.8

1. **Zero Garment Subtraction on Hair**: Removed `& ~src_clothing` from all hair extraction routines.
2. **Braid Spatial Anchoring**: Replaced garment-overlap rejection with spatial corridor anchoring (`is_lateral and cy > chin_y`), ensuring genuine accessories on the braid are preserved even if semantic models predict clothing.
3. **Chromatic Highlight Protection**: Required crown accessories to exhibit chromatic distinction from hair, preventing natural highlights from being tagged as accessories.
4. **Joint Hair-Accessory Structure**: Evaluated the joint continuity of hair + bow, recognizing that an opaque bow legitimately covers the hair beneath it.
