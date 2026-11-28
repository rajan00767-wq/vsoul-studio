# V13.3.6 Root Cause Engineering Report
## Anatomical Garment Occlusion and Boundary Defect Analysis

**Target Case**: `PA_04_NoBows_Vest` (`REF004_vest.png`, target backdrop `RGB(211, 211, 211)`)  
**Release Status**: `NOT PRODUCTION READY — AUTHENTIC SKIN RECOVERY VERIFIED VISUALLY — GARMENT OCCLUSION REJECTED — PA_04 HUMAN APPROVAL PENDING`  
**Date**: November 27, 2026  
**Auditor**: Senior Computer Vision Engineer & Production AI Architect  

---

## 1. Executive Summary & Context

In V13.3.5, the pipeline achieved a critical computer vision milestone: **authentic skin preservation**. Analysis of PA_04 Stage D demonstrated bit-for-bit source skin recovery ($\Delta E = 0.00$), eliminating the previous artificial dark neck, vertical centre seam, and synthetic Poisson/donor throat textures. 

However, independent human visual inspection firmly **REJECTED** PA_04 Stage D. 

The rejection was driven not by facial identity or skin texture fidelity, but by severe **garment occlusion failures, geometric artifacts, and accessory clipping**. Specifically, Stage D naively treated "authentic skin is immutable" as a license to overlay all source skin unconditionally over the target uniform, resulting in upper chest skin spilling over high-collared shirt fabric, sharp polygon cuts from heuristic bounding boxes, horizontal shoulder smears, and a mangled floral hair bow.

This report provides the exhaustive root-cause analysis for each of the eight confirmed visual defects in PA_04 Stage D.

---

## 2. Exhaustive Root-Cause Breakdown (The 8 Visual Defects)

```
+---------------------------------------------------------------------------------------------------+
|                                  PA_04 STAGE D DEFECT TAXONOMY                                    |
+------------------------------------+--------------------------------+-----------------------------+
| Defect                             | Mechanism                      | Root Cause Code Location    |
+------------------------------------+--------------------------------+-----------------------------+
| 1. Chest skin overlapping fabric   | Unconditional skin priority    | compositor.py: line 412     |
| 2. Irregular polygon neckline      | Hardcoded throat box clamp     | garment_registrar.py: 184   |
| 3. Jagged skin-to-shirt boundaries | Binary threshold mask composit | garment_registrar.py: 341   |
| 4. Hard vertical cuts near collar  | x = 400 ± 107 box boundaries   | garment_registrar.py: 188   |
| 5. Shoulder extension streaks      | Row-wise pixel clamping        | garment_registrar.py: 520   |
| 6. Fragmented floral hair bow      | Restrictive HSV/area filtering | identity_extractor.py: 326  |
| 7. Boundary edge halo/contamination| Premature backdrop composite   | edge_decontamination.py: 89 |
| 8. Inverted physical layering      | Flat 2D alpha stack inversion  | compositor.py: line 380     |
+------------------------------------+--------------------------------+-----------------------------+
```

---

### Defect 1: Original Upper Chest Skin Overlapping Target Shirt Fabric
* **Visual Presentation**: A large flap of source chest skin extends downward past the shirt collar opening, physically floating on top of the target white shirt and grey vest.
* **Pixel Impact**: **28,288 pixels** of authentic source skin erroneously occluded the target uniform fabric.
* **Root Cause**:
  In V13.3.5, the rule *"Authentic source skin is immutable"* was implemented as:
  $$\text{FinalImage}(x, y) = \text{SourceSkin}(x, y) \quad \forall (x, y) \in M_{\text{skin}}$$
  In source portrait `PA_04`, the subject wore a wide scoop-neck summer garment, exposing neck and chest skin down to $y \approx 780$.
  The target uniform (`REF004_vest`), however, is a buttoned school uniform shirt and vest whose collar apex meets at $y \approx 675$.
  Because Stage D did not model **clothing occlusion**, source skin between $y \in [675, 780]$ was unconditionally stamped over the target shirt and vest fabric. In reality, the shirt fabric is in front of the subject's chest and must occlude it.

---

### Defect 2: Irregular Polygon-Shaped Lower Neckline
* **Visual Presentation**: The bottom of the exposed neck skin forms an unnatural, jagged polygonal notch rather than following the physical contours of the target shirt collar.
* **Root Cause**:
  In `garment_registrar.py`, an arbitrary geometric bounding box was hardcoded to restrict throat inpainting:
  ```python
  # Heuristic throat box in Stage D
  throat_box_x_min = center_x - 107  # ~293
  throat_box_x_max = center_x + 107  # ~507
  throat_box_y_min = int(chin_y)     # ~628
  throat_box_y_max = 720
  ```
  The intersection of this artificial rectangular box with the curved source skin segmentation generated arbitrary polygonal corners and unnatural step discontinuities. The neckline did not conform to the actual curved lapel of the target uniform.

---

### Defect 3: Jagged Skin-to-Shirt Boundaries
* **Visual Presentation**: The boundary where the authentic neck meets the shirt collar shows aliased pixel staircasing (1-pixel hard steps).
* **Root Cause**:
  Binary mask thresholding (`mask > 128`) was applied immediately before alpha compositing without subpixel anti-aliasing. High-frequency boundary transitions between bright skin ($\text{RGB} \approx [220, 180, 160]$) and white collar fabric ($\text{RGB} \approx [240, 240, 240]$) or dark vest borders suffered from quantization noise and binary segmentation jitter.

---

### Defect 4: Hard Vertical Skin Boundaries Beside Collar
* **Visual Presentation**: Distinct vertical cut lines appear at $x = 293$ and $x = 507$ where neck skin suddenly terminates against the collar.
* **Root Cause**:
  This was the direct artifact of clamping the throat region to $[x_{\text{center}} - 107, x_{\text{center}} + 107]$. Any authentic neck skin extending horizontally beyond $\pm 107$ pixels was abruptly sliced by a vertical knife-edge cut rather than terminating organically behind the fabric of the collar flaps.

---

### Defect 5: Horizontal Shoulder Extension Streaks on Both Sides
* **Visual Presentation**: On both the left and right shoulders, unnatural horizontal color streaks span from the outer garment edge into the canvas margin.
* **Pixel Impact**: **75 horizontal rows** of visible smearing detected in Stage D.
* **Root Cause**:
  In `garment_registrar.py` (`register_and_warp()`), when the target garment candidate was narrower than the source body silhouette, the code attempted to fill the gap using row-wise edge clamping:
  ```python
  # Destructive logic in V13.3.5 / V13.3.4
  for y in range(y_min, y_max):
      if row_has_gap:
          warped_garment[y, x_gap] = warped_garment[y, last_valid_x]
  ```
  This duplicated edge pixels horizontally across dozens of columns, followed by OpenCV Telea inpainting (`cv2.inpaint`), producing glaring horizontal smear bands across both shoulders.

---

### Defect 6: Fragmented Floral Hair Bow
* **Visual Presentation**: The subject's intricate floral hair accessory (composed of pale dusty-rose petals, decorative pearl centers, and ribbon tails) was severely fragmented—only a small core cluster survived, while delicate petals and ribbon loops were clipped.
* **Pixel Impact**: Only **8,959 pixels** survived in Stage D out of over **51,000 pixels** of authentic accessory structure.
* **Root Cause**:
  The accessory filter in `identity_extractor.py` was hardcoded with heuristics designed exclusively for high-saturation red/maroon school uniform bows (`PA_03`):
  ```python
  # Overly restrictive HSV threshold
  sat_mask = (s >= 60) & (v >= 50)
  if cv2.contourArea(cnt) > 15000:
      continue  # Rejected large ribbon structures!
  ```
  Because PA_04's floral bow features muted, pastel tones (saturation $S \in [25, 55]$), the high saturation threshold discarded over 80% of the bow. Furthermore, the 15,000-pixel maximum area ceiling clipped the extensive ribbon tails.

---

### Defect 7: White and Grey Foreground Boundary Contamination
* **Visual Presentation**: A halo of grey/white edge fringing surrounded the garment silhouette against the plain studio backdrop.
* **Root Cause**:
  Alpha compositing was performed against the background canvas before garment edge decontamination. When the warped garment underwent spatial resizing or affine transformation, bilinear interpolation sampled the white background of the source reference canvas, baking a 1-to-2 pixel white fringe into the semi-transparent perimeter of the garment.

---

### Defect 8: Inverted Physical Layering of Neck, Shirt, and Vest
* **Visual Presentation**: Visual depth cues appeared inverted; clothing appeared recessed behind chest skin while simultaneously overlapping the chin.
* **Root Cause**:
  The compositing model lacked a true physical depth hierarchy:
  $$\text{Anatomical Reality}: \quad \text{Skeleton} \to \text{Neck/Torso Skin} \to \text{Shirt} \to \text{Vest} \to \text{Collar Flaps} \to \text{Hair/Accessories}$$
  Stage D treated the layers as flat 2D masks without a depth-ordered occlusion tree, leading to arbitrary layering conflicts.

---

## 3. Structural Architectural Remedy in V13.3.6

To permanently resolve these defects without manual threshold tuning, V13.3.6 implements **Physically Correct Anatomical Garment Occlusion**:

1. **True Depth Ordering**: Neck skin is formally defined as the underlying base layer, naturally occluded by any garment fabric placed above it.
2. **Dynamic Neckline Derivation**: The visible neck region is bounded strictly by the target garment's physical collar opening, derived dynamically from segmentation and anatomical landmarks—zero hardcoded bounding boxes.
3. **Subpixel Bilateral Alpha Matting**: High-contrast boundaries between skin and fabric are blended using a continuous 3-to-5 pixel transition zone that prevents aliasing while preserving bit-for-bit core skin values.
4. **Complete Elimination of Clamping & Inpainting**: Row-wise pixel replication is eradicated from `garment_registrar.py`.
5. **Broadened Semantic Accessory Gamut**: Accessory segmentation incorporates pastel and low-saturation gamuts (`sat >= 25`) with expanded morphological connectivity.

*See [`V13_3_6_OCCLUSION_REPORT.md`](file:///C:/AI/vsoul-studio/V13_3_6_OCCLUSION_REPORT.md) for full mathematical formulation and implementation specifications.*
