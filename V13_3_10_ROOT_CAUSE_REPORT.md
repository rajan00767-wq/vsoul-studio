# V13.3.10 Root Cause Analysis Report

## Executive Summary

The V13.3.9 release was formally **REJECTED** by independent human visual audit due to severe visual defects across controlled transformation tests:
- **Test 01 (Baseline)**: Artificial thin boundary along the V-neck and minor collar transition artifacts.
- **Test 02 (Horizontal Mirroring)**: Floral bow partially destroyed with a 20.76% reduction in accessory pixels.
- **Test 03 (Resolution Scaling)**: Boundary artifacts along the neckline and accessory area scaling distortion.
- **Test 04 (Translation +25x, +20y)**: **CRITICAL FAILURE** — Genuine floral bow almost completely missing, upper and lower braid disconnected, floating lower braid fragment below row 906, grey gap between neck and collar, and 42.36% accessory pixel loss.
- **Test 05 (Crop Shift -30y)**: **CRITICAL FAILURE** — Severe vertical pixel stretching (smearing) at the bottom boundary of the braid, grey background gap between neck and collar, and accessory area distortion.

This report documents the exhaustive mathematical, semantic, and architectural root-cause investigation that identified the failure mechanisms and details the verified engineering corrections implemented in V13.3.10.

---

## 1. Defect 1: Vertical Pixel Stretching at the Bottom Boundary (Test 05)

### 1.1 Structural Failure Mechanism
In `scripts/test_v13_3_9_generalization.py`, lines 112–118 implemented the crop shift transformation as follows:
```python
src_crop_shift = np.zeros_like(src_rgb)
src_crop_shift[:-30, :] = src_rgb[30:, :]
src_crop_shift[-30:, :] = src_rgb[-1:, :]  # <-- LITERAL ROW REPLICATION
raw_crop_shift = np.zeros_like(raw_rgb)
raw_crop_shift[:-30, :] = raw_rgb[30:, :]
raw_crop_shift[-30:, :] = raw_rgb[-1:, :]  # <-- LITERAL ROW REPLICATION
```
By explicitly copying `src_rgb[-1:, :]` and `raw_rgb[-1:, :]` into the bottom 30 rows (`[-30:, :]`), the test harness clamped the boundary using an ad-hoc replicate mode.

Because row 1023 in PA_04 intersects the bottom tail of the lateral hair braid and the hem of the garment, copying this single row 30 consecutive times created **30 identical, vertically aligned horizontal pixel rows**. 

### 1.2 Mathematical Quantification
Quantitative analysis of the bottom 25 rows in the lateral braid region ($x \in [556, 711]$) revealed:
- **Mean vertical pixel difference ($\Delta_y$)**: `0.064` (virtually 0 variance).
- **Zero-difference pixel fraction**: `95.62%` of adjacent vertical pixels were mathematically identical.
- **Baseline comparator**: In the authentic baseline, mean vertical pixel difference is `4.999` with only `9.95%` identical pixels.
- Across 153 contiguous columns ($x \in [556, 711]$), the gradient $\frac{\partial I}{\partial y} = 0$.

### 1.3 Photographic Impact
Visually, the bottom of the braid appeared artificially frozen, smeared, and vertically dragged down to the border as an unnatural striated comb artifact.

### 1.4 Resolution in V13.3.10
1. **Elimination of Row Replication**: In `scripts/run_v13_3_10_transformation_suite.py`, all border padding is performed using `cv2.BORDER_CONSTANT` with neutral background `RGB(211, 211, 211)`.
2. **Explicit Valid Domain Enforcement**: The pipeline maintains an explicit boolean mask `valid_domain` ($1024 \times 800$), where shifted pixels are marked `True` and out-of-bounds padded pixels are marked `False`.
3. **Compositor Clamping**: In `_composite_v13_3_10`, foreground alpha and subject matting outside `valid_domain` are strictly zeroed:
   ```python
   valid_domain = identity_layer.get("valid_domain")
   if valid_domain is not None:
       subject_alpha = np.where(valid_domain, subject_alpha, 0).astype(np.uint8)
   ```
4. **Automated Defect Gating**: Added `_measure_bottom_border_stretching` to `QualityValidator`, which monitors the vertical gradient of non-background columns in the bottom 25 rows and automatically rejects any portrait exhibiting $\ge 25$ repeated columns.

---

## 2. Defect 2: Severed Braid and Missing Floral Bow (Test 04)

### 2.1 Neural Parsing Shift Under Translation
When PA_04 was shifted by $(+25\text{px } x, +20\text{px } y)$, the spatial coordinates of the lateral braid moved from $x \approx 630$ to $x \approx 655$. Because neural parsing networks (SCHP LIP-20 and BiSeNet) rely on receptive field priors learned from centered training portraits, the $25\text{px}$ lateral shift caused the network to misclassify the floral hair accessory and the underlying hair:
- Rows 865 to 906: SCHP classified the floral bow as `UpperClothes` (class 5) and `Cloth` (class 16).
- Hair predictions (`labels == 2`) dropped to **0 pixels** across rows 865–906, creating a $42\text{px}$ vertical gap in the detected hair mask.

### 2.2 Insufficient Morphological Dilation Gap
In V13.3.9 `identity_extractor.py`, accessory detection evaluated proximity to hair using a fixed kernel:
```python
hair_dil = cv2.dilate(hair_mask.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
```
A $17 \times 17$ rectangular kernel has a maximum reach radius of $r = 8\text{px}$.
Because the neural parser gap was $42\text{px}$ wide:
$$\text{Reach}(8\text{px}) < \text{Gap}(42\text{px})$$
Consequently:
$$\text{np.any}(\text{comp} \ \& \ \text{hair\_dil}) = \text{False}$$
The candidate accessory component corresponding to the floral bow failed the `touches_hair` condition. Because it was located on the torso and classified as clothing, the extractor flagged it as dress contamination and **discarded the floral bow completely**.

### 2.3 Photographic Impact
With the floral bow discarded:
1. Rows 865–906 had neither hair nor accessory coverage.
2. The compositor layered the registered target vest over these rows.
3. The remaining hair below row 906 ($y \in [907, 1023]$) appeared as a disconnected, floating fragment of hair stranded on top of the vest fabric.
4. Total accessory pixels dropped by **42.36%** (from 15,841 px to 9,131 px).

### 2.4 Resolution in V13.3.10
1. **Anatomically Scaled Proximity Kernel**: In `pipelines/uniform_swap/identity_extractor.py`, the proximity dilation kernel is scaled proportionally to facial anatomy:
   ```python
   k_h = max(25, int(0.12 * fh))
   hair_dil = cv2.dilate(
       hair_mask.astype(np.uint8),
       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_h, k_h)),
   ).astype(bool)
   ```
   For PA_04 ($f_h \approx 360\text{px}$), $k_h \approx 45\text{px}$ (reach radius $22\text{px}$ from each boundary, spanning up to $45\text{px}$ across opaque gaps).
2. **Accessory Loop Closure Proximity**: Proximity evaluation now checks closed component overlap:
   ```python
   touches_hair = np.any(comp & hair_mask) or np.any(comp & hair_dil) or np.any(closed_comp & hair_dil)
   ```
3. **Verification**: In Suite B Test 04, the floral bow is fully preserved ($10,381\text{px}$ accessory retained), the lateral braid is completely continuous, and `severed_braid` reports `PASS (score: 0, gap: 0px)`.

---

## 3. Defect 3: Grey Neck-to-Collar Boundary Line and V-Neck Artifacts (Tests 01, 04, 05)

### 3.1 Zero-Overlap Layer Subtraction Failure
In V13.3.9 `_composite_v13_3_9`, the candidate garment fabric mask was computed by subtracting the candidate neck opening directly:
```python
cand_garment_fabric = cand_is_cloth & ~cand_opening
```
When warped by registration matrix $M$, `warped_garment_alpha` dropped to 0 at the exact mathematical boundary of `cand_opening`.

In the layer assembly:
- **Layer 1 (Target Garment)**: Was blended over a solid background canvas `bg_canvas` ($RGB(211, 211, 211)$):
  ```python
  fg_rgb, fg_alpha = _blend_straight_rgba(
      bg_canvas, np.full((h, w), 255, dtype=np.uint8),
      warped_cand_rgb_bled, warped_garment_alpha
  )
  ```
  Where `warped_garment_alpha == 0` (inside the collar opening), `fg_rgb` was populated with pure background grey $RGB(211, 211, 211)$.
- **Layer 2 (Continuous Visible Skin)**: Was blended on top of `fg_rgb` using Gaussian-smoothed straight alpha:
  ```python
  visible_skin_alpha = cv2.GaussianBlur(visible_skin.astype(np.float32) * 255.0, (3, 3), 0.8)
  fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, src_rgb_bled, visible_skin_alpha)
  ```

### 3.2 Subpixel Alpha Leakage Mechanism
Because `cand_opening` was subtracted with zero overlap, at the boundary contour between neck skin and garment lapels:
- `visible_skin_alpha` feathered down from 255 to 0 (e.g. $\alpha_{\text{skin}} \approx 128$).
- Underneath it in Layer 1, `warped_garment_alpha` was 0, so Layer 1 contained `bg_canvas` ($RGB(211, 211, 211)$).
- Applying straight alpha blending:
  $$C_{\text{out}} = \alpha_{\text{skin}} \cdot C_{\text{skin}} + (1 - \alpha_{\text{skin}}) \cdot C_{\text{Layer 1}}$$
  $$C_{\text{out}} = 0.5 \cdot C_{\text{skin}} + 0.5 \cdot \text{RGB}(211, 211, 211)$$
The background canvas bled through the boundary, creating a visible 1-to-2 pixel grey contour line along the entire V-neck lapel interface.

### 3.3 Resolution in V13.3.10
1. **Garment Fabric Under-Lap Law**: In `_composite_v13_3_10`, `cand_opening` is morphologically eroded by $5\text{px}$ before subtraction:
   ```python
   cand_opening_eroded = cv2.erode(cand_opening.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
   cand_garment_fabric = cand_is_cloth & ~cand_opening_eroded
   ```
2. **Solid Fabric Underlay**: `warped_garment_alpha` extends $5\text{px}$ underneath the authentic neck skin boundary.
3. **Photographic Blending Result**: When `visible_skin` feathers its edge into the collar, it blends smoothly into **solid target garment fabric RGB**, with **0% background canvas grey leakage**.
4. **Verification**: In all 10 tests across Suite A and Suite B, `_measure_neck_collar_grey_gap` reports `score: 0 px, threshold: 30 px (PASS)`.

---

## 4. Summary of Root Cause Resolutions

| Defect Observed | Architectural Root Cause | V13.3.10 Engineering Correction | Verification Outcome |
| :--- | :--- | :--- | :--- |
| **Severed Lateral Braid (Test 04)** | Fixed $17\times 17$ dilation failed to bridge $42\text{px}$ neural parser gap | Scaled dilation anatomically to $k = \max(25, 0.12\cdot f_h) \approx 45\text{px}$ | Continuous braid, 0px gap, `severed_braid: PASS` |
| **Floral Bow Discarded (Test 04)** | Neural parser flipped labels to cloth; `touches_hair` evaluated False | Loop closure proximity check + anatomical dilation | Floral bow retained ($10,381\text{px}$), $CC=1$ |
| **Vertical Pixel Stretching (Test 05)** | Test harness replicated row 1023 downwards 30 times | Explicit `valid_domain` mask + `BORDER_CONSTANT=0` | 0 repeated columns, natural boundary |
| **Thin Grey V-Neck Seam (Tests 01, 04, 05)** | Zero-overlap collar subtraction exposed grey canvas under alpha blend | Eroded collar opening by $5\text{px}$ for solid fabric under-lap | 0 px grey leakage across all tests |
| **Unreliable PASS Reporting** | QualityValidator lacked defect gates for boundary gaps and stretching | Added 4 deterministic defect gates to mandatory checklist | Rejection fixtures caught and verified |
