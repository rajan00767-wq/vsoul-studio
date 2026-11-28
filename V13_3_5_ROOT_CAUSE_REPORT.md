# V13.3.5 Engineering Investigation: Root-Cause Analysis of Neck Destruction and Compositing Artifacts

## Executive Summary

Following the 0/7 human visual rejection of V13.3.4 deliveries, a rigorous pixel-level and code-level investigation was conducted on the execution pipeline. The investigation confirmed that the reported defects—**black artificial throat shading, vertical centre seams, polygonal synthetic patches, and 99.4% destruction of authentic student neck texture**—were not caused by generative diffusion model instability, but by a deterministic destructive cascade in the semantic segmentation, garment registration, and layer compositing modules.

The primary failure mechanism has been identified, isolated, and quantitatively reproduced on case `PA_04_NoBows_Vest`.

---

## 1. Confirmed Structural Root Causes

### 1.1 Inaccurate Anatomical Chin Estimation
- **File**: [`pipelines/uniform_swap/identity_extractor.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/identity_extractor.py#L263)
- **Defect**: In `IdentityExtractor.extract`, chin position was computed using a hardcoded heuristic:
  ```python
  chin_y = int(fy1 + fh * 0.85)
  ```
  On `PA_04` (`fy1=153`, `fh=410`), this estimated `chin_y = 501`.
- **Reality**: InsightFace anatomical landmark detection establishes the real anatomical chin landmark at $y = 628.5$. The hardcoded estimate placed the chin 127 pixels too high, misclassifying the upper jaw and submental throat as lower face.

### 1.2 Incompatible Dataset Ontology: SCHP LIP-20 vs. BiSeNet CelebAMask-HQ
- **File**: [`pipelines/uniform_swap/identity_extractor.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/identity_extractor.py#L266-L292)
- **Defect**:
  - The Look-Into-Person (LIP-20) dataset does **not** contain a neck class. In LIP-20, **Class 13 is "Face"**, which includes the chin, jawline, and the entirety of the anatomical neck down to the clavicle.
  - In CelebAMask-HQ (BiSeNet), **Class 1 is facial skin**, and **Class 14 is specifically neck skin**.
  - In `identity_extractor.py`, `orig_face_mask` combined both:
    ```python
    schp_face = (schp_labels == 13)
    bisenet_face = np.isin(bisenet_p, (1, 2, 3, 4, 5, 6, 10, 11, 12, 13))
    orig_face_mask = schp_face | bisenet_face
    ```
    Because `schp_face` extended down to $y = 629$, `orig_face_mask` covered the entire facial skin AND the upper neck.

### 1.3 Subtractive Neck Annihilation and Class 10 Misinterpretation
- **File**: [`pipelines/uniform_swap/identity_extractor.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/identity_extractor.py#L285-L302)
- **Defect**:
  ```python
  neck_bottom_curve = chin_y + fh * (0.26 - 0.12 * (dx_norm ** 2))
  neck_corridor = (y_grid >= chin_y - fh * 0.02) & (y_grid <= neck_bottom_curve) & (dx_norm < 1.0)
  cand_neck = (bisenet_neck | (schp_labels == 10)) & neck_corridor & ~orig_face_mask & ~orig_ears_mask
  ```
  This code contained three fatal errors:
  1. **LIP-20 Class 10 is Jumpsuits** (clothing/garment), NOT skin! It was erroneously included under the assumption it was torso skin.
  2. `neck_bottom_curve` artificially cut off the neck corridor at $y = 501 + 410 \times 0.26 = 607$, even though the student's authentic neck and upper chest in `PA_04` naturally extends to **$y = 913$** (71,916 pixels in BiSeNet Class 14).
  3. `cand_neck` subtracted `orig_face_mask`. Because `orig_face_mask` extended to $y = 629$, almost all pixels between 501 and 607 were subtracted.
  - **Result**: `orig_neck_mask` collapsed from **71,916 pixels** down to **94 pixels** (a 16x17 pixel stray artifact).

### 1.4 Aggressive Torso Fallback Classifying Authentic Skin as Clothing
- **File**: [`pipelines/uniform_swap/identity_extractor.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/identity_extractor.py#L514-L523)
- **Defect**:
  ```python
  fg_alpha = (birefnet_alpha > 120)
  torso_cloth = fg_alpha & (np.arange(h)[:, None] >= chin_y)
  orig_garment_mask = (schp_cloth | bisenet_cloth | torso_cloth | badge_mask) & ~orig_face_mask & ~orig_neck_mask & ~orig_hair_mask & ~orig_acc_mask
  ```
  Because `orig_neck_mask` was only 94 pixels, `torso_cloth` claimed the remaining **71,822 pixels** of the student's authentic neck and upper chest as **`orig_garment_mask`**!

### 1.5 Forbidden Authentic Skin Dilated Exclusion
- **File**: [`pipelines/uniform_swap/garment_registrar.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/garment_registrar.py#L416-L418)
- **Defect**:
  ```python
  garment_forbidden = cv2.dilate(orig_garment_mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
  continuous_source_skin &= ~garment_forbidden
  ```
  Because `orig_garment_mask` contained the student's authentic neck, dilating and subtracting it completely purged authentic skin from `continuous_source_skin`.

### 1.6 Synthetic Missing Skin Hallucination & Candidate Garment Injection
- **File**: [`pipelines/uniform_swap/garment_registrar.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/garment_registrar.py#L435-L464)
- **Defect**:
  ```python
  missing_skin_mask = visible_opening_mask & ~continuous_source_skin
  cand_skin_pixels = missing_skin_mask & ((cand_labels_warped == 10) | (cand_labels_warped == 13))
  ```
  Because authentic skin had been purged, the algorithm treated the entire visible throat cavity as "missing skin".
  It then sampled `cand_labels_warped == 10` from the raw candidate. As established above, **Class 10 in LIP-20 is Jumpsuits (clothing)**.
  The algorithm sampled candidate vest fabric, dark shadows, and center buttons/plackets from the candidate, applied a global LAB color shift, and injected them as "reconstructed skin".

### 1.7 Destructive Telea Inpainting Across Neck Cavity
- **File**: [`pipelines/uniform_swap/garment_registrar.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/garment_registrar.py#L466-L470)
- **Defect**:
  ```python
  final_skin_rgb = cv2.inpaint(final_skin_rgb, missing_to_inpaint.astype(np.uint8), inpaintRadius=7, flags=cv2.INPAINT_TELEA)
  ```
  Any remaining un-injected pixels in the neck cavity were filled with OpenCV Telea inpainting, creating synthetic polygon gradients and washing out skin pores and natural throat anatomy.

### 1.8 Unbounded Collar Lapel Mask Overwriting Throat Opening
- **File**: [`pipelines/uniform_swap/garment_registrar.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/garment_registrar.py#L189-L192)
- **Defect**: For non-red/non-navy uniforms (such as the REF004 vest), the collar lapels were defined as:
  ```python
  collar_upper = garment_mask & (np.arange(h)[:, None] <= raw_chin_y + int(0.25 * raw_fh))
  collar_lapels_mask = collar_upper
  ```
  This created a solid rectangular block spanning $x = 102..691, y = 610..751$ without cutting out the central neck opening!

### 1.9 Destructive Layer 3 Overwrite in Compositor
- **File**: [`pipelines/uniform_swap/compositor.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/compositor.py#L279-L284)
- **Defect**:
  ```python
  collar_tie_m = reg_g.collar_lapels_mask | reg_g.tie_knot_mask
  fg_rgb, fg_alpha = _blend_straight_rgba(fg_rgb, fg_alpha, warped_rgb_bled, ct_alpha)
  ```
  Layer 3 pasted `collar_tie_m` directly **over** Layer 2 (skin). Because `collar_lapels_mask` was a solid block across the throat, it pasted the raw candidate's dark garment/shadows ($RGB \approx [60, 55, 58]$) and center vertical seam directly over the student's authentic skin ($RGB \approx [209, 147, 110]$).

### 1.10 Quality Validator Blindness
- **File**: [`pipelines/uniform_swap/quality_validator.py`](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/quality_validator.py#L263-L298)
- **Defect**: `_measure_jaw_to_neck_continuity` only tested whether `min_alpha >= 220` in the person alpha channel.
  Because synthetic dark pixels and inpainted pixels were 100% opaque ($\alpha = 255$), the gate evaluated to `PASS`, completely ignoring that 99.4% of authentic neck pixels had been destroyed.

---

## 2. Quantitative Verification on PA_04

Measurements comparing the original student source portrait against the rejected V13.3.4 output in the authentic neck zone ($y = 560..913, x = 196..540$):

| Metric | Source Portrait (Authentic) | V13.3.4 Output (Rejected) | Defect Impact |
| :--- | :---: | :---: | :--- |
| **Authentic Neck Pixels** | 71,858 px | 433 px unmodified | **71,425 px (99.4%) modified / replaced** |
| **Mean Neck RGB** | `[209.3, 147.5, 110.0]` | `[158.9, 124.4, 109.9]` | Severe darkening ($\Delta E_{76} = 55.78$) |
| **Dark Pixels ($RGB < 80$)** | 24 px | 6,711 px | **+6,687 black throat shading pixels** |
| **Jaw-to-Collar SSIM** | 1.0000 | 0.4267 | Structural degradation across throat |
| **Center Seam Artifact** | Absent | Present ($RGB \approx 45$) | Vertical seam from candidate placket |

---

## 3. Structural Solution Principles for V13.3.5

1. **Immutable Source Skin Policy**: Authentic student skin (face, jaw, ears, neck, upper chest) identified by BiSeNet Class 14 + Class 1 + features is immutable and must NEVER be inpainted, reconstructed, color-harmonized, or overwritten by garment masks.
2. **Correct Semantic Ontologies**: SCHP Class 13 is treated as Face/Neck composite; BiSeNet Class 14 is the authoritative neck; LIP-20 Class 10 (Jumpsuits) is strictly clothing and prohibited from skin operations.
3. **Registration Dependency Inversion**: Authentic student anatomy defines the visible collar opening. Target garment lapels must sit outside the opening and never claim central throat pixels.
4. **Zero-Reconstruction Default**: If the target collar opening reveals authentic skin that already exists in the source, zero inpainting and zero reconstruction is executed.
5. **Biometric Fidelity Quality Gates**: Replace opaque-alpha gates with direct Delta E and SSIM measurements against authentic source neck pixels.
