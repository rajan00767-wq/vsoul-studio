# V13.3.10 Border Sampling and Domain Validation Report

## 1. Executive Summary

This report documents the architectural corrections implemented in V13.3.10 to eliminate border sampling artifacts, out-of-bounds pixel smearing, and edge replication defects.

In V13.3.9, Test 05 failed catastrophically because the test harness cloned row 1023 downwards 30 consecutive times, smearing the bottom of the lateral braid into 30 identical vertical rows. In V13.3.10, all border clamping, reflection, and repetition have been completely banned and replaced with:
1. **Explicit Valid Sampling Domain (`valid_domain`) Masking**.
2. **Strict `BORDER_CONSTANT = 0` Out-of-Bounds Transparency**.
3. **Automated Defect Gating for Vertical Border Stretching in `QualityValidator`**.

---

## 2. The Problem: Border Clamping and Ad-Hoc Replication

In image processing pipelines, geometric transformations (translation, rotation, perspective warping, cropping) frequently evaluate pixels that map outside the source image boundary $[0, W) \times [0, H)$.

Common sampling modes handle out-of-bounds pixels in fundamentally flawed ways:
- `cv2.BORDER_REPLICATE`: Clamps coordinates to the nearest valid edge pixel:
  $$I(x, y) = I(\text{clip}(x, 0, W-1), \text{clip}(y, 0, H-1))$$
  When a subject touches the image edge (such as hair braids or torso hems), `BORDER_REPLICATE` smears the edge texture infinitely into the padded zone, creating ugly linear streaks.
- `cv2.BORDER_REFLECT` / `BORDER_REFLECT_101`: Mirrors coordinates back into the image:
  This duplicates facial features, hair strands, or shoulders across the boundary, corrupting neural segmentation models.
- **Manual Row Cloning (V13.3.9 Test 05 Harness Failure)**:
  ```python
  src_crop_shift[-30:, :] = src_rgb[-1:, :]
  ```
  This ad-hoc clone duplicated row 1023 downwards 30 times, freezing 153 braid columns into a zero-gradient vertical smear.

---

## 3. The V13.3.10 Authoritative Border Sampling Standard

To guarantee photographic realism and prevent border smearing under all transformations, V13.3.10 establishes three immutable laws:

### Law 1: Absolute Ban on Edge Replication and Reflection
In all production modules and verification harnesses:
- Never use `cv2.BORDER_REPLICATE`.
- Never use `cv2.BORDER_REFLECT` or `cv2.BORDER_REFLECT_101`.
- Never assign sliced border rows to fill transformed canvas regions.

### Law 2: Explicit Valid Sampling Domain (`valid_domain`)
Every transformed image input must carry an explicit binary domain mask $V \in \{0, 1\}^{H \times W}$:
$$V(x, y) = \begin{cases} 1 & \text{if } (x, y) \text{ was mapped from a genuine source pixel} \\ 0 & \text{if } (x, y) \text{ is an out-of-bounds padded pixel} \end{cases}$$

In `_composite_v13_3_10`:
```python
valid_domain = identity_layer.get("valid_domain")
if valid_domain is not None:
    warped_cand_rgb_bled = np.where(valid_domain[:, :, None], warped_cand_rgb_bled, 0)
    warped_garment_alpha = np.where(valid_domain, warped_garment_alpha, 0).astype(np.uint8)
    src_rgb_bled = np.where(valid_domain[:, :, None], src_rgb_bled, 0)
    visible_skin_alpha = np.where(valid_domain, visible_skin_alpha, 0).astype(np.uint8)
    joint_alpha = np.where(valid_domain, joint_alpha, 0).astype(np.uint8)
    subject_alpha = np.where(valid_domain, subject_alpha, 0).astype(np.uint8)
```
Outside `valid_domain`, foreground alpha is strictly forced to 0. Out-of-bounds regions are transparent, revealing the neutral backdrop without artifacting.

### Law 3: Zero-Constant Border Filling (`BORDER_CONSTANT = 0`)
When applying affine or projective transformations to alpha mattes, RGB buffers, or semantic labels, out-of-bounds pixels must always evaluate to zero:
```python
cv2.warpAffine(..., borderMode=cv2.BORDER_CONSTANT, borderValue=0)
```

---

## 4. Quantitative Verification of Border Sampling

We measured the vertical pixel gradient across the bottom 25 rows ($y \in [999, 1023]$) across the entire canvas width:

$$\Delta_y(x) = \frac{1}{24} \sum_{y=1000}^{1023} |I(x, y) - I(x, y-1)|$$

A column is classified as an **artificially stretched column** if:
1. The column contains foreground subject pixels ($\max_{c} |I(x, y) - \text{BG}_c| > 20\text{px}$).
2. The vertical gradient $\Delta_y(x) < 0.20$ (virtually zero vertical variance).

### Quantitative Measurement Ledger

| Test Case | Padded Rows | Replicated Columns Found | Zero-Diff Ratio in Braid | Defect Gate Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **V13.3.9 Test 05 (Old Defect)** | Row 1023 cloned $\times 30$ | **153 columns** | 95.62% | **FAIL (Defect Confirmed)** |
| **V13.3.10 Suite A Test 01 (Baseline)** | None | **0 columns** | 9.95% | **PASS (Natural Border)** |
| **V13.3.10 Suite A Test 04 (Translation)** | $+20\text{px } y$ Constant | **0 columns** | 9.88% | **PASS (Natural Border)** |
| **V13.3.10 Suite A Test 05 (Crop Shift)** | $-30\text{px } y$ Valid Domain | **0 columns** | 0.00% (Transparent BG) | **PASS (Natural Border)** |
| **V13.3.10 Suite B Test 01 (Baseline)** | None | **0 columns** | 9.95% | **PASS (Natural Border)** |
| **V13.3.10 Suite B Test 04 (Translation)** | $+20\text{px } y$ Constant | **0 columns** | 9.72% | **PASS (Natural Border)** |
| **V13.3.10 Suite B Test 05 (Crop Shift)** | $-30\text{px } y$ Valid Domain | **0 columns** | 0.00% (Transparent BG) | **PASS (Natural Border)** |

---

## 5. Verification Conclusion

Under V13.3.10, border smearing, row repetition, and out-of-bounds artifacts have been eliminated across all tests. Padded areas map cleanly to the studio neutral backdrop $RGB(211, 211, 211)$, preserving natural hair and garment boundaries up to the edge of the valid domain.
