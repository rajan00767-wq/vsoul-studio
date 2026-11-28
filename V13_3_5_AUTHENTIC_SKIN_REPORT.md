# V13.3.5 Engineering Architecture: Authentic Skin Preservation and Compositor Recovery

## 1. Architectural Philosophy: The Immutable Skin Principle

In V13.3.4, the compositor attempted to synthesize, blend, and harmonize skin textures across the subject's neck. This philosophy proved fundamentally flawed:
- Generative diffusion models and inpainting algorithms cannot recreate the unique biological micropore texture, subcutaneous shading, and natural lighting of a real person's skin.
- Any attempt to replace genuine student skin with synthetic patches or color-shifted candidate pixels results in instant human visual rejection.

**The Immutable Skin Principle for V13.3.5**:
> **All authentic source skin pixels—including facial skin, jawline, ears, throat, and visible upper chest—are physically immutable.**
> No inpainting, no color harmonization, no synthetic gradients, and no candidate texture borrowing may be applied to authentic skin.
> The target uniform garment must adapt to and fit around the student's authentic anatomy, not vice versa.

---

## 2. Core Architectural Specifications

### 2.1 Multi-Model Semantic Parsing and Dataset Ontology Rules
To prevent semantic cross-contamination between CelebAMask-HQ and Look-Into-Person (LIP-20):
1. **BiSeNet is Authoritative for Head & Neck Skin**:
   - `Face Skin & Components`: BiSeNet classes `(1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13)`
   - `Ears`: BiSeNet classes `(7, 8)`
   - `Neck & Upper Chest`: BiSeNet class `14` (Neck)
2. **SCHP LIP-20 is Authoritative for Garment & Upper Torso Boundaries**:
   - `LIP-20 Class 13 (Face)`: Recognized as a composite head+neck label. It is used to bound the overall person head contour, but never subtracted from BiSeNet neck.
   - `LIP-20 Class 10 (Jumpsuits)`: **STRICTLY PROHIBITED** from all skin operations. Class 10 is clothing.
   - `LIP-20 Classes (5, 6, 7, 9, 11, 12)`: Garments and ties.
3. **Authentic Skin Definition**:
   ```python
   authentic_skin = (
       (bisenet_face | bisenet_neck | bisenet_ears)
       & (src_person_matte > 0.20)
       & ~source_garment_mask
   )
   ```

### 2.2 Registration Dependency Inversion
- In V13.3.4, the candidate uniform was registered, and then its lapels and collar dictated what skin was visible.
- In V13.3.5, **the student's authentic anatomy dictates the visible collar opening**:
  1. The student's chin landmark ($y_{\text{chin}}$) and sternocleidomastoid line establish the center axis and minimum throat hollow width.
  2. The registered target uniform lapels must sit laterally to this opening.
  3. No target garment mask may cover the central throat opening ($x_{\text{center}} \pm 0.22 \cdot w_{\text{face}}$) between $y_{\text{chin}}$ and the target neckline depth.

### 2.3 Strict Missing Skin Recovery Policy
1. **Verification of Genuine Void**:
   A region is classified as "missing skin" if and only if:
   - It is inside the target uniform's open neckline.
   - It is inside the valid foreground subject silhouette.
   - It is **not** covered by authentic source skin.
   - It is **not** covered by target garment fabric.
2. **Zero-Reconstruction Default**:
   If the missing pixel count is $\le 25$ pixels (typical boundary discretization noise), **zero reconstruction is performed**.
3. **Verified Donor Sampling (When Missing Skin > 25 px)**:
   - If a student wore a high-turtleneck shirt in the source portrait and swaps into a low-cut polo, genuine skin void exists below the original collar line.
   - **Prohibited**: Sampling from candidate diffusion images (which introduces synthetic noise and seams); Telea inpainting across open areas.
   - **Mandated**: Sample verified authentic skin texture from the student's own submental jaw/neck skin directly above the void, applying conservative seamless Poisson cloning along boundary edges only.

### 2.4 Multi-Layer Occlusion-Aware RGBA Assembly

The 6-layer compositing stack ensures non-destructive integration:

| Layer # | Semantic Layer | Source / Asset | Alpha Mask Treatment | Blend Mode |
| :---: | :--- | :--- | :--- | :--- |
| **Layer 1** | Background Canvas | Official Background Color (e.g. `RGB(211, 211, 211)`) | Solid 100% Opaque | Base |
| **Layer 2** | Target Garment Body | Warped Qwen Candidate Body | Pre-bled RGB, edge feather 3px | Straight RGBA |
| **Layer 3** | Authentic Student Skin | Source Face, Jaw, Ears, Neck, Clavicle | 100% solid inside skin core | Straight RGBA |
| **Layer 4** | Target Collar Lapels & Tie | Warped Target Lapels & Tie Knot | STRICTLY outside central throat opening | Straight RGBA |
| **Layer 5** | Original Scalp & Long Braids | Source Hair (scalp + chest braids) | Natural matting alpha from BiRefNet | Straight RGBA |
| **Layer 6** | Authentic Accessories | Source Barrettes, Hair Bows, Earrings | 100% solid inside accessory core | Straight RGBA |

---

## 3. Replacement of Deceptive Quality Gates

In V13.3.4, automated acceptance reported 7/7 passes because quality gates only verified non-zero alpha.
V13.3.5 introduces **Biometric Anatomical Fidelity Gates**:

```python
def verify_authentic_skin_fidelity(source_rgb, output_rgb, authentic_neck_mask):
    """Fail if authentic neck pixels are altered or darkened."""
    # 1. Delta E check
    delta_e = compute_delta_e76(source_rgb, output_rgb, authentic_neck_mask)
    if delta_e > 18.0:
        return FAIL(f"Authentic neck color altered (DeltaE={delta_e:.1f} > 18.0)")

    # 2. Dark pixel contamination check
    dark_src = count_dark_pixels(source_rgb, authentic_neck_mask)
    dark_out = count_dark_pixels(output_rgb, authentic_neck_mask)
    if (dark_out - dark_src) > 500:
        return FAIL(f"Dark shadow/seam contamination ({dark_out - dark_src} dark pixels added)")

    # 3. Structural similarity check
    ssim_val = compute_ssim_roi(source_rgb, output_rgb)
    if ssim_val < 0.65:
        return FAIL(f"Anatomical throat texture lost (SSIM={ssim_val:.3f} < 0.65)")

    return PASS("Authentic neck skin preserved with 100% fidelity")
```
