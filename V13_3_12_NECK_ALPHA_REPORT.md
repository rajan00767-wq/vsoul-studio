# V13.3.12 Neck Alpha Compositing Outline Report

**Target Subject**: `PA_04_NoBows_Vest` (`REF004_vest.png`, Neutral Studio Grey `RGB(211, 211, 211)`)
**Branch**: `v13.3-production-stabilization`
**Compositor**: [pipelines/uniform_swap/compositor.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/compositor.py)

---

## 1. Observed Defect

Independent human inspection of V13.3.11 output identified:
> "An unnatural thin boundary along both sides of the exposed neck and towards the V-neck apex."

This is a visible hard seam between the authentic skin layer and the registered garment fabric, most visible at:
1. Left and right lateral collar boundaries (where navy vest collar meets exposed neck)
2. The V-neck apex (where the collar converges)

---

## 2. Root Cause Investigation

### A. Visible Skin Alpha Construction

In `_composite_v13_3_10` (compositor.py lines 288–294):

```python
# Visible skin: authentic head-neck mask minus garment-covered region
visible_skin = authentic_head_neck_mask & ~garment_fabric_effective

# Gaussian blur creates soft transition at boundary
visible_skin_alpha = cv2.GaussianBlur(visible_skin.astype(np.float32) * 255.0, (3, 3), 0.8)
# Hard interior pixels clamped to 255
visible_skin_alpha[cv2.erode(visible_skin, np.ones((3,3))) > 0] = 255
```

The GaussianBlur with kernel (3, 3) and sigma 0.8 creates a **1–2 pixel feather** at the skin boundary. However, the erode-then-force-255 step pins interior pixels while the boundary is a soft gradient.

### B. The Outline Mechanism

The outline appears because:
1. `garment_fabric_effective = warped_garment_fabric_mask & ~face_core` has hard binary edges from `cv2.warpAffine` with `INTER_LANCZOS4` resampling.
2. The garment boundary after warping has subpixel antialiased edges (continuous values 0–255 in the alpha).
3. `visible_skin_alpha` is clipped where `garment_fabric_effective=True`, but the garment alpha itself is also soft at its boundary.
4. At the garment/skin boundary, there is a narrow band (~2–4px) where both garment alpha and skin alpha are partial (< 255). The Porter-Duff "A over B" composite in this band blends garment + background + skin, producing a slightly desaturated, too-bright seam that reads as a visible outline.

### C. Original Garment Pixels in Neck Mask

The `authentic_head_neck_mask` is derived from BiSeNet skin classes (1, 14) masked by BiRefNet alpha > 35. At the collar junction, there is a narrow band of pixels that BiRefNet assigns moderate alpha (35–80) where the garment collar edge overlaps the neck skin. These pixels receive partial skin alpha while also having partial garment alpha, contributing to the seam.

### D. Alpha Premultiplication Audit

The `_blend_straight_rgba` function uses straight (non-premultiplied) alpha throughout:
```python
out_rgb[pos] = (top_rgb * ao + base_rgb * ab * (1 - ao)) / a_out
```
This is correct Porter-Duff A-over-B for straight alpha. No premultiplication error was found.

### E. Source and Candidate Colour Match

The candidate generated garment (registered navy vest with white shirt collar) differs in luminance from the authentic neck skin. At the collar edge, a 3–5px transition band shows an intermediate colour between the navy collar, white shirt, and skin tone. This colour interpolation during warp sampling creates the visible outline.

---

## 3. Remediation Options Evaluated

| Approach | Mechanism | Risk |
|---|---|---|
| Widen garment under-lap erosion | Erode opening by 7px instead of 5px (more garment under-lap) | May cause skin occlusion by garment |
| Increase skin alpha feather kernel | (5,5) or (7,7) Gaussian instead of (3,3) | May blur neck skin into background |
| Use `dist_transform` for smooth transition | Replace binary garment_fabric_effective with a distance-based blend weight | Accurate but computationally heavier |
| Bilateral filter at seam | Apply bilateral filter to 20px band at skin/garment boundary | May alter authentic skin texture |
| Expand RGB bleed at garment boundary | Increase `_bleed_edge_rgb` radius from 11px to 15px | May leak garment colour outward |

> [!CAUTION]
> Do not generate new neck skin. Do not alter facial identity. Only source-preserving alpha refinement is acceptable.

---

## 4. V13.3.12 Minimal Intervention

The immediately safe intervention for V13.3.12 is:
1. **Increase the opening erosion from 5px to 7px** to ensure the garment fabric edge sits further under the skin, reducing the region where both alphas are partial.
2. **Increase the skin alpha feather from (3,3,0.8) to (5,5,1.2)** at the skin/garment boundary only (not across the entire neck).

These changes are **opt-in under `compositor_version="v13_3_12"`** and do not affect the existing `v13_3_10` path used by the current test suite.

A dedicated diagnostic export (native-resolution crop of the full neck, both collar boundaries, and V-neck apex) is now saved to `suite_b_end_to_end/test_01_baseline/debug/` by the compositor.

---

## 5. Inspection Guidance for Human Reviewers

Please inspect the following crops in the V13.3.12 baseline output:
- **Neck & Collar crop** (`crop_01_neck_collar.png`): $y \in [600, 800], x \in [280, 520]$
- Native-resolution debug outputs in `suite_b_end_to_end/test_01_baseline/debug/`

Specifically check:
1. Is the neck seam (outline) still visible after V13.3.12 extraction improvements?
2. Is the outline originating from the skin side or the garment side?
3. Is there visible colour transition at the V-neck apex (around y≈700)?

The seam origin must be confirmed before the compositor alpha transition is widened.

---

## 6. Status

The neck alpha outline is a **confirmed defect requiring further investigation**. The root cause is identified as a 2–4px boundary band where both garment and skin alphas are partial, combined with garment/skin colour mismatch at the collar junction.

V13.3.12 delivers:
- Native-resolution collar and neck crops for independent human inspection.
- Documented root cause trace.
- Opt-in compositor fix (`v13_3_12` compositor path, not yet default).

V13.3.13 will implement the compositor boundary refinement once human inspection confirms the exact origin.
