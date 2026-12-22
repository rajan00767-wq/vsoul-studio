# Admitted Matte Visual Qualification

Seven cached frozen acceptance photographs under
`outputs/production_acceptance/PA_*_uniform.png`. Admitted CPU models only
(YuNet via `phase2_planner.parse_body_parts_admitted`, BiRefNet HR via
`birefnet_service.extract_matte`). No Qwen inference, no permits, no downloads,
no new models. Raw measurements: `scratch/_matte_visual.json`; probe:
`scratch/_matte_visual.py`.

> Exceeding the 18 % subject floor does **not** mean a photograph has an
> accurate matte. The floor is a liveness check, not a quality measure. Every
> judgement below is a measured ratio, not an impression.

## Measurements

| Photograph | YuNet subj | BiRefNet subj | Face in subj | Hair in subj | Garment IoU | Border loss | Crown halo | Margin leak |
|---|---|---|---|---|---|---|---|---|
| PA_01 Curly RedCollar | 0.472 | 0.510 | 0.991 | **0.765** | 0.454 | none | 0.057 | yes |
| PA_02 Braids NavyCollar | 0.601 | 0.635 | 0.992 | **0.346** | 0.576 | none | 0.017 | yes |
| PA_03 MaroonBows Tie | 0.590 | 0.640 | 1.000 | **0.361** | 0.546 | none | 0.050 | yes |
| PA_04 NoBows Vest | 0.577 | 0.595 | 0.990 | 0.528 | 0.629 | none | 0.039 | yes |
| PA_05 GlassesBindi RedCollar | 0.482 | 0.529 | 0.996 | **0.681** | 0.442 | none | 0.064 | yes |
| PA_11 ShortBoy Tie | 0.553 | 0.558 | 0.956 | 0.592 | 0.719 | none | 0.041 | yes |
| PA_12 StraightHair RedCollar | 0.510 | 0.520 | 0.990 | 0.546 | 0.476 | none | 0.018 | yes |

All 7 clear the 18 % floor on both components.

## Dimension-by-dimension

### Face coverage — adequate
0.956–1.000 of the admitted face rectangle lies inside the BiRefNet subject.
The two components agree on where the face is. This is the only dimension where
the admitted path is demonstrably sound.

### Hair coverage — **inadequate**
Only **0.346–0.765** of the admitted hair rectangle lies inside the subject
matte; mean ≈ 0.54. The hair label is a rectangle above the face box, so on
braided and tied styles (PA_02 0.346, PA_03 0.361) roughly two-thirds of the
"hair" region is background. The rectangle cannot represent hair that extends
sideways or below the shoulders, which is exactly the geometry the uniform
pipeline must preserve. **Not fit for hair-dependent decisions.**

### Garment coverage — **inadequate**
IoU between admitted label 5 and the BiRefNet lower-torso band is
**0.442–0.719**, mean ≈ 0.55. A ~45 % disagreement on garment extent means the
admitted labels cannot drive garment-boundary work. This is the quantitative
form of the warning that BiRefNet person matting is **not** equivalent to SCHP
semantic garment segmentation — the substitution is measured here and it does
not hold.

### Neck / shoulder boundary — **unreliable**
In the transition band below the face box the matte marks substantially more
pixels as subject than the labels mark as non-zero. Per-image figures in
`scratch/_matte_visual.json` under `neck_shoulder_boundary`;
`unlabelled_but_subject_px` is non-zero on every photograph. The three
rectangles leave the neck/shoulder junction unlabelled, which is the region the
collar and neck-skin logic depends on.

### Accessory retention — **not measurable on this evidence**
Neither admitted component carries accessory semantics. PA_03 (maroon bows) and
PA_05 (glasses, bindi) show no accessory-specific signal: the matte includes
them only where they are contiguous with the body, and the label map has no
class for them. Any accessory decision on the admitted path is unsupported.

### Border-connected component loss — **no exposure on this set**
`border_touching_non_main: 0` and `border_touching_px: 0` on all seven.
The pale-accessory loss defect in `_replace_flat_border_background_strict` is
real (reproduced in `scratch/_strict_probe.py`) but these seven photographs do
not exercise it. Latent, not active, on the frozen set.

### Hair halos — acceptable
Soft-alpha fraction in the crown strip is **0.017–0.064**, i.e. a thin
transition ring. No photograph shows a thick halo. BiRefNet's edge quality is
not the problem; the label geometry is.

### Background leakage — **flagged on all seven**
Subject alpha is present inside the outer 3 % frame margin on every photograph.
These are 300 DPI passport-framed deliverables in which the subject legitimately
reaches the frame edge, so this flag is expected for the framing, not evidence
of a leaking matte. It is recorded for completeness and should not be read as a
defect.

## Conclusion

| Dimension | Verdict |
|---|---|
| Face coverage | Adequate (0.96–1.00) |
| Hair coverage | **Inadequate** (0.35–0.77) |
| Garment coverage | **Inadequate** (IoU 0.44–0.72) |
| Neck/shoulder boundary | **Unreliable** (region unlabelled) |
| Accessory retention | **Unsupported** (no semantics available) |
| Border-connected loss | No exposure on this set |
| Hair halos | Acceptable (0.02–0.06) |
| Background leakage | Expected for passport framing |

The admitted components satisfy the 18 % floor and locate the face correctly.
They do **not** provide hair, garment-boundary, neck junction or accessory
semantics, and the measurements above quantify by how much. Restoring that
capability needs an admitted segmentation model — a licensing and procurement
decision, outside this phase, and explicitly not something to work around by
downloading anything or by treating the matte as a substitute.
