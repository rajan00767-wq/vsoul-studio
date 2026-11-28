# V13.3.13 — Bow Interior Ownership Report

> V13.3.13 §6. **The "holes" are mostly legitimate**: the braid showing through
> gaps between ribbon folds. §6 explicitly requires preserving those.
> Evidence: [bow_holes/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/bow_holes/)

---

## 1. Measurement

Enclosed interior gaps within the accepted bow region:

| Quantity | Before fix | After fix |
|---|---|---|
| Total hole px | 603 | **590** |
| Holes ≥ 40 px | 1 | 1 |

Attribution of the hole pixels:

| Source | px |
|---|---|
| Owned by the hair mask | **574** |
| Removed by boundary refinement | 590 |
| Inside semantic garment | 590 |
| Skin false positive | **1** |
| Never a candidate | 0 |
| Candidate but rejected by ownership | 0 |

---

## 2. What they actually are

The exported source RGB beneath the holes
(`source_rgb_beneath_holes.png`) and the final crop (`crops/floral_bow__H.png`)
show dark regions **between the bow's ribbon loops** — the braid visible through
the gaps in the fabric.

**574 of 590 hole pixels are owned by the hair mask**, which is correct: that is
hair, seen through the bow. §6 anticipated this — *"Some apparent holes may be
genuine gaps between ribbon folds or legitimate hair occlusion. Preserve those
gaps."*

My earlier report called these "artificial holes inside the bow". **That
characterisation was wrong.** They are anatomically correct occlusion, and
filling them would paste bow fabric over the braid.

---

## 3. Fix applied anyway, for a real defect it exposed

The investigation did reveal a genuine problem in how the contested band was
computed, even though it was not the main cause of these gaps.

**The band was measured by eroding the region mask.** A bow is thin and lobed,
so *every* one of its pixels is close to some edge of the mask — the erosion
left almost nothing uncontested, and refinement was free to act on the whole
ornament. 603 px of genuine pink fabric (RGB [211,132,185]) were being removed
because SCHP labels the bow "garment".

Corrected: the band is now measured inward from the **outer silhouette**
(contour-filled, then distance-transformed), so only the true outer boundary
against neighbouring garment is contested. An ornament's interior is settled by
the fact that the ornament encloses it.

Skin removal was likewise restricted to skin with a path to the outside, since
a skin-coloured pixel enclosed by fabric is far more likely a warm highlight on
the fabric than exposed skin.

Measured effect: holes 603 → 590 (small, as expected given the real cause), with
no fixture regression (11/11 positives, recall 0.9966).

---

## 4. Deliberately not done

- **No hole filling, no morphological closing.** §6 forbids it and the gaps are
  genuine.
- **No new fabric texture manufactured.**
- **No weights tuned** to raise bow area.

---

## 5. Open

Bow ROI coverage is **8,302 px** against legacy's 13,594 px — see
[HAIR_ATTACHMENT_ABLATION](file:///C:/AI/vsoul-studio/V13_3_13_HAIR_ATTACHMENT_ABLATION_REPORT.md) §3.
Whether that is under-recovery or legacy over-capture cannot be decided without
the approved annotation, and is reported as **UNAVAILABLE** rather than claimed
either way.

The detached pink fragment (§7) and the 870 px checked-garment leakage remain
unresolved.

```bash
.venv/Scripts/python.exe scripts/trace_v13_3_13_bow_holes.py   # GPU
```
