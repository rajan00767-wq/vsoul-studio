# V13.3.13 — Annotation Review Report

> V13.3.13 §5. **The annotation package was built and is NOT fit for use as
> ground truth.** I am reporting it as failed rather than submitting it for
> approval.
> Output: [annotations/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/annotations/)

---

## 1. What was built

`scripts/build_v13_3_13_annotations.py` produces evaluation-only masks for
every region §5 lists: bow knot, bow loops, ribbon tails, complete bow,
legitimate gaps, upper braid, lower braid, scalp hair, original dress, exposed
skin, background, ambiguous.

Derivation satisfies the independence requirement: seeds were placed by
**visually inspecting the source photograph** at native resolution, and regions
grown using **only source LAB colour, local saturation density and local colour
variance**. The script imports no pipeline module and reads no SCHP, BiSeNet,
BiRefNet, legacy or Configuration H output. Outputs include individual binary
masks, a colour-coded overlay, a transparent overlay, native-resolution crops
and a manifest with seed coordinates and the coordinate-space mapping.

---

## 2. Why it is not usable

| Region | px | Assessment |
|---|---|---|
| **bow_complete** | **4,411** | ❌ **Far too small.** Visual check shows the bow almost entirely unlabelled |
| bow_knot | 44 | ❌ Essentially nothing |
| ribbon_tails | 89 | ❌ Essentially nothing |
| legitimate_gaps | 23 | ❌ Meaningless at this scale |
| original_dress | 61,044 | ❌ Covers only part of the garment; leaks onto the chest |
| exposed_skin | 113,839 | ❌ Bleeds over the jaw and lower face |
| background | 297,687 | ◐ Plausible |
| braid upper + lower | 28,166 | ◐ Roughly plausible |

The decisive check is the crop: `crops/bow_region__annotated.png` shows the bow
**essentially unlabelled**, with the one magenta region sitting *beside* the bow
rather than on it.

**The bow is the single region this annotation exists to measure.** An
annotation that cannot delineate it is worthless for adjudicating the 8,302 px
versus 13,594 px bow-coverage question, which is the reason §5 was raised.

---

## 3. First attempt, and the failure mode

My first version was worse: unbounded region growth let colour similarity
propagate across the whole frame, producing **403,015 px of "dress"** and
**19 px of "background"** — the dress label had flooded the backdrop and the
neck. The pale dress ground and the pale studio backdrop are genuinely similar
in LAB, and they touch at the shoulders, so connectivity did not stop it.

Bounding growth to a radius around each seed, adding seeds, tightening
tolerances and claiming background first fixed the flood (dress 403,015 →
61,044; background 19 → 297,687). It did **not** fix the bow.

---

## 4. Why the bow resists this method

Seeded region-growing assumes a region is locally homogeneous in the chosen
features. **The bow is the opposite**: a dense multicolour print whose
magenta, blue, yellow and white areas differ from each other far more than the
bow differs from the dress. Any tolerance wide enough to span the bow's own
internal variation is also wide enough to absorb the dress beside it; any
tolerance tight enough to exclude the dress captures only a fragment of one
colour patch.

This is the same obstacle the pipeline faces, stated in §4 of the previous
directive: *bow and dress share colours, so colour similarity cannot be the
primary ownership decision.* My annotation method made colour similarity the
**only** decision, so it was never going to separate them.

---

## 5. What a usable annotation needs

The bow must be delineated by **boundary tracing**, not colour grouping — the
ornament has a continuous outline around knot and loops that a human eye reads
instantly and a colour test cannot. Realistic options:

1. **Hand-drawn polygon** around the bow outline, knot, each loop and each
   ribbon tail, with interior braid gaps marked as holes. This is the normal
   way such ground truth is produced, and it is what "annotated directly from
   the photograph" ordinarily means.
2. **Interactive segmentation** with a human in the loop, which is also hand
   annotation with assistance.

Both require a person to draw on the image. I can prepare the exact tooling —
a labelled grid, zoomed panels, a polygon-to-mask converter, and the manifest
schema already written — but I cannot substitute an algorithm for the human
judgement §5 is asking for, and the attempt above shows why pretending
otherwise produces a mask that looks like ground truth and is not.

---

## 6. Status

- Package **built and exported**, clearly marked `PROVISIONAL`.
- **Not submitted for approval** — it would not survive inspection, and
  approving it would embed a bad reference into every later measurement.
- The bow-coverage question (8,302 vs 13,594 px) therefore remains
  **UNAVAILABLE**, as do accessory precision, recall and IoU.
- Script and outputs are committed so the failure is auditable and the tooling
  is reusable once real annotation exists.

```bash
.venv/Scripts/python.exe -I scripts/build_v13_3_13_annotations.py   # CPU, seconds
```
