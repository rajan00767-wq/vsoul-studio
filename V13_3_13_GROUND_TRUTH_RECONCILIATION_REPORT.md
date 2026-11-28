# V13.3.13 — Ground Truth Reconciliation Report

> V13.3.13 §4–§5. Audits the 15,841 → 5,929 px reduction and interrogates the
> "zero garment overlap" result, after source verification confirmed PA_04 does
> carry a floral bow.
> **Both answers are bad for Configuration E, and both are reported in full.**
> Evidence: [removal_audit/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/removal_audit/)

---

## 1. §4 — Configuration E destroyed the floral bow

Bow ROI accounting (ROI = y 700–980, x 520–720, read off the verified
photograph and used **only** to label evidence, never supplied to inference):

| Quantity | Pixels |
|---|---|
| Legacy accessory in bow ROI | **13,594** |
| **Configuration E accessory in bow ROI** | **316** |
| **Removed from bow ROI** | **13,512** |
| Candidates in ROI | 22,070 |
| Rejected in ROI | 21,491 |

Visual confirmation is unambiguous. `crop_bow_roi_legacy.png` shows the complete
multicoloured floral bow. `crop_bow_roi_expE.png` is essentially black — a few
scattered fragments.

**Configuration E deleted the genuine accessory.** My previous report described
this as removing contamination. It was removing the bow.

Classification of all 9,912 removed pixels:

| Fate of removed pixel | Pixels |
|---|---|
| Explicitly rejected by ownership | 13,744 |
| Was a candidate, then dropped | 13,801 |
| Reclassified as hair | 6,665 |
| Never became a candidate | 1,894 |
| Inside semantic garment mask | **13,262** |
| Outside semantic garment mask | 2,433 |

(Categories overlap; a pixel can be both rejected and inside garment.)

---

## 2. §5 — "zero garment overlap" was a veto artefact, not a measurement

The directive asked which of four mechanisms produced zero overlap. The
measurement answers it decisively:

| Quantity | Value |
|---|---|
| Candidates inside semantic garment | **46,638 px** |
| Rejected inside semantic garment | 44,421 px |
| Accepted accessory inside garment | **0 px** |
| Accepted components with *any* garment overlap | **0 of 13** |
| Max component garment-overlap fraction | **0.0000** |

Not one accepted component retains a single garment-labelled pixel, out of
46,638 candidates that were inside the garment mask. A genuine independent
ownership measure would not produce exactly zero across 13 components.

**This is a hard veto on semantic garment membership**, exactly what §5
prohibits. Zero overlap was never evidence of clean ownership; it was the
signature of the bug.

---

## 3. Root cause, traced stage by stage

| Stage | Bow ROI pixels surviving |
|---|---|
| ROI area | 56,000 |
| In BiRefNet foreground | 52,541 |
| In `garment_high` (SCHP calls the bow clothing) | 24,346 |
| In `hair_high` | 15,635 |
| Candidates after discovery | **22,070** |
| Final accessory | **316** |

So after the discovery fix below, **the bow survives discovery** (22,070
candidates). It dies at **ownership**, for a reason the audit makes plain:

```
component area=42,454  roi_px=21,406  score=-0.240  REJECTED  rgb=(222,166,139)
  touches_hair       +1.000     garment_continuity  -0.383
  inside_hair_band   +0.125     deep_in_garment     -0.491
  uncertain_semantics+0.405     medial_torso        -1.200
  rgb_boundary       +0.700     lattice_membership  -1.000
  off_hair_extension +0.438     pattern_continuity   0.000
```

**The bow and the dress merged into a single 42,454 px component.** Ownership
then scored that blob as one object — and as a blob spanning the torso it is
correctly medial, correctly lattice-like, correctly garment-continuous. It was
rejected at −0.240, taking the bow with it.

This is the *same class of bug* I fixed earlier for hair (the hair mass merging
with every accessory), reappearing on the garment side. Component granularity,
not cue weighting, is the defect: **no scoring of a merged bow+dress blob can be
correct, because the blob has no single owner.**

Both cues doing the damage are ones I added. `lattice_membership` (−1.0) fires
because the dress is a floral print on a lattice; it is measuring the dress and
charging the bow for it.

---

## 4. Fixes applied so far, and their measured effect

Semantic garment membership is no longer an unconditional veto at discovery:

- `Evidence.garment_contested` — garment-labelled foreground within reach of
  hair, where an accessory on clothing legitimately lands
- discovery now considers `foreground | garment_contested`
- boundary refinement no longer strips contested pixels a component won on
  evidence
- `garment_continuity` charges contested overlap at reduced weight (0.35×)
  rather than zero — discounting it entirely excused a checked shirt's own
  squares and both checked negatives leaked again (measured)

Measured effect on the 22 fixtures:

| Config | recall | IoU | positives | negatives clean | leak |
|---|---|---|---|---|---|
| before veto fix | 0.9966 | 0.9907 | 11/11 | 11/11 | 202 px |
| **after veto fix** | 0.9966 | 0.9880 | **11/11** | **10/11** | 1,178 px |

`neg_checked_shirt` returned to 0 px; **`neg_checked_garment` still leaks
870 px**. And on PA_04 the bow is still at 316 px, because the fix addressed
discovery while the failure is at ownership.

**Configuration E is not fixed.** It is better understood.

---

## 5. What I am not doing

- **Not claiming the bow is recovered.** It is not.
- **Not tuning weights** until the merged component is split. Any weight that
  makes a bow+dress blob score positive would admit dresses everywhere.
- **Not promoting Configuration E.** Production default remains legacy, which
  on this case is materially better: legacy captures the bow, E destroys it.
- **Not disabling any validation gate** (§9).

---

## 6. Corrected status of PA_04 metrics (§9)

| Metric | Status |
|---|---|
| `accessory_under_recovery` | **UNAVAILABLE** — no approved annotation |
| `accessory_area_loss` | **UNAVAILABLE** |
| Braid continuity | **UNAVAILABLE** — definition disputed, §7 |
| Original garment contamination | **UNAVAILABLE** |
| Legacy-mask *consistency* (translation IoU) | MEASURED: legacy 0.6327, Config E 0.3661 |

Unavailable is reported as unavailable, never as a measured pass.

---

## 7. The actual next step

The merged-component problem must be solved before any ownership tuning is
meaningful. The bow and dress are separable by evidence that exists:

- the bow has a **closed boundary** against the dress, visible in
  `crop_bow_roi_source.png`
- the bow is **attached to the braid**; the dress is not
- the bow's pattern **stops** at its boundary while the dress's continues — the
  cue already implemented, which cannot fire while they are one component

Splitting candidates at strong internal boundaries before ownership, rather
than scoring merged blobs, is the fix. That is new work, and I am reporting the
diagnosis rather than rushing an implementation that would need the same
scrutiny.

Provisional annotation overlays (§3) remain required, and until they are
approved I will not assert which pixels are bow versus dress.
