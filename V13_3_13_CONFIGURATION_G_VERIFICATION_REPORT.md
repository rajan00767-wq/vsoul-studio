# V13.3.13 — Configuration G Verification Report

> V13.3.13 §2–§4, §7, §11. **Photographic evidence package delivered.**
> Config G produces a credible final composite — and the crops expose a real
> defect that the pixel metrics did not.
> Evidence ZIP: [V13_3_13_configuration_G_evidence.zip](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/V13_3_13_configuration_G_evidence.zip)
> Package: [evidence_package/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/evidence_package/)

---

## 1. §2 — Configuration G checkpoint

| Field | Value |
|---|---|
| Branch | `v13.3-production-stabilization` |
| Commit | `6200009e1b7e60bad51733317e06d056c012c808` |
| Production default | **False** — all flags opt-in |
| Frozen source SHA-256 | `1cdaab9831141cd9…` |
| Normalized source SHA-256 | `a8a232bb3769810e…` |
| Uniform reference SHA-256 | `3f2fd0983da790e8…` |
| Cached candidate SHA-256 | `221851887c7ce199…` |
| Peak torch allocated | 3.424 GB |

Effective parameters for all three experimental modules are recorded in
`configuration_g_checkpoint.json`, read from the modules at runtime so the
record cannot drift from the code. `C:/AI/vsoul-perf` untouched.

---

## 2. §3 — final composites, not masks

Built through the **production compositor** on an identical cached Qwen
candidate for all four configurations.

| Config | accessory px | garment overlap | ownership runtime |
|---|---|---|---|
| legacy | 15,841 | 13,262 | — |
| E | 6,517 | 0 | 2.92 s |
| F | 33,695 | 21,597 | 3.75 s |
| **G** | **30,323** | **18,225** | 3.72 s |

G refinement: 8 regions, 21,004 px contested, **3,372 px reassigned to
garment**, 174 uncertain, **17,130 px protected by hair attachment**.

Comparison sheet: `comparison_sheet.png`. Individual full-resolution composites:
`composite_{legacy,E,F,G}.png`, plus source, reference and raw candidate.

---

## 3. My visual assessment (not a substitute for yours)

**Config G composite is a credible school-ID portrait.** Facial identity, skin
texture, earrings and bindi are preserved; the navy vest and light-blue checked
collar are correctly rendered; the braid runs intact down the right shoulder;
the floral bow is present and recognisable.

**But the crops show a defect the metrics did not.**
`crops/bow_to_dress_boundary__G.png` shows **torn, ragged fragments of the
original pink floral dress bleeding across the navy vest** below and left of the
bow, with hard jagged edges — clearly artefactual, not fabric.

Comparing the two full composites:

- **G** has somewhat less dress bleed in the area immediately below the bow
- **legacy** renders the bow itself marginally cleaner
- **both** show pink dress fragments on the vest near the bow and a speck on the
  right shoulder

So the honest verdict is that **G is not visibly better than legacy on this
case**, despite recovering far more bow pixels. The 18,225 px of garment overlap
is not all genuine bow-on-dress — a substantial part is dress contamination
carried into the composite.

This is precisely why the directive put photographic review ahead of further
numerical optimization. The 1.394× figure looked like progress; the crop shows
the remaining 0.394× includes visible artefacts.

---

## 4. §11 — T04 translation, and a new problem

Config G, cached candidate, shared valid domain:

| Metric | Value |
|---|---|
| Accessory IoU | **0.4817** |
| Accessory px baseline | 29,389 |
| Accessory px T04 | **43,341** |
| Accessory area change | **−47.5% (i.e. a 47% INCREASE)** |
| Hair IoU | 0.9296 |

**Config G is less translation-stable than legacy, not more.** Under a pure
25×20 px shift it claims 47% *more* accessory area, and IoU falls to 0.4817
against legacy's 0.6327.

The mechanism is plausible: watershed seeding depends on distance-transform
maxima, which shift when the subject's pixel phase changes, so a component may
split differently and admit different amounts of dress. Partitioning has
inherited the segmentation instability it was meant to work around.

**This is a regression against Config E and legacy on the translation axis**,
and I am reporting it rather than tuning it away under §1's instruction to stop
optimizing.

---

## 5. §7 — boundary refinement safety concerns

Two issues, both measured and unresolved:

**Fixed 18 px band is not resolution-aware.** `CONTESTED_BAND_PX = 18` is an
absolute pixel width. At 600×768 it covers proportionally more of the subject
than at 800×1024, so refinement behaves differently across the resolution
tests. I have **not** changed it, per the instruction not to tune for PA_04
metrics, but it should become a fraction of face height before any production
use.

**Hair-attachment protection is unconditional and large.** 17,130 px are kept
solely because they are garment-labelled *and* touch dilated hair. The directive
correctly anticipated this: garment can touch a braid. On PA_04 the braid lies
directly on the dress, so this rule protects a wide swathe of dress-adjacent
pixels — and it is a prime suspect for the ragged bleed visible in the crop.

Overlays exported: `overlay_G_hair_attachment_protected.png`,
`overlay_G_uncertain_pixels.png` (174 px), `overlay_G_reassigned_to_garment.png`
(3,372 px).

**Uncertain pixels in compositing**: currently the 174 uncertain pixels are
*excluded* from the accessory mask, so they composite as garment. They are not
given a separate treatment, and that choice is undocumented in the module —
flagged for decision.

---

## 6. §4 — native-resolution crops delivered

11 regions × 5 images (source + 4 configs), no resizing:

`floral_bow`, `bow_to_dress_boundary`, `upper_braid`, `lower_braid`,
`braid_to_bow_attachment`, `jaw_to_neck`, `neck_to_collar`, `left_collar`,
`right_collar`, `vneck_apex`, `bottom_torso_boundary`.

Crop coordinates are recorded in `evidence_metrics.json` so each is traceable.

---

## 7. §6 — recovery ratio interpretation, corrected

I accept the correction. 1.394× is an **area comparison against a mask that is
itself unvalidated**, not an accuracy measurement, and optimizing toward 1.0
would be optimizing toward legacy's own errors.

| Metric | Status |
|---|---|
| Genuine accessory recall | **UNAVAILABLE** — no approved annotation |
| Genuine accessory precision | **UNAVAILABLE** |
| Accessory IoU vs ground truth | **UNAVAILABLE** |
| Original garment contamination | **UNAVAILABLE** (visible in crops, unquantified) |
| Semantic garment-mask overlap | MEASURED: 18,225 px |
| Ambiguous boundary area | MEASURED: 174 px |
| Translation consistency | MEASURED: IoU 0.4817 |

---

## 8. Status

**Configuration G is not production-ready and I do not recommend promoting it.**
Evidence:

- ✅ Recovers the floral bow that Config E destroyed
- ✅ Exact pixel conservation, 7 passing tests
- ✅ Runtime inside target (365 ms + 64 ms)
- ❌ **Visible dress contamination in the composite** — not better than legacy
- ❌ **Translation consistency regressed** (IoU 0.4817 vs legacy 0.6327)
- ❌ Hair-attachment protection over-broad (17,130 px)
- ❌ Band width not resolution-aware
- ❌ `neg_checked_garment` still leaks 870 px

Production default remains legacy. No flags promoted. No further accessory
optimization performed, per §1.

```bash
.venv/Scripts/python.exe -I scripts/record_config_g_checkpoint.py
.venv/Scripts/python.exe scripts/build_v13_3_13_evidence.py   # GPU, ~6 min
```
