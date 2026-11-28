# V13.3.13 — Visual Defect Root Cause Report

> V13.3.13 §3–§5. **The skin patch is fixed.** Root cause traced to an actual
> module and operation, not inferred.
> **I failed to report this defect.** I called the Config G composite "credible"
> and did not identify the skin patch. You found it. That is recorded in §1.
> Evidence: [skin_patch/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/skin_patch/)

---

## 1. My reporting failure

In `V13_3_13_CONFIGURATION_G_VERIFICATION_REPORT.md` I wrote that the Config G
composite was "a credible school-ID portrait" and listed only dress-fragment
bleed as a defect. I examined the bow crop and the full composite but **did not
examine the collar crops**, where the skin patch is plainly visible.

The defect was in the evidence package I built. I did not look at my own
exports carefully enough before characterising the result.

---

## 2. Root cause — traced, not assumed

The §3 instruction not to assume a cause was warranted: my initial hypothesis
(dress contamination) was wrong, and so was my first measurement.

### Measurement error I made first

My initial skin detector used YCrCb **chroma only**, which put dark brown hair
(Cr≈138, Cb≈120) inside the skin range. It reported 52.6% of the hair mask as
"skin" and pointed at the hair mask as the culprit. **Skin requires luminance
too** — real skin here is Y>90, the braid is Y<70. Corrected detector validated
against known regions: cheek 1.000, braid 0.039, chest 0.988.

### The actual cause

With a correct detector, the defect localises to a single blob that **legacy
does not have**:

```
blob area = 4,727 px   bbox y[790..923] x[439..552]
  source RGB median [216, 156, 124]   <- exposed chest skin
  raw candidate     [ 32,  35,  58]   <- navy vest, correctly generated
  Config G output   [214, 154, 123]   <- SOURCE SKIN pasted over the vest
  legacy output     [ 86,  89,  96]

  in Config G accessory mask : 4,695 / 4,727   (99.3%)
  in legacy accessory mask   :   895
  matches SOURCE exactly     : 4,343
  matches RAW candidate      :     0
```

**Configuration G's accessory mask claimed 4,695 px of bare chest skin.**
Accessories merge into the protected identity layer, so the compositor
faithfully pasted original source skin over the correctly-generated uniform.

**Responsible module and operation**: `accessory_discovery.py` — candidate
discovery and ownership scoring contained **no skin evidence whatsoever**. The
face and neck masks do not cover exposed chest, so that skin was eligible for
candidacy, and watershed partitioning then isolated a smooth skin subregion
that scored well on boundary strength and hair proximity.

The compositor, registration and layer ordering are **not** at fault.

---

## 3. Fixes applied

**1. Skin evidence added (§4)** — `build_evidence` now computes a skin mask
independent of the face/neck labels. Skin is excluded from candidacy, and a
`skin_content` cue at weight **−3.0** dominates: a region that is mostly skin
cannot be an ornament however well it scores otherwise.

**2. Hair-attachment protection made evidence-based (§5)** — the unconditional
override protected **17,130 of 21,004 contested px (81.56%)**. It now requires
attachment **and** corroboration (still accessory-leaning by distance, or lying
on a genuine boundary ridge), and never protects bare skin.

**3. Skin actively removed in refinement** — the one operation permitted outside
the contested band, because the defect is interior rather than edge.

### A second measurement error, caught by the fixtures

My first skin bounds (`Cr≥135, Cb≤130`) also matched **white fabric**: a bow's
white check squares (252,240,230 → Cr 135, Cb 121) and a white ribbon
(246,246,242 → Cr 128, Cb 126). This deleted **69% of `pos_checked_bow`** and
dropped fixture recall 0.9966 → 0.9330.

Tightened on measured samples — real skin sits at Cr 150–164 / Cb 99–109, whites
at Cr≤135 / Cb≥120 — to `Y 90–225, Cr 142–175, Cb 85–118`. Fixtures fully
restored to 0.9966 recall, 11/11 positives.

---

## 4. Measured effect

| Metric | Config G (pre-fix) | **Config H** | Legacy |
|---|---|---|---|
| Accessory px | 30,323 | **15,505** | 15,841 |
| **Garment overlap** | 18,225 | **6,806** | 13,262 |
| Hair-protected px | 17,130 | **6,759** | — |
| Uncertain px | 174 | **1** | — |
| **T04 accessory IoU** | 0.4817 | **0.5966** | 0.6327 |
| T04 area change | **−47.5%** | **−5.0%** | — |
| Fixture recall | 0.9966 | **0.9966** | — |
| Fixture positives | 11/11 | **11/11** | — |

The §10 translation regression substantially corrected itself: area change fell
from +47.5% to +5.0%, and IoU recovered from 0.4817 to 0.5966 — still slightly
below legacy's 0.6327.

---

## 5. Visual verification

`crops/right_collar__H.png` — **the skin patch is gone.** Collar and vest are
intact where the skin wedge previously tore through them.

`crops/bow_to_dress_boundary__H.png` — **the ragged dress bleed is gone.** The
vest is clean navy and the collar is uninterrupted.

Pre-fix evidence preserved as `composite_G_prefix_6200009.png` and
`mask_G_prefix_6200009.png` for comparison.

### Defects still visible, not claimed fixed

- **Holes inside the floral bow** — incorrect interior ownership within
  accepted watershed subregions (§7)
- **A detached pink fragment** at lower right of the bow
- Neck outline, V-neck transition and collar occlusion (§8, §9) **not yet
  addressed**

**This is not an accepted deliverable.** §17's criteria are partially met: no
skin patch, no ragged dress bleed, braid continuous, face preserved; but the bow
is not yet complete and the neck work is outstanding.

---

## 6. Status

Experimental, off by default. `C:/AI/vsoul-perf` untouched. No extra models, no
diffusion passes. Regression check: same two known-failing tests
(`neg_checked_garment`, 870 px), no new breakages.

```bash
.venv/Scripts/python.exe scripts/trace_v13_3_13_skin_patch.py   # GPU
.venv/Scripts/python.exe scripts/build_v13_3_13_evidence.py     # GPU, ~6 min
```
