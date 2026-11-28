# V13.3.13 — PA_04 Source Verification Report

> V13.3.13 §1–§2. **Your correction is right and my prior conclusion was wrong.**
> PA_04 contains a multicoloured floral bow tied to a long lateral braid.
> Evidence: [source_verification/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/source_verification/)

---

## 1. Correction

`V13_3_13_INTEGRATION_REPORT.md` §3 claimed PA_04 has no hair accessory and that
the 15,841 legacy "accessory" pixels are the subject's pink dress.

**That is false.** I verified it by opening the photograph, which I should have
done before writing the claim rather than after.

The source shows a girl with a long lateral braid over her right shoulder,
tied with a **multicoloured floral fabric bow** — pink, blue, yellow and white
on a white ground — sitting at roughly x 540–700, y 730–950. The 11,193 px
component I identified as "largest component … pink dress" **is that bow.**

Native-resolution crops are exported as
`crop_largest_component.png` and `crop_disputed_lower.png`; both show the bow
unambiguously.

---

## 2. Why my reasoning failed

Every individual observation was correct. The inference was not.

| My observation | Why it did not support the conclusion |
|---|---|
| Case named `PA_04_NoBows_Vest`, category "No accessories" | The identifier is **not photographic ground truth**. The image plainly contradicts it. |
| Pixels at y 492–1023, lower torso to frame edge | A **long lateral braid** legitimately extends across the torso to the bottom boundary, and its bow travels with it. |
| Median RGB [191, 125, 153] — pink | The bow is a **floral print containing pink**, and the dress is also a pink floral print. **Colour similarity cannot distinguish ownership here** — the two genuinely share a palette. |
| 84% inside the garment mask | The bow **rests on the dress**, so SCHP labels those pixels as clothing. Semantic garment membership is not ownership. |

Three weak cues pointing the same way produced a confident wrong answer. Each
was individually consistent with the opposite conclusion, and I did not look at
the image that would have settled it in one step.

This is exactly the failure mode my own earlier reports warned about — I wrote
in the canonical-segmentation report that an anchor can "re-express the
instability rather than remove it", then anchored a ground-truth claim on three
correlated proxies.

---

## 3. Source provenance — chain verified intact

| Image | Dimensions | SHA-256 (first 16) |
|---|---|---|
| Frozen case source `T016-T020/no_bows.png` | 1199×1312 | `1cdaab9831141cd9` |
| Debug `01_original_upload.png` | 1199×1312 | `e4d43782c6ce841e` |
| Debug `01_original_source.png` | 1199×1312 | `e4d43782c6ce841e` |
| **Integration source** `02_normalized_source.png` | **800×1024** | `a8a232bb3769810e` |
| Frozen reference `REF004_vest.png` | 1145×1374 | `3f2fd0983da790e8` |
| Cached raw candidate | 800×1024 | `221851887c7ce199` |
| Delivered `PA_04_NoBows_Vest_uniform.png` | 800×1024 | `44284dd4eedc17c7` |

**No wrong source was loaded.** The integration experiment used
`02_normalized_source.png`, the pipeline's aspect-normalised 800×1024 render of
the frozen 1199×1312 upload. The hash differs from the frozen file because it is
a different-resolution render, not a different photograph — confirmed visually.

The upload and the frozen case source have different hashes but identical
dimensions; both depict the same subject. The upload is the copy the pipeline
ingested.

**The case identifier is misleading**, not the data. `PA_04_NoBows_Vest` and its
category "No accessories, vest uniform" describe a subject who demonstrably
wears a floral bow. I have **not** renamed or modified the frozen case, per §2.
Recommend correcting the label under separate authorization, since six other
frozen cases reference the same table.

---

## 4. What this invalidates in my previous reports

| Claim | Status |
|---|---|
| "PA_04 has no hair accessory" | ❌ **Retracted** |
| "The 15,841 px are the original pink dress" | ❌ **Retracted** — they contain the genuine bow |
| "The 34.5% T04 accessory loss is measured against contamination" | ❌ **Retracted** — it is, at least partly, genuine bow loss |
| "`accessory_under_recovery` rewards garment leakage for PA_04" | ❌ **Retracted** |
| "Config E's zero garment overlap is a clean result" | ⚠️ **Now suspect** — see below |
| Config E synthetic results (11/11, IoU 0.9907) | ✅ Unaffected — those fixtures have true ground truth |
| Pattern-aware seam detection 12/12 | ✅ Unaffected — independent of PA_04 |
| Texture evidence, 653→0 and 749→0 px | ✅ Unaffected — synthetic fixtures |

**The most serious consequence**: Configuration E reduced the accessory mask
from 15,841 px to 5,929 px with **zero** garment overlap. Since the bow rests on
the dress and SCHP labels it clothing, "zero garment overlap" may mean Config E
**deleted the genuine floral bow**, not that it cleaned up contamination.

That is the opposite of the outcome I reported, and it is now the highest
priority item. §4 and §5 of your directive — auditing the 9,912 removed pixels
and interrogating the zero-overlap result — are exactly the right questions.

---

## 5. Immediate implications for the work

1. **No garment-membership veto.** If the bow is labelled clothing by SCHP, any
   rule that rejects garment-labelled pixels will delete it. Config E's
   `garment_continuity` and `garment_colour_match` cues are now prime suspects,
   and `pattern_continuity` may be actively harmful here: the bow is a floral
   print resting on a floral dress, so its texture **does** partly continue into
   its surroundings. The very cue that fixed the checked-shirt fixture may
   remove this bow.
2. **Colour cannot separate them.** Bow and dress share a pink floral palette.
   Ownership must come from boundary, structure and braid attachment.
3. **Ground truth is required before any accuracy claim.** I will not assert
   again which pixels are bow versus dress without a human-approved annotation.

---

## 6. Next steps (§3–§5)

1. Build provisional annotation overlays for scalp hair, upper braid, lower
   braid, floral bow and ribbon, original dress, neck/skin, earrings,
   background, ambiguous boundary — for **your approval**, isolated to
   evaluation, never used during inference.
2. Audit the 15,841 → 5,929 reduction pixel-by-pixel with all requested
   evidence exports.
3. Determine whether Config E's zero garment overlap is measured ownership or a
   subtraction artefact.

Until that annotation exists, every PA_04 accessory metric is reported
**UNAVAILABLE** rather than passed or failed, per §9.
