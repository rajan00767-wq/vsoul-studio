# V13.3.13 — Collar Accounting Report

> V13.3.13 §2–§3, §5. **Both arithmetic inconsistencies were real.** They
> exposed three further measurement errors, all mine, all producing wrong
> numbers in *both* directions.
> Final: completeness **0.8611**, validator **PASSES**, all conservation
> identities hold, original dress contamination **16 px**.
> Data: [collar_accounting.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/collar/collar_accounting.json)

---

## 1. §2 — the two inconsistencies you found

You observed that `112,245 − 83,808 = 28,437` against a reported 29,668
(off by 1,231), and that `83,808 / 112,245 = 0.7467` against a reported 0.7357.

**Cause**: my masks were not complementary on a single domain. `observed` was
computed over `registered_collar` while `completeness` divided by
`expected_visible`, so pixels observed *under legitimate occlusion* were counted
in neither identity. The two figures came from overlapping but different
domains.

**Fix**: every quantity is now derived from the single `registered_collar`
domain, with conservation asserted in code:

| Identity | Holds |
|---|---|
| `legitimate_occlusion + expected_visible = registered_collar` | ✅ |
| `observed_visible + interrupted = expected_visible` | ✅ |
| `numerator / denominator = completeness` | ✅ |

---

## 2. §3 — semantic "clothing" was not sufficient

You were right that a clothing-classified pixel need not be the *replacement*
garment. Observation now combines semantics with **compositor RGB provenance**:
a pixel counts as replacement garment when the composite renders clothing there
**and** is closer to the registered candidate than to retained source. Mixed
boundary pixels are handled explicitly rather than silently dropped.

---

## 3. Three further errors this exposed — in both directions

### 3.1 The floral bow was counted as contamination (over-reporting)

Classifying "clothing AND retained source" as original dress labelled the
**correctly preserved floral bow** as contamination: **6,718 px**, clearly
visible as a bow-shaped blob in the overlay. The bow *is* retained source and
*is* clothing to SCHP.

Corrected to exclude genuine accessories, hair and authentic head/neck.
Contamination fell **6,718 → 16 px**.

### 3.2 Legitimately occluded collar counted as interrupted (under-reporting)

The observation test excluded retained source wholesale, so collar behind the
bow registered as interrupted. Corrected by observing only within
`expected_visible`, which already excludes legitimate occluders.

### 3.3 The collar mask extended into empty background (the big one)

**31,302 of 40,322 "interrupted" pixels were plain background** — two blobs of
16,448 px and 13,539 px at the left and right frame edges, RGB (211,211,211),
*outside the subject's shoulders*.

The candidate's garment mask, warped into source coordinates, extends past the
body. Expecting collar to render where there is no person is a mask-domain
error.

Corrected by clipping `registered_collar` to the BiRefNet subject matte.

---

## 4. Final accounting

| Quantity | Value |
|---|---|
| Registered collar (subject-clipped) | 94,089 px |
| Legitimate occlusion (braid + bow) | 14,065 px |
| **Expected visible** | **80,024 px** |
| **Observed visible** | **68,910 px** |
| Interrupted | 11,114 px |
| Observed outside expected | 348 px |
| **Completeness** | **0.8611** |
| **Validator** | **PASSED** |

### §5 remaining original content

| Source | px |
|---|---|
| **Original dress in collar** | **16** |
| Original skin in collar | 1,428 |

The 1,428 skin pixels sit at the neck–collar boundary and are **mixed boundary
pixels**, not a contaminating patch — consistent with the 1 px residual pale
outline measured in the neck report.

**Visual confirmation**: `acct_crop.png` shows green across both collar sides,
the V-neck apex and the vest, with the bow correctly excluded as a legitimate
occluder and no contamination blob.

---

## 5. Honest note on the progression

Reported completeness across this work: 0.4792 → 0.6156 → 0.7357 → 0.6408 →
**0.8611**. **Every one of those changes was a measurement fix, not a pipeline
change.** The 0.7357 I previously reported as a pass was wrong, and so was the
0.6408 that briefly replaced it.

Four separate measurement errors were found only by rendering the overlay and
looking at it. I should be doing that before reporting a number, not after
being challenged on the arithmetic.

---

## 6. Open

- `apex_alignment` and `anchor_residual` remain **UNAVAILABLE** (§4) — the
  registrar's opening and landmark evidence is not yet wired through. The
  result is therefore **partial validation**.
- The ±1.15 face-width / 0.60 face-height band is **not yet validated across
  garment styles**, and must not become a PA_04-specific workaround.
- The 870 px checked-garment fixture leak and the detached pink fragment remain
  unresolved.

```bash
.venv/Scripts/python.exe scripts/audit_v13_3_13_collar_accounting.py   # GPU
```
