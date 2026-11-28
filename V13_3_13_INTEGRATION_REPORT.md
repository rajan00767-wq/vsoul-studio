# V13.3.13 — Integration Report

> V13.3.13 §2. Configuration E integrated behind an experimental flag and
> compared against legacy extraction on **real** PA_04 images.
>
> [!CAUTION]
> **§3 of this report is RETRACTED.** It claimed PA_04 has no hair accessory and
> that the 15,841 legacy pixels are the subject's pink dress. **That is false.**
> The photograph contains a multicoloured floral bow tied to a long lateral
> braid. See [PA04_SOURCE_VERIFICATION](file:///C:/AI/vsoul-studio/V13_3_13_PA04_SOURCE_VERIFICATION_REPORT.md).
>
> The corrected finding is the opposite of what §3 claimed: **Configuration E
> destroyed the genuine bow** (13,594 px → 316 px in the bow region), and its
> "zero garment overlap" is a **hard veto artefact**, not clean ownership —
> 46,638 candidates inside the garment mask, 0 accepted, across 13 components.
> See [GROUND_TRUTH_RECONCILIATION](file:///C:/AI/vsoul-studio/V13_3_13_GROUND_TRUTH_RECONCILIATION_REPORT.md).
>
> §1, §2, §5 and §6 of this report remain valid. §4's observations about
> candidate volume and braid gaps also stand.
> Harness: [run_v13_3_13_integration.py](file:///C:/AI/vsoul-studio/scripts/run_v13_3_13_integration.py)
> Data: [integration_results.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/integration/integration_results.json)

---

## 1. What was integrated

`accessory_discovery.py` + `texture_evidence.py` are now reachable from the real
`IdentityExtractor.extract()` path, gated by explicit opt-in:

- `UNIFORM_SWAP_EXPERIMENTAL_ACCESSORY_DISCOVERY=1`, or
- `parse_data["experimental_accessory_discovery"] = True` (per-call, no global
  state)

**Production default is unchanged.** With the flag off, the legacy result is
delivered untouched.

Per §2's requirements:

| Requirement | Implementation |
|---|---|
| Use existing SCHP probabilities | ✅ `semantic_parser` now surfaces `schp_hair_prob` / `schp_clothing_prob`, which `schp_service` **already computed on every call** and silently discarded. Confirmed live: `schp_probabilities_used: true` in all four runs |
| BiSeNet hard labels only | ✅ No probabilities fabricated; BiSeNet exposes none |
| BiRefNet as foreground support | ✅ Never used as ownership |
| No duplicated segmentation inference | ✅ Consumes the existing parse; peak VRAM identical at 1.142 GB across all runs |
| Remove the legacy vibrant bypass | ✅ The experimental path **replaces** the legacy mask rather than unioning, so the bypass cannot re-enter |
| No silent overwrite by later stages | ✅ Legacy mask retained separately as `diagnostic_masks["legacy_accessory_mask"]` |
| Export execution-path evidence | ✅ `[EXPERIMENTAL_D]` log line with px counts and accepted/rejected/uncertain |

---

## 2. Measured results — real PA_04, cached-candidate path

**Not fresh diffusion.** Stated explicitly per §8.

| Run | accessory px | candidate px | acc∩garment px | braid gap | SCHP probs | sec |
|---|---|---|---|---|---|---|
| baseline legacy | 15,841 | 26,146 | **13,262** | 50 | true | 4.44 |
| baseline experimental | 5,929 | 71,036 | **0** | 50 | true | 3.37 |
| t04 legacy | 10,381 | 22,811 | 7,627 | 54 | true | 1.63 |
| t04 experimental | 5,049 | 71,750 | **0** | 58 | true | 3.09 |

Translation consistency (shared valid domain):

| Path | accessory IoU | accessory recall | **candidate recall** | area loss |
|---|---|---|---|---|
| legacy | 0.6327 | 0.6531 | **0.5447** | 31.47% |
| experimental | 0.3661 | 0.4971 | **0.8789** | **14.48%** |

Configuration E delivers what it was designed to: **candidate recall 0.5447 →
0.8789** (+61%) and area loss 31.47% → 14.48%. Garment overlap goes to **zero**.

But its final accessory IoU is *worse* (0.6327 → 0.3661), and it finds only
5,929 px where legacy finds 15,841. Those two facts forced the investigation
below.

---

## 3. RETRACTED — "PA_04 has no hair accessory"

> [!CAUTION]
> Everything in this section is **wrong** and is preserved only so the error is
> auditable. PA_04 **does** carry a multicoloured floral bow on a lateral braid,
> confirmed by opening the photograph. My three cues — pink colour, lower-torso
> position, garment-mask overlap — are all equally consistent with a floral bow
> resting on a floral dress at the end of a long braid, which is what the image
> shows. I should have looked at the image before writing the claim.
> Corrected analysis: [GROUND_TRUTH_RECONCILIATION](file:///C:/AI/vsoul-studio/V13_3_13_GROUND_TRUTH_RECONCILIATION_REPORT.md).

### Original (incorrect) text follows

I measured what the 15,841 "accessory" pixels actually are:

```
baseline_legacy accessory: 15,841 px
  bbox x[507..730] y[492..1023]        <- lower-right torso, down to the frame edge
  median RGB [191, 125, 153]           <- pink
  largest component: 11,193 px at x=552 y=737, 139x212
```

Three independent facts:

1. **The frozen case definition is `PA_04_NoBows_Vest`, category "No
   accessories, vest uniform"** (`scripts/run_production_acceptance.py:92-94`).
   By the project's own specification this subject wears **no hair accessory.**
2. The pixels sit at **y 492–1023** — the lower torso, extending to the bottom
   frame edge. Hair accessories do not live there.
3. **84% of them (13,262 of 15,841) fall inside the garment mask**, and their
   colour is pink against a navy vest.

These are the subject's **original pink dress**, not an accessory. The legacy
extractor's 15,841 px is garment contamination that the vibrant-accessory
bypass admitted — exactly the failure mode the V13.3.7–V13.3.12 reports kept
describing as "original dress contamination" without connecting it to the
accessory counter.

Configuration E's 5,929 px are at `y 111..1011` with median RGB [120, 83, 63] —
dark brown, i.e. hair-region structures, with **zero** garment overlap.

### Consequences, stated plainly

- **The "34.5% accessory loss" that T04 has failed on throughout V13.3.10–13 is
  measured against contamination.** Losing pink dress pixels under translation
  is not a defect; recovering them is.
- **`accessory_under_recovery` and `accessory_area_loss` are, for PA_04,
  gates that reward garment leakage.** A path with *less* contamination scores
  *worse*.
- Configuration E's lower IoU against the legacy baseline is therefore **not
  evidence that E is worse.** It is the expected consequence of comparing a
  clean mask against a contaminated reference. The spec anticipated this —
  "recall is measured against the baseline legacy extraction", i.e. a
  consistency measure, not ground truth — but the gap turned out to be
  categorical, not marginal.
- This is also why my earlier synthetic result (0.9950 IoU, zero leakage) and
  the real-image result look contradictory. They are not: on fixtures with
  **true** ground truth, E is near-perfect. On PA_04 there is no ground truth,
  only a contaminated legacy mask.

**I am not proposing a threshold change.** The honest resolution is a
human-approved accessory annotation for PA_04 — which §9 already requires
before annotation-dependent measurements are final, and which the spec forbids
using during inference. Until that exists, PA_04's accessory metrics cannot
distinguish a fix from a regression.

---

## 4. Open defect in Configuration E, not hidden

E's candidate mask is **71,036 px** versus legacy's 26,146 — it proposes far too
much, then relies on ownership to reject it. That is the intended
high-recall-then-filter design, but 71k candidates on an 800×1024 frame is
coarse, and it is why E's runtime does not fall as much as its simplicity would
suggest.

Also unresolved: **braid gap is 50 px in both paths at baseline** and grows to
54/58 px under translation. Neither path fixes braid continuity; the V13.3.12
suite reported `braid_gap=0` because it measured a different mask
(`accessory ∪ hair` after legacy merging). This needs separate work and is not
claimed as solved.

---

## 5. Cost (§12)

| | legacy | experimental |
|---|---|---|
| Extraction runtime | 1.63–4.44 s | 3.09–3.37 s |
| Peak torch allocated | 1.142 GB | **1.142 GB** (identical) |
| Models loaded | — | **0 additional** |
| Diffusion passes | — | **0 additional** |

Integration overhead is within the noise of the legacy path's own variance
(4.44 s vs 1.63 s for the same legacy code on two inputs, dominated by caching),
so the isolated 1.219 s benchmark remains the better cost estimate. VRAM is
unchanged, confirming no duplicated inference.

---

## 6. Status against §2

| §2 item | Status |
|---|---|
| Integrate behind explicit flag | ✅ |
| Use real probabilities, fabricate none | ✅ verified live |
| No duplicated segmentation | ✅ VRAM identical |
| Preserve face/neck/hair/accessory RGB | ✅ experimental path only writes masks |
| Remove legacy vibrant bypass | ✅ replace, not union |
| No silent legacy overwrite | ✅ |
| Export effective config + execution evidence | ✅ |
| Compare on identical sources and cached candidates | ✅ |
| PA_04 baseline and T04 first | ✅ |
| Measure real-image recall / leakage / braid / RGB | ✅ — and the measurement invalidated the reference, §3 |

```bash
.venv/Scripts/python.exe scripts/run_v13_3_13_integration.py   # GPU, ~2 min
```
