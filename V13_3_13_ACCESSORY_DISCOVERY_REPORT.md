# V13.3.13 — Accessory Discovery Report

> V13.3.13 §2–§4, §6, §9. Option 1 (fix the consumer) as authorized.
> Module: [pipelines/uniform_swap/accessory_discovery.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/accessory_discovery.py) — **opt-in, wired into nothing**
> Harnesses: [audit_v13_3_13_evidence.py](file:///C:/AI/vsoul-studio/scripts/audit_v13_3_13_evidence.py), [run_v13_3_13_accessory_ablation.py](file:///C:/AI/vsoul-studio/scripts/run_v13_3_13_accessory_ablation.py)

---

## 1. §2 — recomputed attribution (the old numbers did NOT survive)

Recomputed with the **corrected BiSeNet class 17** and restricted to the
**shared valid domain**, as the spec required:

| Quantity | Old (class 13, full frame) | **Recomputed** |
|---|---|---|
| Accessory lost | 5,948 px | **5,255 px** |
| Never became a candidate | 5,692 px / **95.7%** | **4,999 px / 95.1%** |
| Dropped downstream | 256 px / 4.3% | **256 px / 4.9%** |
| SCHP hair IoU | 0.9268 | **0.9502** |
| BiSeNet hair IoU | 0.9081 | **0.9302** |

The conclusion holds and now rests on correct classes: **~95% of the loss is
candidate discovery, not ownership filtering.**

The sharpest new number, not previously measured, is **candidate recall**:

| | Baseline | After +25x/+20y |
|---|---|---|
| Accessory candidate recall | 0.7979 | **0.5447** |

Discovery loses a third of the accessory under translation before ownership is
even consulted. That is the defect.

---

## 2. §3/§6 — what evidence actually exists

The spec forbids inventing confidence from hard labels, so availability was
measured rather than assumed:

| Model | Probabilities available? | Detail |
|---|---|---|
| **SCHP** | ✅ **Yes, true softmax** | 20×1024×800 float32, sums to 1.0. `hair_prob` + `clothing_prob` already returned as currently called; full per-class needs `return_all_classes=True`, which the pipeline **never passes**. 12% of pixels are confident hair, **3.2% sit in the uncertain 0.1–0.9 band** |
| **BiSeNet** | ❌ **No** | `deduct_neck_and_shoulders_bisenet` argmaxes internally and returns `parsing`, `neck_mask`, `neck_bottom_y`, shoulder ratios — hard labels only. **Documented §6 limitation.** Used as hard labels; no confidence fabricated |
| **BiRefNet** | ◐ Continuous matte | 64.7% soft pixels. Used as **foreground support only**, never as accessory ownership, per §3 |

So confidence fusion is honest for SCHP, and explicitly unavailable for BiSeNet.
`Evidence.probabilities_available` records which regime produced a given band,
so a consumer can never mistake a morphological proxy for a measured
probability.

---

## 3. §6 — configuration ablation (measured, synthetic fixtures)

12 fixtures with exact ground truth — **written before the algorithm**, so these
are not self-graded. `cand_rec` is candidate recall *before* ownership filtering
(§9); `leak_px` is total garment pixels wrongly claimed, across all 12.

| Config | cand recall | recall | IoU | positives found | negatives clean | leak px |
|---|---|---|---|---|---|---|
| A legacy-equivalent | 0.8285 | 0.8285 | 0.7622 | 5/6 | 3/6 | 10,612 |
| B confidence fusion | 0.8285 | 0.8285 | 0.7622 | 5/6 | 3/6 | 10,612 |
| C independent discovery | **0.9952** | 0.8285 | 0.7622 | 5/6 | 3/6 | 10,612 |
| **D refined ownership** | **0.9952** | **0.9952** | **0.9950** | **6/6** | **5/6** | **653** |

Stage contributions are cleanly separable, which is what §6 asked for:

- **C alone** lifts candidate recall 0.8285 → **0.9952**: dropping the hair-contact
  prerequisite is what finds the accessory. But recall stays 0.8285 because
  contact-only ownership then cannot adjudicate the new candidates.
- **D** converts that recall into output: IoU 0.7622 → **0.9950**, leakage
  10,612 → **653 px**. Evidence-balance ownership is what makes high recall safe.
- **B over A is exactly zero.** Confidence bands change nothing while the
  discovery prerequisite remains. Reported as measured, not quietly dropped.

Per-fixture under D: **all 6 positives ≥ 0.975 recall with 0 px leakage**, and
5 of 6 negatives are perfectly clean.

The one positive config A misses entirely is `pos_long_braid_over_garment`
(recall 0.0 → 1.0 under D) — the hair tie deep inside the garment region, i.e.
precisely the T04-style failure.

---

## 4. Remaining defect, stated rather than tuned away

`neg_checked_shirt` leaks **653 px** under D: one check square of 207 components
is accepted. Its cues genuinely look accessory-like — a compact blob with a crisp
colour boundary against its surround, not colour-continuous with the garment
median because the check pattern is bimodal.

I did **not** tune it out. Suppressing it needs a periodicity/texture cue
(a repeating pattern is fabric, not an ornament), which is a real feature to add
rather than a weight to nudge; nudging weights against one fixture is how the
previous versions acquired PA_04-specific behaviour. It is logged as open.

Note also that leakage here is bounded by construction: 653 px is 0.6% of that
fixture's garment, and under the §7 veto D still strictly dominates A (10,612 →
653).

---

## 5. §5 — robustness under segmentation perturbation

Config D, hair mask perturbed by 15 deterministic transforms (erosion/dilation
2–4 px, 6–12 blob dropout, ±3–4 px shifts, braid fragmentation, occlusion,
5–8% clothing misclassification), with no model inference:

| Fixture | recall min | recall mean | std | max leak |
|---|---|---|---|---|
| pos_dark_bow | 0.8178 | 0.9754 | 0.0492 | 181 |
| pos_white_ribbon | 0.9453 | 0.9729 | 0.0077 | 181 |
| pos_floral_bow | 0.9575 | 0.9964 | 0.0104 | 181 |
| pos_minimal_hair_overlap | 1.0000 | 1.0000 | 0.0000 | 181 |
| pos_long_braid_over_garment | 1.0000 | 1.0000 | 0.0000 | 181 |
| pos_partially_occluded | 0.9259 | 0.9912 | 0.0194 | 181 |

**Worst case across every perturbation is 0.8178 recall**, and leakage never
exceeds 181 px. Compare the production failure this replaces: candidate recall
fell to 0.5447 from a mere 25×20 px translation. The redesigned consumer is
materially more stable against exactly the instability that was measured.

`pos_minimal_hair_overlap` and `pos_long_braid_over_garment` are *perfectly*
stable — unsurprising, since neither now depends on hair contact.

---

## 6. Design, and what was deliberately not done

Six separated stages per §3: evidence construction → high-recall discovery →
component ownership → boundary refinement → source-preserving alpha → RGB
validation (left to `quality_validator`).

The governing change: **hair overlap is evidence, not a prerequisite.**

Explicitly avoided, per §3's prohibition:

- no increased dilation (discovery now *opens* before closing, reducing area)
- no relaxed hair-overlap threshold — the requirement is removed, not loosened
- no widened distance-to-hair limit
- **no "vibrant accessory" rule.** Saturation is never a cue. Discovery measures
  *difference from local context* in LAB, so `pos_dark_bow` (near-black) and
  `pos_white_ribbon` (bright desaturated) are found as readily as the floral bow,
  while `neg_colourful_garment_touching_hair` is rejected outright
- garment continuity and garment colour-match are explicit **negative** cues, so
  a colourful dress touching hair cannot win on colour alone

---

## 7. Three bugs found in my own harness (and why it matters)

The first ablation run reported ~0 recall for all four configs. Identical
numbers across four different algorithms is a harness signature, not a result,
and chasing it found three genuine defects:

1. **Fixture foreground omitted the accessory.** `_finish` subtracts the
   accessory from hair/garment, so the fallback foreground
   (`hair|garment|face`) excluded it. Discovery is correctly clipped to
   foreground support, so recall was ~0. Fixtures now carry a proper
   whole-subject `foreground_alpha`, as BiRefNet would produce.
2. **Fixture masks disagreed with painted RGB.** The hair ellipse is drawn
   behind the face, then overpainted with skin — so the eroded "confident hair"
   core had median RGB (205,165,140), *the face*. Every LAB colour reference was
   poisoned. Masks are now intersected with what is actually visible.
3. **`ambiguous_fg` was measuring erosion rings.** Without real probabilities the
   confidence bands are erosions, so `fg & ~hair_high & ~garment_high` was
   almost entirely boundary ring: measured 3,331 hair + 2,232 garment + **0**
   genuinely unlabelled. That handed a strong positive cue to ordinary garment
   boundaries. Now subtracts the full hard masks.

Had I reported the first run's numbers, the conclusion would have been exactly
backwards.

---

## 8. §11 — cost

Consumer-side only; **no model inference added, no diffusion passes**. The
module consumes already-computed semantic evidence, so the existing 11.65 s
segmentation stage is unchanged.

CPU cost is per-component LAB statistics and connected components on an
800×1024 frame — milliseconds, dominated by `connectedComponentsWithStats`.
Measured on the full 12-fixture suite (48 runs incl. ablation, plus 90
perturbation runs): the whole sweep completes in a few seconds on CPU.

One change *would* add cost if adopted: passing `return_all_classes=True` to
SCHP to obtain full per-class probabilities. Not enabled; `hair_prob` and
`clothing_prob` are already returned and suffice.

`C:/AI/vsoul-perf` untouched.

---

## 9. Status and honest limits

- **Nothing is enabled by default.** `accessory_discovery.py` is reachable only
  from the ablation harness. No production path changed.
- These are **synthetic-fixture** results. They establish the algorithm's
  behaviour under controlled ground truth; they do **not** establish PA_04
  photographic quality. Wiring this into the real extractor and re-running the
  10 transformation tests is the next step and has not been done.
- §8 fallbacks (SAM 2 Tiny, raw-frame TTA) are **not** needed on this evidence:
  the consumer-side redesign recovered recall without increasing leakage, which
  is the condition §8 made them conditional on.
- The 0.98 **segmentation** IoU target remains **unmet and is not withdrawn**.
  Per §9 it is reported separately from composite correctness: segmentation
  consistency is still 0.9302–0.9502, while the consumer is now stable at ≥0.8178
  recall under perturbation.

```bash
.venv/Scripts/python.exe -I scripts/run_v13_3_13_accessory_ablation.py   # CPU, seconds
.venv/Scripts/python.exe scripts/audit_v13_3_13_evidence.py              # GPU, ~1 min
.venv/Scripts/python.exe _run_tests.py tests.test_accessory_fixtures      # 12 OK
```
