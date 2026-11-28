# V13.3.13 — Canonical Segmentation Report

> V13.3.13 spec §1–3. **Result: the canonical segmentation hypothesis is
> DISPROVED by measurement.** Canonical normalization made translation
> equivariance *worse*, not better, on both hair masks.
>
> Experiment: [scripts/run_v13_3_13_canonical_experiment.py](file:///C:/AI/vsoul-studio/scripts/run_v13_3_13_canonical_experiment.py)
> Data: [canonical_experiment.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/canonical_experiment.json)
> Module: [pipelines/uniform_swap/canonical_frame.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/canonical_frame.py) (opt-in, **not wired into any pipeline path**)

---

## 1. Headline measurement

PA_04 normalized source, pure **+25x / +20y** translation (the T04 transform).
IoU measured only inside the **shared valid domain**, so padding is never
counted as evidence. An exactly equivariant segmenter scores 1.0.

| Mask | A: current V13.3.12 | B: canonical, translation-only | B measured in canonical space | B2: canonical + scale normalized | ΔB vs A | ΔB2 vs A | Best |
|---|---|---|---|---|---|---|---|
| SCHP hair | **0.9502** | 0.9091 | 0.9136 | 0.9377 | −0.0411 | −0.0125 | **A** |
| BiSeNet hair | **0.9302** | 0.8817 | 0.8842 | 0.8781 | −0.0485 | −0.0521 | **A** |
| Person alpha (BiRefNet) | 0.9967 | **0.9969** | 0.9941 | 0.9912 | +0.0002 | −0.0055 | B (tie) |

- Engineering target was **IoU ≥ 0.98**. **No configuration reaches it** on
  either hair mask.
- **The current pipeline (A) is the best of the three** for both hair masks.
- Canonicalization helped only BiRefNet person alpha, by +0.0002 — noise.

Per V13.3.13 §2, configuration C (limited TTA) is therefore flagged as required
by the decision rule, and D (SAM 2 Tiny) was not reached. See §5 for why I did
not simply proceed to C.

---

## 2. Why it failed — the anchor is itself non-equivariant

Canonicalization can only remove a framing difference if the *measurement it is
anchored on* is itself stable under that framing change. It is not.

Probed InsightFace directly (`scratch/probe_landmark_equivariance.py`) on the
same source under exact integer shifts. Exact equivariance would give
`dh = 0`, `cx_err = 0`, `cy_err = 0`, `kps_err = 0`:

| Shift | Face height | Δheight | centre-x err | centre-y err | max keypoint err |
|---|---|---|---|---|---|
| +5x | 486.971 | −0.046 | +0.498 | −0.973 | 2.674 |
| +10x | 487.120 | +0.104 | −0.421 | −2.053 | 4.380 |
| **+25x/+20y** | 481.461 | **−5.555** | +1.451 | +0.794 | 1.948 |
| +20y | 478.345 | **−8.671** | −0.420 | +0.870 | 2.462 |
| −15x/−10y | 482.897 | −4.119 | −1.022 | +2.301 | 2.796 |
| +40x/+30y | 482.322 | −4.694 | −0.718 | +2.859 | 4.314 |

**The face detector re-measures the same face as 478–487 px depending only on
where it sits in the frame** — up to 1.8% drift — and keypoints move up to 4.4
px. So a landmark-anchored canonical frame does not cancel the framing
difference; it *re-expresses* it, and adds a resampling pass on top.

### The scale-normalization trap, measured

My first implementation normalized face size to a fixed canonical ratio. The
8.7 px height jitter above straddled a scale quantum, so the two framings got
canonical scales of **0.54 and 0.56**. The networks then saw subjects of
genuinely different size, plus Lanczos resampling blur the raw framings never
had. That is the B2 column, and it is why BiSeNet hair fell to 0.8781.

I then added a translation-only mode (`normalize_scale=False`, now the default),
which maps by an integer-pixel shift with no interpolation at all. It is better
than B2 on BiSeNet but **still worse than doing nothing**, because the
translation itself is derived from the jittering face centre.

---

## 3. What this means for the T04 failure

The V13.3.12 root cause stands — the segmenters are not translation-equivariant
— but the proposed remedy does not work, and the reason is more fundamental than
assumed:

**There is no stable reference frame available to anchor on.** Every candidate
anchor in this pipeline (face bbox, 5-point keypoints) is produced by another
convolutional detector with the same non-equivariance. Canonicalization relocates
the instability rather than removing it.

Honest restatement of the limit: **a 0.98 translation IoU target is not
reachable by reframing.** It would require either genuinely equivariant
segmentation backbones, or an anchor that is not a CNN output.

---

## 4. Secondary finding — a measurement error in the earlier numbers

While building this experiment I found my first run used **BiSeNet class 13**
for hair. This pipeline's CelebAMask-HQ mapping uses **class 17**
(`identity_extractor.py`: `bisenet_parsing == 17`). Class 13 returned ~2.8k px
instead of ~125k.

Corrected, the A-configuration BiSeNet hair IoU is **0.9302**, not the 0.9081
recorded in V13_3_12_ROOT_CAUSE_REPORT.md. The qualitative conclusion is
unchanged (both are far from 1.0), but the earlier figure was slightly
pessimistic and should be read as 0.9302. SCHP, measured correctly in both runs,
is **0.9502** here vs 0.9268 before; the difference is that this experiment
restricts the comparison to the shared valid domain, which is the more
defensible measurement.

---

## 5. Why I stopped instead of enabling configuration C (TTA)

The §2 decision rule says C is evaluated "only if B fails", and B failed. I did
not proceed, for a reason the rule did not anticipate: **B did not merely fail
to hit the target, it was worse than the baseline.** TTA over a broken anchor
averages several equally jittered frames; there is no measured basis to expect it
to clear 0.98, and it multiplies segmentation cost on a pipeline already 6.1×
over its runtime budget.

Spending that GPU time needs your decision, not my assumption. The cheaper
options I can measure next, if you want them:

1. **TTA without canonicalization** — segment the raw framing at several small
   offsets and vote. This attacks the phase sensitivity directly, without
   depending on a landmark anchor. ~2–4× segmentation cost (segmentation is
   ~12 s of the 367 s run, so the runtime impact is modest).
2. **Accept the limit and fix the consumer instead.** The 34.5% accessory loss
   happens because accessory candidacy is a hard threshold on an unstable hair
   mask. Making candidacy tolerant of a few percent of hair-mask variation
   would address the actual product defect without needing equivariant
   segmentation at all. This is the option I would recommend.

---

## 6. Status of the module

`pipelines/uniform_swap/canonical_frame.py` is committed but **not wired into
any pipeline path**. It is reachable only from the experiment script. No
production behaviour changed as a result of this investigation.

It is kept rather than deleted because it is the artifact that disproves the
hypothesis, and because the invertible-transform plus valid-domain machinery is
independently useful for V13.3.13 §8 (coordinate/border reconciliation).

Guarantees held, verified by `tests/test_canonical_frame.py` (13 tests, no model
loading):

- source RGB never regenerated — canonical image is network input only
- genuine content never cropped to achieve canonical positioning
- transforms exactly invertible (round-trip < 1e−6 px)
- padding reported as invalid domain, never counted as evidence
- label maps resampled nearest-neighbour, so no classes are invented
- no PA_04 geometry hardcoded (4 differing subject geometries canonicalize
  consistently)

```bash
.venv/Scripts/python.exe _run_tests.py tests.test_canonical_frame          # 13 OK
.venv/Scripts/python.exe scripts/run_v13_3_13_canonical_experiment.py      # ~30 s
```

---

## 7. Runtime and VRAM (spec §2, §10)

| Config | Segmentation runtime | Peak torch allocated | Incremental vs A |
|---|---|---|---|
| A current | 11.65 s | 3.424 GB | — |
| B translation-only | 9.23 s | 3.424 GB | −2.42 s |
| B2 scale-normalized | 5.53 s | 3.424 GB | −6.12 s |

B and B2 are *faster* because the canonical frame downscales the subject, so the
networks process fewer effective pixels — which is also part of why they lose
hair detail. No additional diffusion passes were introduced. VRAM is unchanged
at 3.424 GB for the segmentation stage.

> [!NOTE]
> `coverage_complete` is `false` for B translation-only: with scale pinned at 1.0
> the padded frame could not contain the full person extent for this subject.
> That is reported rather than silently cropped, per the §1 constraint. It is an
> additional argument against the translation-only mode.
