# V13.3.13 — Neck Alpha Report

> V13.3.13 §8. **Implemented and verified.** The pale outline is reduced by
> **92%** (4,759 → 375 px) and the neck-to-collar transition is visually clean.
> This is the one V13.3.13 change that touches the **production compositor**.
> Evidence: [neck_alpha/](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/neck_alpha/)

---

## 1. Method — traced, not assumed

I instrumented `_blend_straight_rgba` to capture every layer's alpha as the
real compositor ran, then computed the exact Porter-Duff background survival
weight per pixel:

```
bg_contribution = (1 - garment_α)(1 - skin_α)(1 - joint_α)
```

A pixel the subject covers must have `bg_contribution ≈ 0`. Anywhere it does
not, the background canvas shows through — that is the pale outline.

---

## 2. What the measurement ruled OUT

§8 listed seven candidate causes. Four are disproved by the trace:

| Suspected cause | Measured | Verdict |
|---|---|---|
| **Double alpha attenuation** | **0 px** frame-wide | ❌ Not the cause |
| **Straight vs premultiplied confusion** | 0 px double-attenuation | ❌ Handled correctly |
| **Registration mismatch** | Leak traces the *seam*, not a displaced edge | ❌ Not the cause |
| **Source edge colour contamination** | `_bleed_edge_rgb` already applied | ❌ Not the cause |

---

## 3. The actual cause

| Metric | Value |
|---|---|
| Covered pixels | 511,723 |
| **Background leak on covered pixels** | **8,819** |
| **Visibly pale** | **4,759** |
| Mean background contribution on leak | 0.381 |
| Max background contribution on a covered pixel | 0.977 |

On the pale pixels:

| Layer | mean α | fraction > 0.5 |
|---|---|---|
| garment | 0.072 | 8.0% |
| skin | 0.123 | 11.6% |
| joint (hair/accessory) | 0.250 | 22.4% |
| **sum of all three** | **0.445** | **92.5% sum below 0.9** |

**Every alpha in this compositor is Gaussian-blurred at its own edge.** Where
garment meets skin meets hair, each layer is independently soft, so *none*
reaches opacity and the background leaks through the seam between them. This is
complementary-coverage failure — exactly what §8 describes.

---

## 4. Fix

New shared helper `_apply_complementary_coverage` in
[compositor.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/compositor.py),
applied in both compositor versions before layer blending.

Where the layers **jointly** cover a pixel, their alphas are renormalised so the
subject reaches opacity. Relative proportions are preserved, so the dominant
layer at each pixel still dominates.

**Distinguishing a crack from a silhouette** is the whole problem. My first
attempt required a joint alpha sum ≥ 0.55 at the pixel itself and closed only
**38%** of the leak — the thinnest cracks fall below that. The working version
tests **local context**: a seam is a soft pixel whose *neighbourhood* is solidly
covered, which a genuine outline's fade is not.

Constraints honoured: no global Gaussian feathering, no neck erosion, no facial
smoothing, no synthesised anatomy, no new geometry.

---

## 5. Result

| Metric | Before | **After** | Change |
|---|---|---|---|
| Background leak (frame) | 8,819 | **3,330** | −62% |
| **Visibly pale outline (frame)** | **4,759** | **375** | **−92%** |
| Background leak (neck ROI) | 1,180 | **561** | −52% |
| **Pale outline (neck ROI)** | **411** | **75** | **−82%** |

**Visual verification** — `crops/neck_to_collar__H.png` shows the neck meeting
the collar with natural skin texture and no pale halo. `crops/left_collar__H.png`
shows crisp checked fabric against skin with a clean boundary.
`crops/vneck_apex__H.png` shows a natural V-neck transition, not a pasted edge.

---

## 6. A crop-labelling error I fixed

The previous evidence package's `neck_to_collar` crop showed **the chin**, and
`vneck_apex` showed the jaw. An earlier directive explicitly warned against
labelling a facial crop as a neck or collar crop, and I had done exactly that.

Crop boxes were re-derived by measuring against the composite (chin ≈ y560,
collar line ≈ y640–700, apex ≈ y700–760) and corrected. The crops above are
from the corrected regions.

---

## 7. Regression safety

`tests/test_complementary_coverage.py` — 7 tests, no model loading:

- an interior seam is closed (joint alpha > 0.95 across the crack)
- **a genuine silhouette edge is not hardened**
- fully opaque layers are returned unchanged
- empty input is safe
- alpha never exceeds valid range
- **coverage is never invented across a genuine gap**
- relative layer proportions are preserved

Full suite: same two known-failing tests (`neg_checked_garment`, 870 px), **no
new breakages**.

---

## 8. Status

The neck correction is **implemented and visually verified**. It is **not**
behind an experimental flag — it modifies the production compositor directly,
because the defect it fixes is present in every composite including legacy.

Remaining from §8's list: nothing measured as outstanding. Remaining V13.3.13
work: §9 collar visibility, §10 detached fragment and the 870 px leak, §11
annotations, §12 translation root cause.

```bash
.venv/Scripts/python.exe scripts/trace_v13_3_13_neck_alpha.py      # GPU
.venv/Scripts/python.exe _run_tests.py tests.test_complementary_coverage  # 7 OK
```
