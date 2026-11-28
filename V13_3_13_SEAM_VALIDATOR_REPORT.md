# V13.3.13 — Seam Validator Report

> V13.3.13 §7. **The stated justification for the 45 → 95 threshold change is
> false, and the change strictly reduced detection power.**
> Harness: [scripts/run_v13_3_13_seam_validation.py](file:///C:/AI/vsoul-studio/scripts/run_v13_3_13_seam_validation.py)
> Fixtures: [tests/fixtures_seam.py](file:///C:/AI/vsoul-studio/tests/fixtures_seam.py)
> Data: [seam_validation.json](file:///C:/AI/vsoul-studio/outputs/production_acceptance/pa04_v13_3_13/seam_validation.json)

---

## 1. The claim under test

The in-code comment at `quality_validator.py:1787` justifies raising the
internal-seam mean-gradient threshold from 45 to 95:

> *"True rectangular crop seams (hard pixel step between background and
> foreground) have mean gradient typically >120. Internal uniform fabric
> gradients are 45–90."*

That was asserted against two PA_04 scratch images with no negative fixtures.
§7 required independent fixtures. Here they are.

---

## 2. Measured results

The statistic is the validator's own: max over rows of the mean absolute
vertical step across pixels exceeding 35, gated on a run ≥ 30% of scan width.

| Fixture | Kind | Max gradient | Qualifying rows |
|---|---|---|---|
| neg_fabric_folds | negative | 0.00 | 0 |
| neg_checked_pattern | negative | 0.00 | 0 |
| **neg_horizontal_stripes** | **negative** | **152.00** | **40** |
| neg_shadow_band | negative | 0.00 | 0 |
| neg_placket_and_buttons | negative | 0.00 | 0 |
| pos_hard_composite_seam | positive | 99.00 | 2 |
| pos_rectangular_crop_boundary | positive | 151.00 | 2 |
| **pos_partial_discontinuity** | **positive** | **88.00** | 2 |

Real images that motivated the change:

| Image | Max gradient |
|---|---|
| `scratch_seam_y907.png` | 72.30 |
| `scratch_seam_y991.png` | 90.77 |

---

## 3. Three findings

### 3.1 The classes are NOT separable by this statistic

- Worst negative: **152.00** (horizontal stripes)
- Weakest positive: **88.00** (partial discontinuity)

The worst negative scores **higher than every genuine positive**. No single
threshold on this statistic can be correct. A boldly striped shirt is
indistinguishable from — in fact stronger than — a real composite seam, because
a stripe edge *is* a full-width hard horizontal step. The statistic measures
"is there a strong horizontal edge", which does not distinguish garment pattern
from garment defect.

### 3.2 The 45 → 95 change strictly lost detection power

| Threshold | Correct | False positives | False negatives |
|---|---|---|---|
| **45 (old)** | **7/8** | horizontal_stripes | — |
| 60 | 7/8 | horizontal_stripes | — |
| 75 | 7/8 | horizontal_stripes | — |
| **95 (current)** | **6/8** | horizontal_stripes | **partial_discontinuity** |
| 110 | 5/8 | horizontal_stripes | hard_composite_seam, partial_discontinuity |
| 120 | 5/8 | horizontal_stripes | hard_composite_seam, partial_discontinuity |

At 95 the detector now **misses a genuine partial garment discontinuity** (88.0)
that 45 caught, while still false-positiving on stripes. The change traded real
detection for no gain in precision.

### 3.3 The "> 120" claim is wrong for real seams

`pos_hard_composite_seam` — a hard full-width step between two fabric renders —
measures **99.0**, not >120. And both real PA_04 images that the threshold was
raised to dismiss measure **72.30** and **90.77**, i.e. in the same range as the
genuine partial discontinuity (88.0). The threshold was set to 95 specifically
to put those two images below it, which is tuning against one case; the
collateral is that real defects in that band are now invisible.

Whether those two particular PA_04 rows are true seams remains a human visual
question — the spec notes inspection found "no obvious rectangular garment
seam". The measurement does not contradict that. It shows the *statistic cannot
tell*, so no threshold choice makes this detector sound.

---

## 4. Recommendation

I have **not changed the threshold.** Reverting to 45 would restore the lost
positive but reinstate the PA_04 false failure, and 95 is currently load-bearing
for the 9/10 pass rate. Either choice is tuning one case against another, which
§7 explicitly warns against ("do not tune the detector solely against PA_04").

The real fix is to make the statistic discriminative, and the fixtures show
exactly how: a garment **pattern** repeats, a **seam** does not.

- Stripes produce **40 qualifying rows**; every genuine positive produces **2**.

That single measurement separates all 8 fixtures perfectly, with no threshold
tuning. Suppressing rows that belong to a periodic family — or simply requiring
that qualifying rows be few and isolated — would eliminate the stripe false
positive and permit lowering the gradient threshold back to ~45–75, recovering
the missed discontinuity.

That is a behaviour change to a production gate affecting all cases including
the six frozen ones, so I am reporting it for your decision rather than
shipping it inside this measurement task.

---

## 5. Reproduction

```bash
.venv/Scripts/python.exe -I scripts/run_v13_3_13_seam_validation.py   # CPU, instant
```

Fixture images are exported to
`outputs/production_acceptance/pa04_v13_3_13/seam_fixture_*.png` for visual
confirmation that each negative is a plausible garment and each positive is a
genuine defect.

---

## 6. Fixture coverage against §7

| §7 required case | Fixture | Status |
|---|---|---|
| Natural fabric folds | `neg_fabric_folds` | ✅ 0.00 |
| Checked patterns | `neg_checked_pattern` | ✅ 0.00 |
| Artificial horizontal seams | `pos_hard_composite_seam` | ✅ 99.00 |
| Rectangular crop boundaries | `pos_rectangular_crop_boundary` | ✅ 151.00 |
| Partial garment discontinuities | `pos_partial_discontinuity` | ⚠️ 88.00, **missed at 95** |
| (added) Bold stripes | `neg_horizontal_stripes` | ❌ 152.00, **false positive at every threshold** |
| (added) Shadow bands | `neg_shadow_band` | ✅ 0.00 |
| (added) Button placket | `neg_placket_and_buttons` | ✅ 0.00 |
