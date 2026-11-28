# V13.3.13 — Coordinate and Border Reconciliation Report

> V13.3.13 §8, §10. Corrects the crop-shift valid-domain mask and reconciles the
> contradictory Suite B descriptions against what actually executes.
> Suite: [scripts/run_v13_3_13_transformation_suite.py](file:///C:/AI/vsoul-studio/scripts/run_v13_3_13_transformation_suite.py)

---

## 1. The defect: padding was declared valid original source

`run_v13_3_12_transformation_suite.py:157`, crop-shift branch:

```python
out[:, :] = bg
out[:-shift_up, :] = src[shift_up:, :]
return out, np.ones((h, w), dtype=bool)   # <-- every pixel claimed valid
```

The transform shifts the subject up by 30 px and fills the vacated bottom 30
rows with flat background. The returned valid-sampling-domain mask was
`np.ones()`, i.e. **"every pixel is a valid original source sample"** — including
the 24,000 synthetic fill pixels that contain no subject evidence at all.

§8 states newly padded regions must not be marked as valid original source
samples. Corrected:

```python
valid = np.zeros((h, w), dtype=bool)
valid[:-shift_up, :] = True
```

---

## 2. Consequence: the correction exposed two previously masked defects

Machine pass rate went **9/10 → 7/10**. That is not a regression; it is the
removal of a false pass.

| Suite | Test | V13.3.12 | V13.3.13 | New defects |
|---|---|---|---|---|
| A | test_05_crop_shift | PASS | **FAIL** | `floating_torso`, `bottom_foreground_gap` |
| B | test_05_crop_shift | PASS | **FAIL** | `floating_torso`, `bottom_foreground_gap` |

All other eight results are unchanged, including B/T04 which still fails on
accessory loss.

### Why marking pixels *invalid* produced *more* failures

This looked backwards at first — restricting the evaluated region should make a
validator more lenient. It is not the validator that consumes this mask.

`valid_domain` is read by the **compositor**
([compositor.py:306-313](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/compositor.py#L306-L313)), which zeroes RGB and
every alpha channel outside it. With `np.ones()` the compositor was free to
synthesise garment and subject alpha into the padded rows, manufacturing a torso
where the source had none. With the correct mask it stops at the true data
boundary, and the validator then correctly observes that the subject ends 30
rows above the canvas bottom.

Measured on the delivered composites, both suites identical:

```
foreground rows      : 0..993   (bottom gap = 30 rows)
fg width at row 993  : 800 px   (full canvas width)
fg width 30 rows up  : 800 px   (no taper — a hard cut, not an anatomical end)
bottom band          : 30 rows, exactly one colour [211,211,211]
```

So the torso is cut off flat at full width, with a uniform background band
below. `floating_torso` and `bottom_foreground_gap` are **accurate descriptions
of the actual output.** The old `np.ones()` mask hid them by letting the
compositor invent the missing 30 rows.

---

## 3. Reconciling the Suite A / Suite B descriptions

The V13.3.12 docstring describes Suite B as using "a fixed cached raw_candidate
(not simultaneously translated)". Reading the code, that is **not** what runs:
`run_suite` applies `apply_transform` to `raw_rgb` for every test, so the raw
candidate *is* transformed alongside the source. Corrected in the V13.3.13
docstring.

Actual distinction between the suites, verified in code:

| | Suite A (`is_end_to_end=False`) | Suite B (`is_end_to_end=True`) |
|---|---|---|
| Identity layer | Baseline masks geometrically warped | Re-extracted by `identity_extractor` from the transformed source |
| Semantic parse | Not run | `semantic_parser.parse_source` per test |
| Raw candidate | Transformed | Transformed (same) |
| Tests | Coordinate algebra of the compositor | Real detector stability end-to-end |

This matters for interpretation, and §8 asks for the distinction explicitly:
**Suite A is synthetic mathematical verification** — it cannot reveal detector
instability, because the masks are warped rather than re-detected. **Suite B is
the only arm that measures real detector stability.** That is precisely why
B/T04 fails on accessory loss while A/T04 passes: identical compositor
mathematics, different mask provenance.

---

## 4. Transform provenance now recorded per test

§8 asks for actual transformations and valid domains to be recorded rather than
described in prose. Each test in `metrics.json` now carries:

```json
"transform_provenance": {
  "transform_type": "crop_shift",
  "transform_params": {"shift_up": 30},
  "source_size": [800, 1024],
  "valid_domain_px": 776000,
  "valid_domain_frac": 0.9473,
  "valid_domain_is_full_frame": false,
  "metrics_restricted_to_valid_domain": true
}
```

together with the registration matrix the compositor actually produced
(`registration_scale`, `registration_dx`, `registration_dy`). The crop-shift
tests are now the only ones reporting `valid_domain_is_full_frame: false`,
which is correct — they are the only transform that pads.

---

## 5. Open item for your decision

The crop-shift failures are real, but *whose* defect they are is a product
question I should not settle alone.

The test transform shifts the subject up and pads the bottom. A real upload
framed that way would genuinely have no torso data in those rows. Two defensible
positions:

1. **The output is correct and the test expectation is wrong.** If the source
   has no data there, a flat background band is the honest result, and
   `floating_torso` should not fire when the gap coincides with invalid domain.
   This argues for making those two gates occlusion/domain-aware, as was done
   for the collar.
2. **The output is wrong.** A delivered school-ID portrait should never end
   mid-torso above a flat band; the pipeline should either extend the garment
   plausibly or reject the framing.

I lean to (1) — the gates should not fail a pipeline for faithfully reporting
absent data — but it changes two production gates for all cases including the
six frozen ones. Not done unilaterally.

I did **not** revert the valid-domain fix to restore 9/10. The 9/10 depended on
the compositor inventing subject pixels from synthetic fill, which is exactly
the class of false pass the spec forbids manufacturing.

```bash
.venv/Scripts/python.exe scripts/run_v13_3_13_transformation_suite.py   # GPU, ~5 min
```
