# V13.3.13 — Collar Validator Report

> V13.3.13 §6, §10. Replaces the vest-wide EXEMPT with actual visible-collar
> geometry validation.
> Module: [pipelines/uniform_swap/collar_validator.py](file:///C:/AI/vsoul-studio/pipelines/uniform_swap/collar_validator.py) — **opt-in, wired into nothing**
> Fixtures: [tests/test_collar_validator.py](file:///C:/AI/vsoul-studio/tests/test_collar_validator.py) — 12 tests, all passing

---

## 1. What was wrong with the exemption

The V13.3.13 EXEMPT path was verified at takeover as **legitimate, not threshold
gaming**: `reference_analyzer.analyze(REF004_vest.png)` independently derives
`ref_type='vest'`, `has_vest=True` from the reference image's pixels, so the
exemption is reference-cued rather than hand-set.

But legitimate is not the same as useful. **The exemption measures nothing.**
Every vest-type garment passes collar symmetry regardless of whether the collar
was registered correctly, because the colour-matching statistic it replaced was
genuinely inapplicable to an open V-neckline. The class was declared
unmeasurable and then scored as a pass.

---

## 2. The replacement

The spec's construction, implemented directly:

```
expected_visible_collar = registered_collar AND NOT authentic_foreground
```

The collar we expect to *see* is the registered collar minus whatever authentic
foreground — hair, braid, accessories — occludes it. Comparing that against the
collar actually rendered is measurable whether the collar is fully visible,
partly occluded, or hidden.

Four sub-metrics, each in **face-height units** so thresholds are resolution
independent and carry no PA_04 geometry:

| Sub-metric | Measures | Threshold |
|---|---|---|
| `visible_completeness` | fraction of expected-visible collar rendered | ≥ 0.70 |
| `boundary_alignment` | mean symmetric boundary distance | ≤ 0.06 |
| `apex_alignment` | V-neck / throat apex offset | ≤ 0.08 |
| `anchor_residual` | RMS residual at available collar anchors | ≤ 0.06 |

Per §6, every sub-metric carries an explicit availability status — `MEASURED`,
`UNAVAILABLE`, `FULLY_OCCLUDED` or `FAIL` — and **an unmeasurable quantity
carries `score: None`**, so it can never be mistaken for a measured pass.

---

## 3. The seven required fixtures

| # | §6 case | Expected | Result |
|---|---|---|---|
| 1 | Correct collar | PASS | ✅ PASS, completeness 1.0 |
| 2 | Partially occluded collar | PASS | ✅ PASS — occlusion-corrected expectation |
| 3 | Fully occluded collar | reported unavailable | ✅ `FULLY_OCCLUDED`, all scores `None` |
| 4 | Misregistered collar | FAIL | ✅ FAIL |
| 5 | Missing collar | FAIL | ✅ FAIL, completeness 0.0 |
| 6 | Collar overlapping chin | FAIL | ✅ FAIL |
| 7 | Incorrect V-neck geometry | FAIL | ✅ FAIL on `apex_alignment` |

Plus 5 availability-semantics tests: missing registered collar is
`UNAVAILABLE` and **not** a pass; absent opening masks are reported rather than
silently passed; degenerate `face_height` is `UNAVAILABLE`; and the verdict is
invariant under a 2× scene rescale.

---

## 4. Proof it discriminates rather than rejecting everything

7/7 would also be scored by a validator that fails everything, so the response
curves were measured.

**Vertical displacement** (threshold 0.06 face heights):

| dy px | Verdict | Completeness | Boundary |
|---|---|---|---|
| 0 | PASS | 1.0000 | 0.0000 |
| 2 | PASS | 0.9429 | 0.0065 |
| 4 | PASS | 0.8857 | 0.0132 |
| 6 | PASS | 0.8286 | 0.0201 |
| 8 | PASS | 0.7714 | 0.0273 |
| **12** | **FAIL** | 0.6571 | 0.0424 |
| 18 | FAIL | 0.4857 | 0.0667 |
| 26 | FAIL | 0.2571 | 0.1023 |

Monotonic degradation with a sharp, correctly-placed boundary — small
registration error is tolerated, real misregistration fails.

**V-apex depth** (expected 40 px):

| depth | Verdict | Apex offset |
|---|---|---|
| 40 | PASS | 0.0000 |
| 50 | FAIL | 0.0833 |
| 95 | FAIL | 0.4583 |

**Occlusion** — the behaviour the exemption got wrong:

| Occluded | Verdict | Status | Completeness |
|---|---|---|---|
| 0–95% | PASS | `MEASURED` | 1.0 |
| 100% | PASS | `FULLY_OCCLUDED` | `None` |

This is the key result: the collar stays **measurable up to 95% occlusion**,
because the expectation is occlusion-corrected. Only at total occlusion does it
report unavailable. The old exemption gave up on the entire vest class; this
gives up only where there is genuinely nothing to see.

---

## 5. Status and what remains

- **Opt-in, wired into nothing.** `quality_validator.py` is unchanged and the
  EXEMPT path is still what runs in production. No gate behaviour changed.
- Inputs it needs already exist in source coordinates:
  `garment_registrar.decompose_garment` produces `collar_lapels_mask` and
  `collar_opening_mask`, and the identity layer supplies the authentic
  foreground. Wiring is mechanical but changes a production gate for all cases
  including the six frozen ones, so it is not done inside this task.
- Thresholds are first-principles geometric tolerances, not fitted to PA_04.
  They have **not** been validated against real renders, only synthetic
  geometry. Expect them to need calibration on real candidates — that
  calibration must happen on more than PA_04.

```bash
.venv/Scripts/python.exe _run_tests.py tests.test_collar_validator   # 12 OK
```
