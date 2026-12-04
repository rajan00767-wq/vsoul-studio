# Full Regression Report

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec` · branch `v13.3-production-stabilization`
**Command:** `.venv\Scripts\python.exe -m pytest tests -q --no-header --tb=no --junit-xml=... -p no:cacheprovider`
All counts observed from JUnit XML, which pairs each `<testcase>` with its own `<failure>`.

---

## Headline

| Run | Collected | **Failed** | Passed | Skipped | Duration |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Clean committed checkpoint | 1012 | 129 | 873 | 10 | 109s |
| Working tree, before this phase | 1013 | 133 | 874 | 6 | 153s |
| **Working tree, after this phase** | **1027** | **108** | **913** | **6** | **157s** |

**−25 failures, +39 passing, 0 regressions.** Collected rises 1013 → 1027 from the 14 new behavioural tests.

## Regression check

```
before=133  after=108  delta=-25
NEWLY FAILING (regressions introduced): 0
FIXED: 25
```

Nothing that previously passed now fails.

### The 25 fixed

| Suite | Count |
| :--- | ---: |
| `test_uniform_matte.py` | 17 |
| `test_uniform_review_gate.py` | 5 |
| `test_v12_4_quality_validation.py` | 3 |

Including `test_v12_4_smoothed_skin_texture_fails_validation`, `test_v12_4_removed_bindi_fails_validation`, `test_v12_4_mandatory_check_gating`, `test_schp_foreground_is_never_removed_by_scene_colour_cleanup`, `test_transparent_export_keeps_subject_and_clears_background`, and all five `MeasureExposedNeckTests`.

---

## Classification of the 108 remaining

| Class | Before | After |
| :--- | ---: | ---: |
| F — implementation defect | 111 | **91** |
| B — retired-architecture test | 6 | 6 |
| D — missing/stale fixture | 5 | 5 |
| E — test-harness | 8 | **3** |
| C — restricted-model prevention | 3 | 3 |

By assertion kind:

| | Before | After |
| :--- | ---: | ---: |
| Source-text assertions | 59 | 59 |
| **Behavioural** | **74** | **49** |

**Behavioural failures fell by a third (74 → 49).** Source-text assertions are unchanged — none were touched, and they remain the largest single block at **55% of all remaining failures**.

### Behavioural failures by module

| Module | Count |
| :--- | ---: |
| `test_uniform_prompt.py` | 11 |
| `test_v12_7_dynamic_background_regression.py` | 6 *(all one missing fixture)* |
| `test_v12_5_passport_framing.py` | 5 |
| `test_uniform_composite.py` | 4 |
| `test_studio_quality_gates.py` | 3 |
| `test_accessory_v2.py`, `test_v12_3_fidelity.py` | 2 each |
| 16 further modules | 1 each |

---

## What the number means now

The remaining 108 are not 108 defects:

- **59** are source-text assertions against refactored code — they break on wording changes, not behaviour.
- **6** are one missing upload fixture.
- **6** are retired-architecture tests now superseded by `tests/test_retired_vl_architecture.py` but not yet removed (deliberately — the brief forbids deleting tests).
- **3** are the residual harness class.

A defensible count of **distinct underlying problems is roughly 12–18**, concentrated in passport framing, compositing, the pale-accessory matte defect, and the `white_buttons` detector.

## Preserved

Private review, private submit, approved-only delivery, commercial licensing enforcement, School-ID adaptive framing and v13.3.44 compositing all pass with **zero** failures. No photographic evidence, frozen case, model, threshold or admission record was altered. Zero Qwen inferences.
