# Stale Mock Target Audit

Phase: Final Test Reliability Audit — section 2
Checkpoint: `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`, branch `v13.3-production-stabilization`
Scope: **test files only** for the audit itself. One production change was later
authorised separately and applied — P0 option 1, recorded in
[ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md](ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md).
No inference, no permits, no downloads.

## Definition applied

> A test must not pass merely because it mocks a module that production does not import.

Each of the ten mock sites was audited on four questions:

1. Which symbol does the production code under test actually import?
2. Does the patch target intercept that call?
3. Is the mock ever invoked at runtime?
4. Does an explicit assertion prove the mocked call occurred?

Answers were obtained by (a) parsing `pipelines/qwen_edit_pipeline.py` with `ast`
to list the imports inside each method's own line range, and (b) running the
method with a counting `Mock` and reading `call_count` — not by reading comments,
which in this file are regression notes and in several cases describe the
pre-retirement architecture.

## Production import resolution

| Method under test | Lines | Imports it actually resolves |
|---|---|---|
| `_crop_school_passport_portrait` | 1461–1876 | `phase2_planner.get_admitted_face_app` |
| `_replace_flat_border_background_strict` | 4713–5256 | `phase2_planner.get_admitted_face_app`, `phase2_planner.parse_body_parts_admitted`, `phase2_planner` (×2) |
| `_reduce_uniform_hair_sun_glare` | 5685–5774 | `phase2_planner.get_admitted_face_app`, `phase2_planner.parse_body_parts_admitted` |
| `_has_selected_solid_background` | 7451–7672 | `phase2_planner.parse_body_parts_admitted` |
| `_lock_uniform_garment_from_rough` | 8237–8394 | **`pipelines.schp_service` — `CLOTHING_LABELS, parse`** |
| `uniform_hair_face_compositor` module | — | `phase2_planner.get_admitted_face_app` (6 sites) |

Module-wide totals in `qwen_edit_pipeline.py`: `schp_service` references **1**,
`parse_body_parts_admitted` **22**, `get_admitted_face_app` **20**.
`photo_restoration import _get_insight_app` **0**.

So there is exactly **one** un-migrated restricted import left in the uniform
pipeline, and it is inside the garment lock.

## Findings per site

### Category A — the patch target was never reached (6 sites)

The mock was installed on a module production no longer imports. The real
admitted code ran against a synthetic fixture, so the assertions were measuring
the approximate YuNet parser's output, not the labels the test author wrote.

| Test | Old target | Correct target | Probe |
|---|---|---|---|
| `test_uniform_fit_and_halo.py:63` | `pipelines.schp_service.parse` | `phase2_planner.parse_body_parts_admitted` | `schp_calls: 0`, `admitted_calls: 1` → NEVER_INVOKED |
| `test_uniform_fit_and_halo.py:90` | `pipelines.schp_service.parse` | `phase2_planner.parse_body_parts_admitted` | NEVER_INVOKED |
| `test_uniform_crop.py:381` | `photo_restoration._get_insight_app` | `phase2_planner.get_admitted_face_app` | target symbol absent from the module under test |
| `test_uniform_swap_regression.py:433` | `photo_restoration._get_insight_app` | `phase2_planner.get_admitted_face_app` | compositor imports the admitted loader at 6 sites |
| `test_uniform_sunlight_repair.py:69` (face) | `sys.modules["pipelines.photo_restoration"]` | `phase2_planner.get_admitted_face_app` | replacing the module left the stub unused |
| `test_uniform_sunlight_repair.py:69` (labels) | `sys.modules["pipelines.schp_service"]` | `phase2_planner.parse_body_parts_admitted` | same |

All six were retargeted and each now carries an explicit
`assertGreater(mock.call_count, 0, …)`. Verified individually:

```
tests/test_uniform_fit_and_halo.py      4 passed
tests/test_uniform_crop.py             15 passed
tests/test_uniform_sunlight_repair.py   2 passed
tests/test_uniform_swap_regression.py::test_unit_compositor_exceptions_produce_blocking_defects  1 passed
```

### Category B — the patch target *is* reached, and that is the defect (4 sites)

All four `tests/test_uniform_garment_lock.py` mocks genuinely intercept, because
`_lock_uniform_garment_from_rough` still does
`from pipelines.schp_service import CLOTHING_LABELS, parse`
([pipelines/qwen_edit_pipeline.py:8249](pipelines/qwen_edit_pipeline.py#L8249)).
Probe: `{"calls": 2, "verdict": "INVOKED"}`.

These tests are not stale. They were **concealing a production defect** — see
[ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md](ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md).
That defect has since been fixed under P0 option 1: the method now raises
`UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED` instead of returning its own input. The
same report records a severity correction — the method has no live caller, so
the no-op was latent rather than active.

The four sites were converted to a shared `_schp_stub(*returns)` helper whose
docstring records why the stub is legitimate, and each test now asserts the stub
was consulted — so the day the import is migrated these tests fail loudly
instead of quietly testing nothing. Verified: `4 passed`.

## New behavioural coverage added

`tests/test_retired_vl_architecture.py` gained `GarmentLockUnderRestriction`,
now **5 tests** after the P0 fix: SCHP parse raises; the garment lock raises
`UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED`; the message names the retired
dependency; `_enforce_template_garment_lock` propagates rather than
re-swallowing; and the retired import is still present (the tripwire that fires
when the import is migrated). Full module: **19 passed**.

`tests/test_uniform_garment_lock.py` gained `GarmentLockFailureIsLoud`
(2 tests) covering the two degenerate-mask paths that also used to return
`generated` unchanged. Full module: **6 passed**.

## Combined verification

```
tests/test_uniform_garment_lock.py tests/test_uniform_fit_and_halo.py
tests/test_uniform_crop.py tests/test_uniform_sunlight_repair.py
tests/test_uniform_matte.py tests/test_uniform_review_gate.py
tests/test_v12_4_quality_validation.py tests/test_retired_vl_architecture.py
→ 3 failed, 96 passed
```

The 3 failures are pre-existing and unrelated to mock targeting
(`test_strict_flat_background_keeps_blue_clothing_and_pale_accessory`,
`test_bypass_log_no_longer_claims_a_bypass`,
`test_v12_4_white_buttons_fails_validation`). They were failing before this
work and are carried into class D/E in
[REMAINING_108_TEST_FAILURE_CLASSIFICATION.md](REMAINING_108_TEST_FAILURE_CLASSIFICATION.md).

## What this audit does not claim

- Retargeting a mock does not validate the production behaviour it stubs. The
  six Category A tests now exercise the algorithm they intended to exercise;
  whether that algorithm is correct on real photographs is a separate question.
- No threshold was relaxed and no test was deleted or skipped to improve the
  count.
