# Focused Regression Report

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Runner:** `.venv\Scripts\python.exe -m pytest` (pytest 9.2.0, Python 3.12.10)
**Scope:** matte, compositing, quality validation, framing, review gate, restricted-model behaviour, private review, delivery, licensing.
All counts are observed, not estimated.

---

## Per-suite, before and after

| Suite | Before | After |
| :--- | :--- | :--- |
| `test_uniform_matte.py` | 18 failed / 21 passed | **1 failed / 38 passed** |
| `test_v12_4_quality_validation.py` | 4 failed / 2 passed | **1 failed / 5 passed** |
| `test_uniform_review_gate.py` | 6 failed / 6 passed | **1 failed / 11 passed** |
| `test_v12_5_passport_framing.py` | 5 failed / 2 passed | 5 failed / 2 passed |
| `test_retired_vl_architecture.py` *(new)* | — | **14 passed / 0 failed** |

## Combined focused run

```
pytest tests/test_uniform_matte.py tests/test_uniform_composite.py \
       tests/test_v13_3_44_compositing.py tests/test_v12_4_quality_validation.py \
       tests/test_v12_5_passport_framing.py tests/test_uniform_review_gate.py \
       tests/test_retired_vl_architecture.py tests/test_private_browser_review.py \
       tests/test_private_submit.py tests/test_approved_only_delivery.py \
       tests/test_commercial_license_enforcement.py tests/test_school_id_adaptive_framing.py \
       -q --no-header --tb=no

→ 12 failed, 165 passed, 1 warning in 26.36s
```

### Clean in this run

- `test_private_browser_review.py`, `test_private_submit.py`, `test_approved_only_delivery.py` — private review and approved-only delivery, **0 failures**
- `test_commercial_license_enforcement.py` — **0 failures**, including the added `test_schp_loading_is_unavailable`
- `test_school_id_adaptive_framing.py` — **0 failures**
- `test_v13_3_44_compositing.py` — **0 failures**
- `test_retired_vl_architecture.py` — **14/14**

### The 12 remaining

| Test | Nature |
| :--- | :--- |
| `test_uniform_matte::test_strict_flat_background_keeps_blue_clothing_and_pale_accessory` | **genuine defect** — pale accessory lost (see `UNIFORM_MATTE_RECOVERY_REPORT.md`) |
| `test_uniform_composite` ×4 | behavioural — pixel tuples, shoulder width, connector painting |
| `test_v12_4::test_v12_4_white_buttons_fails_validation` | behavioural — separate detector from texture |
| `test_v12_5_passport_framing` ×5 | behavioural — head-height crown-to-chin, collar geometry, accessory detection, job isolation |
| `test_uniform_review_gate::test_bypass_log_no_longer_claims_a_bypass` | source-text assertion |

The five framing failures were re-checked after retargeting their mocks and are **not** mock drift — e.g. `actual_head_height 274.0 must match chin_y - crown_y (370), not tight bbox height (150)`. Genuine measurement defects, left for triage.

---

## Verification that the fix was real, not a mock loosened

Three independent probes, all against **unmodified** production code:

- `scratch/_matte_feasibility.py` — admitted components clear the 18% subject floor on **7/7** frozen acceptance photographs (YuNet 0.47–0.60, BiRefNet 0.51–0.64).
- `scratch/_matte_mock_probe.py` — same fixture, same helper: stale target fails, correct target passes.
- `scratch/_texture_probe2.py` — stale target → `PASS score 1.0`; correct target → `FAIL score 0.0` with the `excessive_skin_smoothing` defect raised.

No threshold was changed. No assertion was weakened. No test was deleted.
