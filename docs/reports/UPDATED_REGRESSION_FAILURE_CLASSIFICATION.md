# Updated Regression Failure Classification

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
Classification from JUnit XML (exact `<testcase>` → `<failure>` pairing). Supersedes `COMPLETE_REGRESSION_FAILURE_CLASSIFICATION.md`.

| | Clean checkpoint | Worktree before | **Worktree after** |
| :--- | ---: | ---: | ---: |
| Collected | 1012 | 1013 | **1027** |
| Failed | 129 | 133 | **108** |
| Passed | 873 | 874 | **913** |

---

## A new class the earlier triage missed

The dominant cause of the "implementation defects" was **stale mock targets**, not broken code. Production migrated from restricted models to admitted ones; the tests kept patching the retired module, so the real admitted component ran against synthetic fixtures it cannot segment.

| Retired patch target | Admitted target production imports |
| :--- | :--- |
| `pipelines.schp_service.parse` | `pipelines.phase2_planner.parse_body_parts_admitted` |
| `pipelines.photo_restoration._get_insight_app` | `pipelines.phase2_planner.get_admitted_face_app` |

Across the suite: **48 occurrences in 8 modules**.

| Module | Occurrences | Addressed |
| :--- | ---: | :--- |
| `test_uniform_matte.py` | 31 | **yes** |
| `test_v12_4_quality_validation.py` | 6 | **yes** |
| `test_uniform_garment_lock.py` | 4 | no — already passing |
| `test_uniform_fit_and_halo.py` | 2 | no |
| `test_v12_5_passport_framing.py` | 2 | **yes** |
| `test_uniform_crop.py`, `test_uniform_sunlight_repair.py`, `test_uniform_swap_regression.py` | 1 each | no |

Proof the production code was correct throughout (`scratch/_matte_mock_probe.py`, unmodified helper, same fixture):

```
A) patch pipelines.schp_service      → pixel(40,90) = (4,126,246)   ✗
B) patch pipelines.phase2_planner    → pixel(40,90) = (35,48,76)    ✓
```

---

## Class totals

| Class | Clean | Before | **After** |
| :--- | ---: | ---: | ---: |
| A. Active production functionality defect | — | — | **~12–18** (subset of F) |
| B. Retired-architecture test | 2 | 6 | 6 |
| C. Restricted-model loading prevention | 3 | 3 | 3 |
| D. Missing or stale fixture | 5 | 5 | 5 |
| E. Test-infrastructure | 8 | 8 | **3** |
| F. Implementation defect | 111 | 111 | **91** |

By assertion kind:

| | Before | **After** |
| :--- | ---: | ---: |
| Source-text assertions | 59 | 59 |
| Behavioural | 74 | **49** |

---

## The 54 source-text assertions, classified as required

Of the 59 remaining source-text failures:

| Sub-class | Count | Disposition |
| :--- | ---: | :--- |
| **S1 — pins retired restricted architecture** (`VL_CACHE_VERSION`, `_analysis_cache_path`, `_HAIR_RETRY_PROMPT`, `normalize_hair_accessories`, `review_uniform`, SCHP log strings) | ~14 | **Superseded** by `tests/test_retired_vl_architecture.py`. Not deleted |
| **S2 — pins current prompt/code wording that was refactored** (`image_input=person_conditioning`, `generation_cfg_scale = 1.0`, `premeasured_source_neck_ratio = …`) | ~35 | Convert to behavioural assertions; large job, ongoing hygiene |
| **S3 — pins UI markup** (`id="enhance-prompt-mode"`) | ~2 | Convert to a rendered-DOM assertion |
| **S4 — `ValueError: substring not found`** from `source.index(...)` | 6 | Harness fragility |

Per the brief, no test was deleted. S1 is superseded by 14 new behavioural tests that assert the *intended* restricted/fallback behaviour:

- restricted loaders fail closed (SCHP ×3 paths, InsightFace direct **and** via the legacy orchestrator fallback, CodeFormer)
- the retired VL model directory and cache constant no longer exist
- permitted fallback runs, and labels itself `"geometry fallback"`
- `analyze()` never claims `source == "qwen2.5-vl"`
- `"geometry fallback"` is not in `admitted_sources`, and an unadmitted plan stops generation before diffusion

---

## Class E resolved from 8 to 3

`tests/test_uniform_review_gate.py::_load_measure()` exec'd a production method into a 3-name namespace, so legitimate module-scope references raised `NameError` **inside the helper's own `except` handler**. Verified present in production: `logger` (`qwen_edit_pipeline.py:49`), `QwenEditPipeline.deduct_neck_and_shoulders_bisenet` (`:7343`), `fit_prompt_to_token_budget` (`:111`).

Namespace widened with a no-op logger and a stand-in whose BiSeNet path is unavailable, so the helper takes its documented fallback. **No production behaviour changed.** 6 failed → 1 (the remaining one is S2).

---

## Remaining genuine defects, prioritised

| Area | Count | Example |
| :--- | ---: | :--- |
| Passport framing (v12.5) | 5 | `actual_head_height 274.0 must match chin_y - crown_y (370)` |
| Compositing | 4 | shoulder width, connector painting, pixel tuples |
| Matte — pale accessory | 1 | `_replace_flat_border_background_strict` drops a border-connected flower even when labelled |
| `white_buttons` detector | 1 | separate from texture |
| Studio quality gates | 3 | `'PASS' != 'FAIL'` |

The pale-accessory defect was isolated with `scratch/_strict_probe.py` and confirmed **not** to be mock drift — it reproduces with the admitted parser correctly stubbed.
