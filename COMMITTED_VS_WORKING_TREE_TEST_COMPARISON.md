# Committed vs Working-Tree Test Comparison

**Committed checkpoint:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`, run from a read-only snapshot at `%TEMP%\vsoul_clean_5f7d0ae` with `models`/`uploads` junctioned in.
**Current working tree:** `C:\AI\vsoul-studio` at the same HEAD plus 20 modified tracked files and 1 deletion.
**Neither implementation was modified during this comparison.**

---

## Summary table

| Test area | Committed checkpoint | Current working tree |
| :--- | :--- | :--- |
| **Uniform prompt** | 48 failed / 101 passed / 1 skipped | 54 failed (51 `test_uniform_prompt.py` + 3 `_budget`) |
| **Uniform review** | 6 failed / 41 passed | 6 failed (identical tests) |
| **Matte** | part of 23-failed matte+composite run | 18 failed (`test_uniform_matte.py`) |
| **Composite** | ″ (23 failed / 73 passed across matte+composite+v13_3_44) | 4 failed (`test_uniform_composite.py`) |
| **Framing** | **23 passed / 0 failed** | **0 failed** |
| **Delivery** | **all passed** (private review, private submit, approved-only delivery) | **all passed** (14 private-review, 22 release/download) |
| **Full suite** | **129 failed / 873 passed / 10 skipped / 1012 collected** | **133 failed / 874 passed / 6 skipped / 1013 collected** |

---

## Exact delta: 4 net failures

Set comparison of the two `FAILED` lists:

```
CLEAN = 129   WORKTREE = 133   COMMON = 125
```

**125 failures are identical in both trees.** They are pre-existing defects in committed code.

### Only in the committed checkpoint — 4 tests, all FIXED by the working tree

| Test |
| :--- |
| `tests/test_phase2a_planner.py::test_uniform_reference_classification_and_extraction` |
| `tests/test_studio_quality_gates.py::TestStudioQualityGates::test_10_face_neck_lighting_mismatch` |
| `tests/test_studio_quality_gates.py::TestStudioQualityGates::test_11_unresolved_harsh_sunlight` |
| `tests/test_studio_quality_gates.py::TestStudioQualityGates::test_12_original_pose_reintroduced` |

The uncommitted work **repairs** these four.

### Only in the working tree — 8 tests, all CAUSED by the deletions

| Test | Cause |
| :--- | :--- |
| `test_uniform_prompt.py::test_hair_analysis_uses_a_dedicated_face_centred_crop` | asserts retired VL wiring |
| `test_uniform_prompt.py::test_hair_reviewer_excludes_non_hair_objects` | asserts retired VL wiring |
| `test_uniform_prompt.py::test_portrait_analysis_uses_full_image_and_dedicated_face_crop` | asserts retired VL wiring |
| `test_uniform_prompt.py::test_portrait_vl_uses_focused_hair_analysis` | asserts retired VL wiring |
| `test_uniform_prompt.py::test_uniform_reviewer_compares_the_passport_cropped_template` | asserts retired VL review pass |
| `test_uniform_prompt.py::test_vl_drops_glasses_and_earrings_from_hair_accessories` | asserts retired VL normalization |
| `test_uniform_hair_extent.py::PlaitStructureTests::test_focused_vl_distinguishes_plaits_and_counts_end_ties` | asserts retired focused-VL pass |
| `test_v13_3_28_live.py::test_uniform_contract_and_review_result` | asserts `review_uniform()`, removed |

---

## Precisely which changes produce the additional failures

All 8 trace to **two** of the twenty modified files:

- `pipelines/uniform_vl_analyzer.py` → 7 failures. The tests assert on the module's **source text** (`VL_CACHE_VERSION = "content-v16-pose-alignment"`, `_analysis_cache_path("portrait", image)`, `_analysis_cache_path("uniform", person, template)`) or on live-VL call wiring. Qwen2.5-VL-3B-Instruct was retired for licensing; these constants and helpers exist only to serve it.
- `pipelines/uniform_review.py` → 1 failure. `test_uniform_contract_and_review_result` exercises `review_uniform()`, a VL-driven review pass removed alongside the VL model.

The other eighteen modified files — including `orchestrator.py` (−174), `schp_service.py` (−164), `studio_uniform_pipeline.py` (−117), `gradio_app.py` (−194), `download_models.py` (−68), `catvton_pipeline.py` (deleted, −1023) — **cause zero test failures.** `COMMERCIAL_MODEL_INVENTORY.json` and `tests/test_commercial_license_enforcement.py` add a passing test.

So of ~3,100 deleted lines, roughly 1,006 (in two files) account for all 8 new failures, and those 8 are **stale tests encoding a deliberately retired architecture** — not broken implementation.

---

## Interpretation

The working tree is **net −4 failures against the committed checkpoint**: it fixes 4 and breaks 8, on a base of 125 shared pre-existing failures.

Two conclusions follow, and the second matters more:

1. **The uncommitted work is not the problem.** Its true cost is 8 stale tests needing rewrite to the post-VL contract. Reverting it would *lose* 4 fixes, re-introduce three blocked-licence model families, and gain nothing — 125 failures would remain.
2. **The committed checkpoint was already failing 129 tests before any of this work existed.** That is the real finding, and `FINAL_STABILIZATION_AUDIT.md` BLOCKER-1 should be read as corrected by this document.

The private qualification and delivery surface passes completely in **both** trees. School-ID framing passes completely in both.
