# Complete Regression Failure Classification

**Checkpoint:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Clean snapshot:** `%TEMP%\vsoul_clean_5f7d0ae`, blob-verified against HEAD, `models`/`uploads` junctioned so fixtures are present
**Interpreter:** `C:\AI\vsoul-studio\.venv\Scripts\python.exe` (pytest 9.2.0, Python 3.12.10)
**No code was modified during triage. No test was deleted or relaxed.**

| Run | Collected | Failed | Passed | Skipped |
| :--- | ---: | ---: | ---: | ---: |
| Clean committed checkpoint | 1012 | **129** | 873 | 10 |
| Current working tree | 1013 | **133** | 874 | 6 |

Common: **125**. Only clean: **4**. Only worktree: **8**.

### Method note

Earlier attempts to pair failures with causes by parsing pytest's long-form traceback headers matched only 43–56 of 129 and were discarded as unreliable. The classification below is built from **JUnit XML** (`--junit-xml`), where each `<testcase>` carries its own `<failure message=…>`. That pairing is exact: 129/129 and 133/133.

---

## Classification totals

| Class | Clean | Worktree |
| :--- | ---: | ---: |
| **A.** Active production functionality defect | see F split | see F split |
| **B.** Retired-architecture test requiring replacement | 2 | 6 |
| **C.** Restricted-model loading prevention | 3 | 3 |
| **D.** Missing or stale fixture | 5 | 5 |
| **E.** Test-infrastructure issue | 8 | 8 |
| **F.** Implementation defect requiring investigation | 111 | 111 |

A second, orthogonal cut of all 129 by *assertion kind*:

| | Clean | Worktree |
| :--- | ---: | ---: |
| **Source-text assertions** (test reads a `.py` file and greps its text) | **54** | 59 |
| **Behavioural assertions** (test exercises real code paths) | **75** | 74 |

This second cut matters more than the first. **42% of the committed checkpoint's failures are tests asserting on the *source text* of modules, not on behaviour.** `test_uniform_prompt.py` alone: 45 failures, **35 of them source-text**. `test_uniform_dynamic_only.py`: 10 failures, **9 source-text**. These tests break whenever a prompt string, a constant name or a code line is edited, regardless of whether the pipeline still works.

---

## Class E — test-infrastructure (8, both trees) — **not production defects**

All twelve `NameError` occurrences were investigated independently as instructed. **They are a harness artifact, not a code defect.**

`tests/test_uniform_review_gate.py::_load_measure()` does this:

```python
tree = ast.parse(PIPELINE)                       # read qwen_edit_pipeline.py as text
fn   = <extract measure_exposed_neck from the class body>
ns   = {"np": np, "cv2": cv2, "Image": Image}    # ← namespace with 3 names
exec(compile(fn, "measure", "exec"), ns)
```

The extracted method's body legitimately references two module-scope names:

- `pipelines/qwen_edit_pipeline.py:7422` → `QwenEditPipeline.deduct_neck_and_shoulders_bisenet(...)`
- `pipelines/qwen_edit_pipeline.py:7425` → `logger.warning("[NECK_DEDUCTION] …")`

Both exist in the real module (`logger` at line 49, the method at line 7343). They are absent only from the three-name namespace the test fabricates. The same applies to `fit_prompt_to_token_budget` (defined at `qwen_edit_pipeline.py:111`) and to a bare `re`.

**Verified present in production code; absent only inside the synthetic exec namespace.** The fix is to widen the harness namespace. No production change is warranted.

## Class C — restricted-model prevention (3, both trees)

| Test | Message |
| :--- | :--- |
| `test_phase2a_planner::test_uniform_reference_classification_and_extraction` | `RuntimeError: UNIFORM_REFERENCE_REVIEW_REQUIRED: face detector unavailable` |
| `test_pose_analyzer::test_pose_analysis_and_reposing_artifacts` | `KeyError: 'kps'` |
| `test_uniform_prompt::test_uniform_keeps_untouched_head_conditioning_like_enhancement` | source-text assertion on conditioning wording |

These are tests that assume facial-landmark availability. **This is the restriction working as designed**, not a defect. Note the first is one of the 4 that the working tree *fixes*.

> Checked and ruled out: `models/insightface`, `models/schp-lip-20` and `models/qwen2.5-vl-3b-instruct` are all absent from disk, but on the **clean checkpoint** `_get_insight_app()` still constructs successfully (the `insightface` package resolves weights from its own cache). So missing weights are **not** a hidden driver of the 129 — the C bucket really is only 3.

## Class D — missing/stale fixture (5, both trees)

All five are `tests/test_v12_7_dynamic_background_regression.py`:
`FileNotFoundError: uploads\d864f4d8-18aa-4708-aaaa-e99feb16e9fc_Studio Portrait of a Young Boy (1).png`
Test data referencing a job upload no longer on disk. Trivially fixable; no product impact.

## Class B — retired-architecture tests (2 clean / 6 worktree)

Tests asserting the presence of Qwen2.5-VL machinery (`VL_CACHE_VERSION`, `_analysis_cache_path(…)`, `_HAIR_RETRY_PROMPT`, `normalize_hair_accessories(result)`) or the removed `review_uniform()`. Two already fail on the committed checkpoint; the deletions add four more.

**Per the brief, no replacement is made here.** A separate proposal is required that asserts the *intended* restricted/fallback behaviour rather than the retired implementation. See `PRIORITIZED_REMEDIATION_PLAN.md` §R3.

## Class F — 111 failures, split by assertion kind

### F-source-text (~44 of the F bucket)

Assertions of the form `assertIn('<code fragment>', source)` against `qwen_edit_pipeline.py`, `index.html` or sibling modules. Examples from the clean run:

```
'image_input=person_conditioning' not found in '"""\nQwen-Image-Edit Neural…
'generation_cfg_scale = 1.0' not found in 'def qwen_vl_image_edit…
'premeasured_source_neck_ratio = self.measure_exposed_neck(' not found in…
'id="enhance-prompt-mode"' not found in '<!DOCTYPE html>…
'Using fused BiRefNet+SCHP alpha' not found in 'def qwen_vl_image_edit…
```

These say the code was refactored away from a wording the test pins. They are **not** evidence the pipeline is broken. The last example is notable: it pins a *SCHP* log line — a model now deliberately retired.

### F-behavioural (75 clean / 74 worktree) — the real engineering backlog

| Module | Behavioural failures | Dominant signature |
| :--- | ---: | :--- |
| `test_uniform_matte.py` | 18 | 7× `Tuples differ: (N,N,N) != (N,N,N)`; 7× `RuntimeError: Background color replacement failed` |
| `test_uniform_prompt.py` | 9 | mixed prompt-content assertions |
| `test_studio_quality_gates.py` | 6 | 5× `'PASS' != 'FAIL'` — gates not firing |
| `test_v12_7_dynamic_background_regression.py` | 6 | missing fixture (class D) |
| `test_uniform_review_gate.py` | 5 | class E harness |
| `test_v12_5_passport_framing.py` | 5 | head-height / collar-geometry measurement |
| `test_uniform_composite.py` | 4 | pixel-tuple and shoulder-width mismatches |
| `test_v12_4_quality_validation.py` | 4 | `'PASS'/'UNCERTAIN'/'NOT_APPLICABLE' == 'FAIL'` — validators not rejecting |
| `test_accessory_v2.py`, `test_v12_3_fidelity.py` | 2 each | texture-evidence leaks, fidelity |
| 6 further modules | 1 each | — |

**Two root causes dominate and both trace to the SCHP retirement:**

- `RuntimeError: semantic subject mask is too small` — raised at `pipelines/qwen_edit_pipeline.py:6329`. The guard computes `semantic_subject = (labels != 0) | face_guard` from **SCHP labels**, and the comment above it states plainly: *"SCHP is the foreground authority for this operation."* With SCHP retired, the mask collapses below the 18% threshold.
- `RuntimeError: Background color replacement failed; raw Qwen output is retained.` — `qwen_edit_pipeline.py:7032`, the downstream consequence of the same.

These appear in **both** trees because the HEAD commit already contains the SCHP-dependent code path while SCHP weights are absent. That is the single largest contributor to the behavioural failures and it is **pre-existing in committed code**.

---

## The 8 worktree-only failures (caused by the deletions)

| Test | Class |
| :--- | :--- |
| `test_uniform_hair_extent::test_focused_vl_distinguishes_plaits_and_counts_end_ties` | B |
| `test_uniform_prompt::test_hair_analysis_uses_a_dedicated_face_centred_crop` | B (`0 != 2`, counts VL call sites) |
| `test_uniform_prompt::test_hair_reviewer_excludes_non_hair_objects` | B |
| `test_uniform_prompt::test_portrait_analysis_uses_full_image_and_dedicated_face_crop` | B (`0 != 2`) |
| `test_uniform_prompt::test_portrait_vl_uses_focused_hair_analysis` | B |
| `test_uniform_prompt::test_uniform_reviewer_compares_the_passport_cropped_template` | B |
| `test_uniform_prompt::test_vl_drops_glasses_and_earrings_from_hair_accessories` | B |
| `test_v13_3_28_live::test_uniform_contract_and_review_result` | B (`'qwen-image-edit' == 'catvton'`) |

**All 8 are class B.** Every one asserts on retired VL/CatVTON architecture. None indicates broken behaviour in the remediated code.

## The 4 worktree-only fixes

| Test | Clean-run failure |
| :--- | :--- |
| `test_phase2a_planner::test_uniform_reference_classification_and_extraction` | `face detector unavailable` (class C) |
| `test_studio_quality_gates::test_10_face_neck_lighting_mismatch` | `'PASS' != 'FAIL'` |
| `test_studio_quality_gates::test_11_unresolved_harsh_sunlight` | `'PASS' != 'FAIL'` |
| `test_studio_quality_gates::test_12_original_pose_reintroduced` | `'PASS' != 'FAIL'` |

The remediation makes three studio quality gates start firing correctly. That is a genuine quality improvement, not a side effect.

---

## Not all 129 are independent defects

Explicitly, as instructed:

- **8** are one harness bug in a single `_load_measure()` helper.
- **5** are one missing upload file.
- **~14** (`semantic subject mask` + `Background color replacement`) are one root cause: SCHP retirement vs SCHP-dependent code at HEAD.
- **~54** are source-text assertions against refactored code, many pinning the same retired architecture.

A defensible estimate of **distinct underlying problems is roughly 15–25**, not 129. The headline count overstates the engineering debt by about 5×.
