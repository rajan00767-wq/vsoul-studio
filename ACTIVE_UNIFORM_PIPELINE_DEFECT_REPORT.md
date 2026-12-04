# Active Uniform Pipeline Defect Report

Scope as prioritised in the brief: active Uniform Swap, prompt construction, matte generation, compositing, framing, private review. Evidence is the clean committed checkpoint (129 failures) cross-checked against the working tree (133). No code was modified.

---

## Priority ranking

| # | Area | Status | Behavioural failures |
| --: | :--- | :--- | ---: |
| 1 | **Matte generation** | **BROKEN at HEAD** | 18 |
| 2 | **Quality gates / validators** | **NOT FIRING at HEAD** | 10 |
| 3 | **Compositing** | **DEGRADED at HEAD** | 4 |
| 4 | **Framing** | **DEGRADED at HEAD** | 5 |
| 5 | **Prompt construction** | mostly source-text noise | 9 |
| 6 | **Private review** | **HEALTHY** | 0 |

---

## 1. Matte generation — the single largest defect cluster

18 behavioural failures in `tests/test_uniform_matte.py`, identical in both trees.

```
7×  RuntimeError: Background color replacement failed; raw Qwen output is retained.
7×  AssertionError: Tuples differ: (N, N, N) != (N, N, N)
2×  AssertionError: np.False_ is not true
1×  AssertionError: False is not true
1×  AssertionError: N not less than N
```

**Root cause traced to source.** `pipelines/qwen_edit_pipeline.py:6329`:

```python
# SCHP is the foreground authority for this operation. Later
# GrabCut and colour cleanup may recover label-0 hair/accessory
# fringe, but they must never erase pixels SCHP already identified
# as face, hair, neck, clothing, arms, or accessories.
semantic_subject = (labels != 0) | (detected_face_guard > 0)
subject = semantic_subject.astype(np.uint8)
if np.count_nonzero(subject) < subject.size * .18:
    raise RuntimeError("semantic subject mask is too small")
```

`labels` comes from SCHP. The code comment names SCHP as *the foreground authority*. `models/schp-lip-20` is absent from disk and, in the working tree, `schp_service.parse()` raises `LICENSE_UNVERIFIED` unconditionally. The mask therefore falls below the 18% floor and the guard fires. The 7 `Background color replacement failed` errors at `qwen_edit_pipeline.py:7032` are the downstream consequence of the same collapse.

**Consequence:** background replacement — the core of the School-ID deliverable — cannot complete on the committed checkpoint. The `Tuples differ: (N,N,N)` failures are the delivered background colour not matching the requested RGB.

**This is pre-existing in committed code.** It is not caused by the licensing remediation; the remediation makes the same dependency explicit rather than silently absent.

## 2. Quality gates and validators are not rejecting

```
test_studio_quality_gates.py      5× 'PASS' != 'FAIL'
test_v12_4_quality_validation.py  'PASS' == 'FAIL', 'UNCERTAIN' == 'FAIL',
                                  'NOT_APPLICABLE' == 'FAIL', 'NOT_APPLICABLE' in ('UNCERTAIN','FAIL')
test_v12_5_passport_framing.py    'PASS' in ('FAIL','UNCERTAIN')
```

Every one is a gate returning **PASS where the test requires FAIL**. These are the detectors for removed bindi, white buttons, smoothed skin texture, face/neck lighting mismatch, unresolved harsh sunlight and reintroduced original pose.

**`test_v12_4_quality_validation.py::test_v12_4_smoothed_skin_texture_fails_validation` fails on the clean checkpoint.** The detector that is supposed to catch smoothed skin is not firing — which bears directly on the open facial-smoothing finding: the product has a smoothing detector, and at HEAD it returns PASS.

Three of these gates (`test_10`, `test_11`, `test_12`) **start working** in the current working tree. That is one of the remediation's four fixes.

## 3. Compositing — 4 behavioural failures

```
Lists differ: [N, N, N, N] != [N, N, N, N]
Tuples differ: (N, N, N) != (N, N, N)
(N, N, N) == (N, N, N)                      (assertNotEqual that should differ)
N.N not greater than or equal to N.N : clipped shoulder rows were not …
```

Pixel-level colour and geometry mismatches plus a shoulder-width recovery regression. Consistent with degraded matte input from §1 rather than being independent.

## 4. Framing — 5 behavioural failures

```
actual_head_height N.N must match chin_y - crown_y (N)
assert 'rejected_incompatible_collar_geometry' in ['v13_3_1_transformation…']
assert 'preserve the exact existing hair accessories from image N' in …
assert False is True
assert 'PASS' in ('FAIL','UNCERTAIN')
```

Head-height measurement (crown-to-chin, not bbox) and collar-geometry rejection are not behaving as specified. Note `test_school_id_adaptive_framing.py`, `test_v13_3_29_school_id.py`, `test_natural_school_id.py` and `test_v13_3_37_adaptive_framing.py` **all pass 23/23** — the adaptive School-ID framing path specifically is healthy; the failures are in the older v12.5 passport-framing suite.

## 5. Prompt construction — mostly measurement artifact

45 failures in `test_uniform_prompt.py` on the clean checkpoint, but **35 are source-text assertions** (`assertIn('<code fragment>', source)`). Only 9 are behavioural. The headline number badly overstates prompt-path breakage.

Genuine behavioural items worth attention:

```
'head is already frontal' not found in 'Edit one person; ke…'
'retained_arm_generation_instruction' not found in 'generated_pr…'
'retained_hair_generation_lock' not found in 'generated_prompt =…'
ValueError: substring not found                                   ×6
```

The six `ValueError: substring not found` are tests doing `source.index(...)` on pipeline text — harness fragility, not product defects.

## 6. Private review — healthy, no defects

All private-review, private-submit and approved-only-delivery tests pass in **both** trees:

| Suite | Clean | Worktree |
| :--- | :--- | :--- |
| `test_private_browser_review.py` + `test_private_submit.py` | pass | 14 passed |
| `test_approved_only_delivery.py` + release/download | pass | 22 passed |
| area-B focused run | 41 passed / 6 failed (all 6 in `test_uniform_review_gate.py`, class E harness) | same |

The 13 security properties verified in `FINAL_STABILIZATION_AUDIT.md` §6 are unaffected by anything in this report.

---

## What this means for production readiness

The committed checkpoint cannot be considered a working Uniform Swap baseline:

- **Background replacement fails** on the matte path (§1).
- **Quality gates pass photographs they are specified to reject** (§2) — including the smoothed-skin detector.
- Compositing and v12.5 framing are degraded (§3, §4).

All of this is **pre-existing at `5f7d0ae`**, independent of the uncommitted licensing remediation. The remediation does not cause any of it and repairs three of the gates.

The decisive open question for §1 and §2 is whether the SCHP-dependent code path at HEAD was ever meant to survive the SCHP retirement, or whether a BiRefNet-only foreground authority was the intended replacement and is incomplete. That requires the owner's intent; it cannot be settled from the code alone.
