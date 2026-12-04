# Uniform Matte Recovery Report

**Finding: there was no matte defect to recover from. The production mask logic is correct and already uses admitted components. The 18 failures were caused by tests patching a module production no longer imports.**

This supersedes `ACTIVE_UNIFORM_PIPELINE_DEFECT_REPORT.md` §1 and `UNRESOLVED_ISSUES.md` B1, both of which I wrote and both of which were wrong.

---

## What the earlier report got wrong

I reported that `pipelines/qwen_edit_pipeline.py:6329` "derives its mask from SCHP labels". It does not. Reading the surrounding lines:

```
6290 : from pipelines.phase2_planner import parse_body_parts_admitted as parse_body_parts
6293 : labels = parse_body_parts(rgb)["labels"]
6300 : from pipelines.phase2_planner import get_admitted_face_app as _get_insight_app
6329 : raise RuntimeError("semantic subject mask is too small")
```

The parser at that line is the **admitted** YuNet-based one. I quoted the nearby comment — *"SCHP is the foreground authority for this operation"* — as if it described current code. It is a stale comment above migrated code. I should have read the import rather than trusting the prose.

Across the whole pipeline: **22** `parse_body_parts_admitted` call sites, **1** residual `schp_service` reference (line 8249, inside a `try`).

---

## Evidence 1 — admitted components clear the floor on real photographs

`scratch/_matte_feasibility.py` ran both candidate mask sources over the seven frozen acceptance deliverables. The floor is the 18% subject fraction enforced at line 6329. No Qwen inference; admitted CPU models only.

| Image | YuNet geometric | BiRefNet HR | Floor (0.18) |
| :--- | ---: | ---: | :--- |
| PA_01_Curly_RedCollar | 0.4721 | 0.5096 | both pass |
| PA_02_Braids_NavyCollar | 0.6006 | 0.6352 | both pass |
| PA_03_MaroonBows_Tie | 0.5903 | 0.6398 | both pass |
| PA_04_NoBows_Vest | 0.5772 | 0.5949 | both pass |
| PA_05_GlassesBindi_RedCollar | 0.4815 | 0.5291 | both pass |
| PA_11_ShortBoy_Tie | 0.5526 | 0.5579 | both pass |
| PA_12_StraightHair_RedCollar | 0.5100 | 0.5204 | both pass |

**7/7 pass on both paths.** The `semantic subject mask is too small` error does not occur on real photographs. It occurred only on synthetic test fixtures that the real parser cannot segment — because the stub meant to replace it was never consulted.

## Evidence 2 — the mock target was stale

`scratch/_matte_mock_probe.py` replays the exact fixture from `test_chromatic_backdrop_halo_is_not_protected_as_shirt` against the unmodified production helper:

```
A) patching pipelines.schp_service      (what the test did)
   pixel(40,90) = (4, 126, 246)    expected (35, 48, 76)    ✗
B) patching pipelines.phase2_planner    (what production imports)
   pixel(40,90) = (35, 48, 76)     expected (35, 48, 76)    ✓
   pixel(50,40) = (145, 100, 77)   expected (145, 100, 77)  ✓
   halo distance = 0.0             expected < 35            ✓
   mock called: 1
```

Same production code, same fixture, correct mock target → passes. The logic was never broken.

---

## Change made

One test-file change. **No production code touched.**

`tests/test_uniform_matte.py` — added `_admitted_parser_modules(parser)` and replaced 31 occurrences of the stale `patch.dict(sys.modules, {"pipelines.schp_service": …})` with it. The helper patches `phase2_planner.parse_body_parts_admitted`, and retains a `schp_service` stub so any residual import still fails closed rather than reaching a restricted loader. The docstring records why, per the repo convention that comments explain the failure that drove the code.

| | Before | After |
| :--- | ---: | ---: |
| `tests/test_uniform_matte.py` | 18 failed / 21 passed | **1 failed / 38 passed** |

---

## The one genuine defect, isolated

`test_strict_flat_background_keeps_blue_clothing_and_pale_accessory` still fails:

```
assertTrue(np.array_equal(result[12:25, 4:18], original_flower))  →  False
```

`scratch/_strict_probe.py` confirms this is **not** mock drift — it fails identically with the admitted parser stubbed to report the flower region as a labelled subject:

```
A) no parser stub         : corner ok True  garment ok True  flower ok False
B) parser stub w/ labels  : corner ok True  garment ok True  flower ok False   (parser called: 1)
```

`_replace_flat_border_background_strict` does not protect a pale, border-connected accessory even when the parser labels it. The backdrop corner is correctly replaced and the textured garment correctly preserved; only the pale flower is lost.

**This is a real behavioural defect in production code and it has been left in place**, as this phase's remit was the smallest supportable change and the defect needs a design decision (how to distinguish a pale accessory from border-connected backdrop) rather than a threshold tweak. Recorded in the remediation plan.

---

## Feasibility conclusion on replacing SCHP

The brief warned that BiRefNet person matting is not equivalent to SCHP semantic garment segmentation. That is correct, and it is worth being precise about what the admitted replacement actually provides:

`phase2_planner.parse_body_parts_admitted` emits only **three** labels from YuNet face geometry — `13` face (the detector box), `2` hair (a rectangle above it), `5` upper clothes (a rectangle below it) — and self-declares `"approximate": True, "source": "yunet_geometric"`. It is rectangles, not segmentation.

So: **no unverified substitution was made, and none is proposed here.** The migration already happened before this phase, the admitted parser clears the subject-fraction floor on all seven frozen cases, and background replacement completes. But garment-region fidelity is coarser than SCHP's per-pixel labels, and that gap is real. Whether it is acceptable for delivery is a photographic-quality judgement requiring the frozen-case comparison sheets, not something these tests can settle.
