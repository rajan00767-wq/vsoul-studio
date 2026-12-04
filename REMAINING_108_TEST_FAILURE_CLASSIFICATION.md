# Remaining Test Failure Classification

Checkpoint: `5f7d0ae…` + test-only corrections. Full suite, no model loading.

```
.venv/Scripts/python.exe -m pytest tests -q --junit-xml=scratch/_junit_p6.xml
→ 106 failed, 918 passed, 6 skipped, 19 subtests passed in 160.70s
```

The brief named 108. The current count is **106**: the two differences are the
`test_uniform_fit_and_halo` and `test_uniform_crop` sites fixed in section 2.
Classification is derived from the JUnit XML, which pairs each `<testcase>` with
its own `<failure>` exactly — traceback-header parsing was discarded earlier in
this work because it matched only 43–56 of 129.

## Distribution

| Class | At classification | Now (post P0/P1/P3/P4-G) | Root cause |
|---|---|---|---|
| **F** | 63 | **66** | Source-text assertion: the test greps a production `.py` for a literal string, not behaviour |
| **E** | 27 | **28** | Numeric/pixel expectation written against the retired semantic path |
| **G** | 9 → 7 | **0** | Harness defect — cleared by P4-G |
| **D** | 5 | **4** | Quality-gate verdict differs (threshold calibration) |
| **A** | 1 | **1** | Restricted loader correctly fails closed; the test still expects the retired capability |
| **C** | 1 | **0** | Reclassified: the remaining orchestrator case is an E |
| **B** | 0 | **0** | No remaining direct import of a removed symbol |
| | **106** | **99** | |

F and E rise slightly because tests that previously failed inside a broken
harness now reach their real assertions and land in their true class.

**Classification is a hypothesis, not a measurement.** Two miscounts were found
by spot-checking: class G was 7 not 9 (above), and a naive post-P0 pass put
class A at 21 because 20 class-F failure messages quote the entire
`qwen_edit_pipeline.py` source, which now contains P0's `LICENSE_UNVERIFIED`
comment. Source-text assertions embed whole production files in their failure
output, so any keyword classifier reads file content instead of the failure.
Classify on the failure *message*, and verify each cluster individually.

Full per-test lists: `scratch/_classify_p6.json`.
Raw messages and tracebacks: `scratch/_fail_dump.txt`.

## Shared root causes

Only **four** distinct causes produce all 106 failures.

### Cause 1 — the prompt-text corpus drifted (classes F and part of E): 63 + ~5

`tests/test_uniform_prompt.py` (43), `test_uniform_dynamic_only.py` (10) and
eight smaller modules assert that specific literals appear in
`pipelines/qwen_edit_pipeline.py` or in a generated prompt string. Examples
verbatim from the run:

```
'dynamic_delivery_face_fraction = .445' not found in 'def qwen_vl_image_edit_uniform_swap(…'
'Using fused BiRefNet+SCHP alpha' not found in 'def qwen_vl_image_edit_uniform_swap(…'
'_build_universal_static_uniform_prompt' unexpectedly found in '"""Qwen-Image-Edit…'
'premeasured_source_neck_ratio = self.measure_exposed_neck(' not found in …
ValueError: substring not found                      (×6, str.index on source)
```

These are **not** behavioural regressions. A rename, a refactor, or in the
`BiRefNet+SCHP` case the licensing remediation itself, breaks them while the
runtime behaviour is unchanged — and conversely they would keep passing if the
behaviour broke but the string survived. There are **59 such source-text
assertions** across the suite (counted in the earlier regression work); 63
failures land here because several tests make multiple assertions.

This class cannot be repaired by changing targets. It needs the assertions
rewritten against observable output, which is implementation work.

### Cause 2 — the admitted parser is an approximation, the fixtures assume semantics (class E): 27

`parse_body_parts_admitted` self-declares `{"approximate": True, "source":
"yunet_geometric"}` and emits three rectangles (13 face, 2 hair, 5 upper
clothes) derived from a YuNet box. Tests written for SCHP's 20-label per-pixel
map assert pixel-exact geometry. Representative:

```
Lists differ: [5, 65, 95, 140] != [5, 80, 95, 140]
Tuples differ: (12, 28, 50) != (4, 126, 246)
86.0 not greater than or equal to 90.0 : clipped shoulder rows were discarded
assert 270 < 180
870 not less than 200 : neg_checked_garment still leaks 870px
```

Affected modules: `test_uniform_composite` (4), `test_v12_5_passport_framing`
(4), `test_uniform_prompt` (4), `test_accessory_v2` (2), `test_v12_3_fidelity`
(2), plus nine singletons.

**Correction.** This section originally stated that the five
`test_v12_5_passport_framing` failures were all one geometric defect sharing the
`actual_head_height 274.0 must match chin_y - crown_y (370)` message. That was
wrong: exactly **one** test carried that message. The other four are unrelated
causes that merely share a module — a `floating_torso` reading of a fixture that
paints no torso, an accessory detector returning PASS, a changed compositor
action vocabulary, and one class-F prompt-text assertion. The geometry defect
was fixed under P3 (crown clamp anchored to bbox height instead of the face
mask); the other four remain.

The lesson generalises: "shared root cause" held for classes F and G, where the
mechanism is uniform, and did **not** hold for this cluster. Treat per-module
grouping as a hypothesis to test, not a conclusion.

### Cause 3 — harness defects, not product defects (class G): 7 — **cleared by P4-G**

**Corrected count: 7, not 9.** Two of the four "NameError" entries
(`test_enhancement_caps_vl_reference_without_reducing_output_canvas`,
`test_enhancement_prompt_requires_photographic_texture`) actually fail on an
`AssertionError` against `gradio_app.py` source text and belong in class F. The
classifier matched the word `NameError` elsewhere in a shared traceback.

- 6 × `test_v12_7_dynamic_background_regression`:
  `FileNotFoundError: 'uploads\\d864f4d8-…_Studio…'` — gitignored local-only job
  artefacts. **Not repaired by restoring the fixture**: these tests call
  `UniformSwapOrchestrator.run()`, which falls through to real Qwen diffusion
  when the cached raw candidate is absent, so a restored fixture would have made
  six tests run inference. Now explicitly skipped, with the five background
  presets they covered re-asserted model-free.
- 2 × `test_uniform_prompt`: genuine `NameError` from `exec()`ing a slice of
  production source into a bare namespace (`fit_prompt_to_token_budget`, `re`).
  Both namespaces repaired; both now reach real assertions. Confirmed earlier to
  occur **identically on the clean `git archive` checkpoint**, so they signalled
  nothing about the working tree.

Fixing the harness surfaced a production defect it had been masking:
`_hair_review_has_concrete_change` does not treat a bare numeral plus a hair
noun ("two braids") as count evidence, although its docstring says count
evidence qualifies. Reported, not fixed.

### Cause 4 — gate calibration and one remaining stale mock (classes A, C, D): 7

- **D (5)**: `'PASS' != 'FAIL'` / `'FAIL' != 'PASS'`. Three in
  `test_studio_quality_gates`, one each in `test_v12_4_quality_validation`
  (`button_color`) and `test_v12_5_passport_framing`. The P1 fix to the
  skin-texture gate did **not** change any of them — all five are verdicts on
  measurable paths, and the JUnit set-difference before and after P1 is empty.
  They are separate gate-calibration questions, not fail-open symptoms.
- **A (1)**: `test_pose_analyzer::test_pose_analysis_and_reposing_artifacts` —
  `RuntimeError: COMMERCIAL_LICENSE_BLOCKED: facial landmark and identity model
  unavailable`. The loader is behaving exactly as designed; the test asserts the
  retired capability.
- **C (1)**:
  `test_v11_modular_pipeline_integration::test_orchestrator_invokes_all_modular_components`
  — one stale mock remains, in the legacy orchestrator path rather than the
  active uniform pipeline. Not corrected here because the orchestrator is the
  older SDXL product and out of this phase's scope.

## What is and is not a product defect

| Genuine defect | Evidence |
|---|---|
| ~~Garment lock silently no-ops~~ — **fixed** (P0 option 1); was latent, no live caller | [ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md](ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md) |
| ~~Passport framing head-height mismatch~~ — **fixed** (P3); 1 test, not 5, and the cause was a crown clamp anchored to bbox height | `image_normalizer.py:524`, `scratch/_pf_probe.py` |
| ~~Quality validator fail-open on missing candidate box~~ — **fixed** (P1), plus the `max(1.0, src_var)` clamp and an empty-ROI path found during implementation | `quality_validator.py:844-863` |
| 80 analyzer fields unavailable on the admitted path | [UNIFORM_ANALYZER_SCHEMA_MAPPING.json](UNIFORM_ANALYZER_SCHEMA_MAPPING.json) |

Everything else in the 106 is test-side: stale literals, SCHP-era fixtures, or
a missing upload.
