# Prioritized Implementation Plan

Derived from this phase's evidence. **P0 (option 1), P1, P3 and P4-G have since
been authorised and implemented** (see below); P2, the rest of P4 (F and E) and
P5 remain unimplemented. Each item names its evidence, its blast radius, and
what approval it needs.

Baseline across the implemented items: **106 → 99 failures**, 918 → 939 passing,
zero regressions at every step.

## ~~P0~~ — Garment lock no-op — **DONE (option 1)**

**Defect**: `_lock_uniform_garment_from_rough`
([qwen_edit_pipeline.py:8249](pipelines/qwen_edit_pipeline.py#L8249)) imports
the retired `schp_service.parse`, which raises; the broad `except` returns
Qwen's invented garment unchanged and silently.
**Evidence**: `ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md`; unmocked probe
`output_identical_to_unlocked_generation: true`.
**Why first**: it is the one un-migrated restricted import in the uniform
pipeline, it defeats the product's centerpiece guarantee, and it is invisible in
logs and job records.

Two options, and the choice is a product decision:

1. **Fail loudly.** Narrow the `except`, log `[UNIFORM_GARMENT_LOCK]` and route
   the job to `REVIEW_REQUIRED`. Small, safe, honest — but every uniform job
   starts flagging. Correct interim behaviour given the brief's standing rule
   that the application must never imply a step succeeded when it did not.
2. **Migrate the import** to `phase2_planner.parse_body_parts_admitted`.
   **Not advisable on current evidence**: `ADMITTED_MATTE_VISUAL_QUALIFICATION.md`
   measures garment IoU at 0.442–0.719 against the matte's torso band. A ~45 %
   boundary disagreement would paste template fabric over the wrong pixels.
   That is the unverified substitution the brief warned against.

**Implemented: option 1.** Three silent `return generated` paths in
`_lock_uniform_garment_from_rough` now raise
`UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED`, with the chained cause carrying
`LICENSE_UNVERIFIED`. Full suite 106 failed / 922 passed, zero regressions by
JUnit set-difference. Option 2 stays rejected until an admitted segmentation
model exists. Detail in
[ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md](ACTIVE_UNIFORM_PIPELINE_VERIFICATION.md).

**Severity correction found during implementation**: the method has no live
caller, so the no-op never affected a delivered photograph. It was latent, not
active. The guard is still worth having — it prevents a future re-wiring from
inheriting the silence — but P0's original "defeats the product's centerpiece
guarantee" framing was overstated and the P1/P3 items below are, on current
evidence, the ones with live impact.

## ~~P1~~ — Quality validator fail-open — **DONE**

**Defect**: [quality_validator.py:862](pipelines/uniform_swap/quality_validator.py#L862)
returned `{"status": "PASS", "score": 1.0, "details": "N/A"}` when texture could
not be measured. Absence of evidence reported as positive evidence.
**Second defect, same gate**: the `max(1.0, src_var)` denominator clamp inflated
`texture_ratio` on flat sources, letting a smoothed candidate pass.
**Third, found during implementation and not previously reported**: the
`else 100.0` fallbacks at :851–852 set *both* variances to the same constant on
an empty eroded ROI, so the ratio was exactly `1.0` → PASS on no measurement.

**Implemented.** All unmeasurable paths now yield
`{"status": "UNCERTAIN", "score": None, "details": "Skin texture not measurable: …"}`
plus a `facial_texture_unmeasurable` warning, which forces `needs_review=True`.
`UNCERTAIN` is this file's existing route-to-review vocabulary (18 prior uses) —
no new status string was introduced. `face_texture_preservation` was added to
`mandatory_checks` so an unmeasured gate also appears in `failed_mandatory`
rather than only in warnings.

The clamp became a validity threshold, `MIN_MEASURABLE_SKIN_VARIANCE = 1.0`,
**calibrated not invented**: measured on the seven frozen photographs, real
facial skin gives `src_var` 171–594, and even σ=3 Gaussian-blurred skin still
gives 2.42–3.33 (`scratch/_texture_calib.json`). Below 1.0 there is no
photographic texture to ratio against. The value is the pre-existing constant,
repurposed — no threshold was lowered and the 0.40 / 2.2 band is untouched.

**Band behaviour, old vs new** (`scratch/_texture_verify.py`):

| Case | old | new |
|---|---|---|
| real skin, faithful | PASS | PASS |
| real skin, airbrushed | FAIL | FAIL |
| real skin, noisy | UNCERTAIN | UNCERTAIN |
| **flat source, smoothed candidate** | **PASS** | **UNCERTAIN (unmeasurable)** |
| flat source, noisy candidate | UNCERTAIN | UNCERTAIN (unmeasurable) |

Only the unmeasurable rows move; every measurable verdict is identical.

**Verification**: 106 failed / **927 passed**, zero regressions by JUnit
set-difference, zero lost passes. +5 new tests in
`tests/test_v12_4_quality_validation.py` covering the three unmeasurable paths,
the specific `PASS`/`"N/A"` regression, and an over-correction guard that a
genuine match still passes.

## P2 — Analyzer schema contract

**Finding**: 80 of 82 consumed `vl_plan` fields are absent from the admitted
plan; 68 of those are consequential (27 hair/accessory, 19 uniform geometry, 15
identity, 5 lighting, 1 other). Detail in
[UNIFORM_ANALYZER_SCHEMA_MAPPING.json](UNIFORM_ANALYZER_SCHEMA_MAPPING.json).
**Requires separate approval** — it affects all generated uniform prompts, as
the brief states. Not to be implemented without it.

Design constraints the evidence imposes:
- Consequential missing fields route to `REVIEW_REQUIRED`; they must not
  silently change the prompt.
- Diagnostic fields (14, consumer count < 3) may be omitted with a logged
  omission.
- 5 lighting fields are derivable by direct luminance measurement on the
  untouched source and need no learned model — the cheapest real win here.
- Hair, accessory and colour/pattern fields are **not** derivable from YuNet +
  BiRefNet and must not be invented.

## ~~P3~~ — Passport framing geometry — **DONE**

**Correction to this plan's own premise.** It said five
`test_v12_5_passport_framing` failures "share" the
`actual_head_height 274.0 must match chin_y - crown_y (370)` message. They do
not. Exactly **one** test carried that message; the other four are unrelated
defects that happen to live in the same module:

| Test | Actual cause | In P3 scope |
|---|---|---|
| `head_height_uses_crown_to_chin_not_bbox` | the 96 px geometry defect | **yes — fixed** |
| `student2_crop_preserves_chin_and_collar` | `floating_torso` — the fixture paints no torso | no |
| `unwanted_accessories_outside_hair_mask_detected` | accessory detector returns PASS | no |
| `protected_source_compositing_rejection_never_delivers_raw` | compositor action vocabulary changed | no |
| `job_isolation_student3_no_bows_after_student1` | prompt-text assertion (class F) | no |

**Root cause of the real defect.** The hair-crown sanity clamp at
[image_normalizer.py:524](pipelines/uniform_swap/image_normalizer.py#L524) was
built from the **face bbox height**:

```python
crown_y = int(np.clip(crown_y, max(0.0, fy1 - 0.50 * fh_box), fy1 - 0.05 * fh_box))
```

With a tight eyes-to-mouth box (`fh_box` 150) on a portrait whose head truly
spans 370 px, the window was `[175.0, 242.5]` — unreachable by the correctly
measured crown of **82**. The clamp therefore discarded the hair mask and
substituted a value derived from exactly the bbox height that the crown
measurement exists to avoid, giving `head_h = 449 − 175 = 274`. Traced in
`scratch/_pf_probe.py`.

This directly contradicted the function's own docstring: *"Calculates framing
from actual hair crown to chin."*

**Fix.** Anchor the clamp to the **face mask's** vertical extent — the same
evidence the chin is read from, so crown and chin share one coordinate basis —
and fall back to the bbox only when no face mask exists. The window widened to
`[face_top − 0.75·extent, face_top − 0.02·extent]`, which still rejects the
anatomically impossible case (a "crown" at or below the top of the face) that
the clamp exists for.

**Result**: `actual_head_height` 274 → **367** (3 px residual is the 2nd-percentile
mask-noise filter, by design; the test allows ±10). All three derived ratios
stayed inside their documented bands — occupancy 0.5816, headroom 0.0983, chest
0.3202 — and `|scale_x − scale_y| < 0.001` holds.

**Verification**: full suite **105 failed / 934 passed** — the first
failure-count *reduction* from a production fix in this work. Zero new failures,
zero lost passes. +7 new tests: head height invariant across four detector box
tightnesses (100–310 px), a consequence test that all three framing ratios stay
in band, and an over-correction guard that a corrupt hair mask below the face is
still clamped away.

**Not fixed, and why.** `floating_torso` on `student2_crop` was investigated
(`scratch/_pf_probe3.py`) and is **not** a framing defect: the synthetic fixture
paints nothing below source row 750 except a 20 px placket, the crop bottom
lands at row 642, so the gate is reading the fixture correctly. Changing
production to satisfy it would be tuning to a fixture. It belongs in P4-E.

## P4 — Test-suite honesty (largest count, lowest risk)

- **63 class-F failures remain — NOT mechanical.** 3 resolved (the
  `static_test` contradiction, plus the 2 genuinely-retired assertions below).
  Investigated and stopped on the rest; see
  [SOURCE_TEXT_ASSERTION_REWRITE_ASSESSMENT.md](SOURCE_TEXT_ASSERTION_REWRITE_ASSESSMENT.md).
  Three blockers: 12 assertions target symbols that exist only inside the
  15k-line `qwen_vl_image_edit_uniform_swap` and have no observable without
  inference or a refactor; 10 assert features the licensing remediation
  deliberately removed, so "fixing" them would re-assert retired behaviour; and
  one cluster of ~11 is a genuine three-way contradiction between the tests,
  the code and [CLAUDE.md:89](CLAUDE.md#L89) over whether `static_test` is a
  supported uniform prompt mode. That needs a product decision, not a rewrite.
  Rewriting regardless would have encoded 66 of my guesses as green tests —
  worse than red tests that flag a real contradiction.
- ~~**9 class-G harness defects**~~ — **DONE**, and the plan's own prescription
  here was wrong. See the P4-G section below.
- ~~**27 class-E fixtures**~~ — **DONE (95 → 91)**, and this item's premise was
  wrong twice over. The count was **16**, not 27: five were class-F assertions
  with short haystacks whose terse messages looked numeric. And only **3** of
  the 16 touch retired-model code — the rest pass synthetic `labels` arrays as a
  parameter and were always model-free, so "re-derive against the admitted
  parser" was not the needed work. Four were corrected, all in
  `test_uniform_composite` and all the same fixture bug: `garment_box[1]` is the
  garment layer's bounding-box top, not where fabric meets the throat.
  Production was correct in every case and was not modified. Detail in
  [CLASS_E_FIXTURE_TRIAGE.md](CLASS_E_FIXTURE_TRIAGE.md).
- **1 class-A, 1 class-C**: rewrite `test_pose_analyzer` against the admitted
  path; correct the remaining stale mock in
  `test_v11_modular_pipeline_integration` (legacy orchestrator, low value).

## ~~P4-G~~ — Harness defects — **DONE (105 → 99)**

**Two corrections to this plan's own text.**

1. **Class G was 7, not 9.** Two of the four "NameError" entries
   (`test_enhancement_caps_vl_reference_without_reducing_output_canvas`,
   `test_enhancement_prompt_requires_photographic_texture`) actually fail on
   `AssertionError` against `gradio_app.py` source text — they are **class F**.
   The classifier mis-binned them because the word `NameError` appeared
   elsewhere in a shared traceback. Verified by running each individually.
2. **"Restore the missing fixture" was the wrong fix and would have been
   unsafe.** `UniformSwapOrchestrator.run()` falls through to real Qwen
   diffusion when `cached_raw_candidate` cannot be read
   ([orchestrator.py:502-510](pipelines/uniform_swap/orchestrator.py#L502)).
   The six `d864f4d8` tests therefore do not test compositing without that
   cache — they launch a GPU generation. Restoring or substituting a fixture
   would have made six tests run inference, against the standing restriction.
   Reusing another job's raw candidate would be worse: the cached latent
   belongs to one specific portrait/template pair.

**What was done instead** — test files only, no production change:

| Fix | Effect |
|---|---|
| `requires_d864_cache` skip marker on the 6 tests whose local-only artefacts are absent (`uploads/`, `outputs/` are gitignored), with the reason naming the inference risk | 6 failures → 6 skips |
| `test_every_background_preset_normalizes_without_models` — model-free cover for the 5 presets the skipped end-to-end test exercised, across hex / `rgb()` / comma / tuple / list and the parsed `config.background_color` | +5 passing |
| `concrete_hair_review_gate()` exec namespace given `re` and the typing names the extracted helper resolves from globals | NameError → real assertion |
| `test_details_reach_generation` node selection and namespace | NameError → real assertions, 2 of 4 now pass |

This follows the project's established convention for gitignored local
artefacts — `test_v13_3_26_delivery.py`, `test_v13_3_27_stabilization.py`,
`test_p2_stabilization.py` and `test_uniform_swap_regression.py` all skip rather
than fail.

**Two production defects surfaced once the harness stopped masking them.**
Both are reported, not fixed — they are outside P4-G's scope:

- `_hair_review_has_concrete_change`
  ([qwen_edit_pipeline.py:376-419](pipelines/qwen_edit_pipeline.py#L376)) returns
  False for *"The hairstyle in Image 2 changed from a loose ponytail to two
  braids"*, which the test expects to block delivery. Its docstring says count
  evidence qualifies, but `concrete_change` matches only the literal phrases
  `"section count"` / `"sections instead"` — never a bare numeral plus a hair
  noun. Probe: `scratch/_hairgate_probe.txt` (6 of 7 cases correct).
- `test_details_reach_generation` now evaluates and its garment-facts
  assertions pass, but two fixture names are stale: production renamed
  `generated_palette_lock` → `compact_color_lock` and `generated_trim_lock` →
  `compact_generated_trim_lock`. That is class-F drift; renaming the fixtures
  would be rewriting the test's expectations rather than fixing a harness gap.

**Verification**: full suite **99 failed / 939 passed / 12 skipped**. Zero new
failures, zero lost passes.

## P5 — Admitted segmentation capability

The blocker behind P0 option 2, most of P2 and most of class E. The measured
gap: hair coverage 0.35–0.77, garment IoU 0.44–0.72, neck/shoulder junction
unlabelled, no accessory semantics. A licensing and procurement decision, not an
engineering one — and explicitly not to be worked around by downloading a model
or by treating the person matte as a semantic substitute.

## Sequencing

```
P0 DONE  →  P1 DONE  →  P3 DONE  →  P4-G DONE  →  ┌ P4-F BLOCKED ── needs a product decision
                                                  ├ P4-E (28)
                                                  ├ P2 ── requires approval ──┐
                                                  └ P5 ── requires licensing ─┴→ P0 option 2
```

All four independent, model-free items are done. **Everything remaining is
blocked on a decision rather than on effort.**

**The static-prompt question is answered: `static_test` is retired for uniform
swap.** CLAUDE.md and `test_frontend_job_polling` were the stale parties and
have been corrected (99 → 98; detail in
[SOURCE_TEXT_ASSERTION_REWRITE_ASSESSMENT.md](SOURCE_TEXT_ASSERTION_REWRITE_ASSESSMENT.md)).
It resolved fewer failures than the ~11 estimated here — only the one frontend
test actually hinged on the contradiction; the other `test_uniform_dynamic_only`
failures are independent stale literals.

Both follow-ups have since been authorised and **done** (98 → 97):
- Deleted the dead static uniform prompt wrapper from
  `pipelines/qwen_edit_pipeline.py`, clearing
  `test_uniform_generator_exposes_no_static_or_manual_prompt_mode`. The
  same-named function in `uniform_generator.py` is **live** and untouched.
- Fixed `_run_static_job.py`, which passed the retired kwarg and raised
  `TypeError` before loading a model — the documented GPU escape hatch was
  unusable. Verified by signature binding, not by running it.

**"Retire the 10 retired-requirement assertions" is DONE, and the count was
wrong: only 2 were real** (97 → 95). The other 8 name features that are still
live under different names — `badges_removed`, `face_width_px`, `flat_backdrop`,
`subject_alpha`, `identity_prepass`, `compact_color_lock` — and one
(`VSOUL_ENABLE_POST_VL_REVIEW`) is not absent at all; it sits in
`pipelines/uniform_swap/__init__.py`, a file the classifier did not search.
Retiring those 8 would have deleted live coverage. Verified before touching
anything: `scratch/_f_retire_probe.py`. Detail in
[SOURCE_TEXT_ASSERTION_REWRITE_ASSESSMENT.md](SOURCE_TEXT_ASSERTION_REWRITE_ASSESSMENT.md).

Generalisable lesson: a literal missing from a file says nothing about whether
the feature still exists. Every remaining class-F item needs its live spelling
checked before it is called stale, retired or safe.

So the honest order is now: raise route decomposition as its own proposal (12
untestable assertions depend on it), then retarget the ~52 stale literals one at
a time, finding the live spelling and verifying an observable for each.

Production findings now awaiting triage, none acted on:

- `_hair_review_has_concrete_change` count-evidence gap (P4-G section).
- The quality-validator class-D verdicts.
- **`rejected_incompatible_collar_geometry` is read but never emitted.**
  [orchestrator.py:630](pipelines/uniform_swap/orchestrator.py#L630) uses it to
  route an unalignable candidate to review; nothing anywhere emits it, and
  `git log -S` shows it never has, at any commit. The guard was born dead
  alongside its consumer in `0d2336c`. Three tests fail on this correctly.
  Implementing it decides what gets delivered when registration is
  incompatible, so it needs its own authorisation.
- **Red collars are always described as "rounded".**
  [reference_analyzer.py:594](pipelines/uniform_swap/reference_analyzer.py#L594)
  sets `collar_shape` from colour alone — `red_frac > 0.08` → `"rounded"`,
  unconditionally — discarding the measured geometry. This contradicts the
  project's documented rule that collar type comes from edges, not pattern.

Also worth noting from P3: the four non-geometry failures in
`test_v12_5_passport_framing` are each a distinct defect, so the "shared root
cause" framing in
[REMAINING_108_TEST_FAILURE_CLASSIFICATION.md](REMAINING_108_TEST_FAILURE_CLASSIFICATION.md)
should be treated as a hypothesis per cluster, not a conclusion — it held for
classes F and G, and did not hold here.

## Standing restrictions still in force

No Qwen inference. No photographic permits. No model downloads. No new
dependencies. Public commercial release remains **HELD**.

Two restrictions have since been lifted by explicit authorisation, and only
those two: the work was **committed and pushed** (8 commits, through `6ad67eb`),
and **runtime admission was refreshed**, repairing all three `application_sha256`
mismatches so all 24 bound files verify. The refresh rebound stale hashes only —
it admitted no new file, changed no admission status, and left `blocks` empty,
`diffusion_invocations` at 0 and the release posture held. Detail in
[UPDATED_REGRESSION_BASELINE.md](UPDATED_REGRESSION_BASELINE.md).

Three production files have now been modified under explicit authorisation —
`pipelines/qwen_edit_pipeline.py` (P0 option 1),
`pipelines/uniform_swap/quality_validator.py` (P1) and
`pipelines/uniform_swap/image_normalizer.py` (P3). No prompt, model or
configuration was changed, and no admission status was altered. No gate
threshold was lowered: P1 repurposed an existing constant as a validity
threshold and left the 0.40 / 2.2 band intact; P3 widened a sanity window while
keeping the check it exists for.

Runtime admission binds 24 application files, recorded in
`scratch/uniform_qualification/runtime_admission.json` — **not** in
`COMMERCIAL_MODEL_INVENTORY.json`, as an earlier draft of this plan stated.
`qwen_edit_pipeline.py` is one of the 24, so P0 added a third hash mismatch
alongside the pre-existing `index.html` and `api/private_review.py`. All three
have now been rebound and verify.

P1 and P3 produced no mismatch because neither `quality_validator.py` nor
`image_normalizer.py` was bound at all — the bundle read as verified through an
authorised change to whether a portrait is deliverable. **Both are now bound**
under separate authorisation: the verified set is 24 → 26 and the
required-minimum `_APP_FILES` 14 → 16, so the qualification refuses to run
without them. Rationale, the `_APP_FILES` self-rebind circularity and the
verification are in
[UPDATED_REGRESSION_BASELINE.md](UPDATED_REGRESSION_BASELINE.md). Suite
unchanged at 95/945; release still held.
