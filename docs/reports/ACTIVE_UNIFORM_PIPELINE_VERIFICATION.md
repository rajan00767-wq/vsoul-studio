# Active Uniform Pipeline Verification

Verified against the working tree at `5f7d0ae…` by executing production methods
directly with no mocks installed. Zero Qwen inference, zero permits.

> **Correction (P0 implementation).** This report originally rated the garment
> lock a *critical active* defect. That was wrong on one point. AST resolution
> of every call site finds the method has **no live caller**: the only call is
> from `_enforce_template_garment_lock` (:8234), which is itself never called,
> and `test_uniform_prompt::test_final_portrait_keeps_qwen_generated_garment`
> passes, asserting the active route deliberately keeps Qwen's garment. So no
> delivered photograph was affected. The silent-no-op behaviour was real but
> **latent**. Severity is corrected from Critical/active to High/latent. The
> fail-loudly guard described below has now been implemented.

## Garment lock silently no-opped — latent, now fixed

`_lock_uniform_garment_from_rough`
([pipelines/qwen_edit_pipeline.py:8237-8394](../../pipelines/qwen_edit_pipeline.py#L8237))
is step 6's mechanism for replacing Qwen's invented garment with the verified
template fit. Its first statement inside the `try` is:

```python
from pipelines.schp_service import CLOTHING_LABELS, parse      # :8249
…
output_labels = parse(output)["labels"]
rough_labels = parse(rough)["labels"]
```

SCHP is retired. `pipelines/schp_service.parse` now raises
`RuntimeError("LICENSE_UNVERIFIED: SCHP checkpoint loading has been removed")`
— confirmed by execution, see
[COMMERCIAL_RESTRICTION_EXECUTION_REPORT.md](COMMERCIAL_RESTRICTION_EXECUTION_REPORT.md).

The method's broad `except` swallows that and returns the generation. Unmocked
probe (`scratch/_garment_lock_probe.json`):

```json
{"raised": false,
 "garment_region_restored_from_guide": false,
 "output_identical_to_unlocked_generation": true}
```

**Consequence**: the garment lock was a no-op, and nothing in the logs or the
job record said so. Because the method is unreachable from the active route, no
delivered photograph carried an unlocked garment — but any future re-wiring
would have silently inherited the no-op.

**Resolved**: the method now raises
`RuntimeError("UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED: …")` instead of returning
its own input, and logs at `error` level naming the retired dependency. The two
degenerate-mask paths that also returned `generated` unchanged now raise with
measured pixel counts. See the implementation note at the end of this report.

**It is the only un-migrated restricted import left in the uniform pipeline.**
Module-wide counts in `qwen_edit_pipeline.py`: `schp_service` **1**,
`parse_body_parts_admitted` **22**, `get_admitted_face_app` **20**.

Four tests in `tests/test_uniform_garment_lock.py` mock
`pipelines.schp_service.parse` and pass. Their mocks *do* intercept (`calls: 2`),
so they exercise the locking algorithm correctly — but because the real
dependency always raises, their passing says nothing about production. They have
been annotated and given invocation assertions; the defect itself is reported,
not fixed, as this phase authorises no production change.

Pinned by `tests/test_retired_vl_architecture.py::GarmentLockUnderRestriction`
(5 tests, passing). `test_garment_lock_still_imports_the_retired_module` remains
a deliberate tripwire: migrating the import makes it fail, which is the signal
that the garment-lock mocks need revisiting.

## Pre-diffusion provenance gate — verified intact

[pipelines/qwen_edit_pipeline.py:10274-10292](../../pipelines/qwen_edit_pipeline.py#L10274):

```python
admitted_sources = {"qwen2.5-vl", "phase2_admitted"}
…
raise RuntimeError(
    "Uniform generation stopped before diffusion because exact portrait/template "
    "analysis failed. A generic fallback is not safe for identity, hair or "
    "uniform matching.")
```

Executed checks: literal present ✔, refusal message present ✔. The retired VL
analyzer's `fallback()` declares `"source": "geometry fallback"`, which is not
in `admitted_sources`, so a heuristic plan **cannot** reach diffusion. The
application does not imply semantic analysis succeeded when it used heuristics.

This contradicts an earlier conclusion in this work, which claimed the fallback
ran "silently degraded"; that was wrong and is corrected here and in
`UNIFORM_ANALYZER_FALLBACK_REVIEW.md`.

## Pale border-connected accessory loss — confirmed, not mock drift

`_replace_flat_border_background_strict` loses pale accessory regions that touch
the frame border. `scratch/_strict_probe.py` reproduced this with the admitted
parser correctly patched and the mock proven invoked, so it is a real algorithm
behaviour, not an artefact of stale targeting. One failing test:
`test_uniform_matte::test_strict_flat_background_keeps_blue_clothing_and_pale_accessory`.

On the seven frozen photographs the measured risk is currently zero —
`border_touching_non_main: 0` on all seven (see
[ADMITTED_MATTE_VISUAL_QUALIFICATION.md](ADMITTED_MATTE_VISUAL_QUALIFICATION.md)) —
so this is a latent defect that the frozen set does not exercise, not an active
one on those cases.

## Quality validator fail-open — **fixed (P1)**

[pipelines/uniform_swap/quality_validator.py:844-863](../../pipelines/uniform_swap/quality_validator.py#L844).
The skin-texture gate computes `texture_ratio = cand_var / src_var` and bands it
0.40–2.2 → PASS, `< 0.40` → FAIL `excessive_skin_smoothing`, `> 2.2` →
UNCERTAIN.

Three defects, all now fixed:

1. **Fail-open default.** When texture could not be measured the gate returned
   `{"status": "PASS", "score": 1.0, "details": "N/A"}` — an absence of evidence
   reported as positive evidence of acceptable texture.
2. **Denominator clamp.** `max(1.0, src_var)` meant a very flat source
   inflated `texture_ratio`, pushing a smoothed candidate into PASS rather than
   FAIL.
3. **Empty-ROI constants** (not in the original report, found while
   implementing). The `else 100.0` fallbacks at `:851-852` assigned *both*
   variances the same constant when the eroded skin ROI was empty, so the ratio
   was exactly `1.0` → PASS on no measurement whatsoever.

All three unmeasurable paths now produce
`{"status": "UNCERTAIN", "score": None, "details": "Skin texture not measurable: …"}`
plus a `facial_texture_unmeasurable` warning, which forces `needs_review=True`.
`UNCERTAIN` is the file's existing route-to-review status (18 prior uses), so no
new vocabulary was introduced. `face_texture_preservation` was also added to
`mandatory_checks` — it had never been listed, meaning its status alone drove
nothing; only `defects`/`warnings` did. An unmeasured gate now shows up in
`failed_mandatory` as well.

The clamp became a calibrated validity threshold,
`MIN_MEASURABLE_SKIN_VARIANCE = 1.0`. Calibration on the seven frozen
photographs (`scratch/_texture_calib.json`): real facial skin `src_var`
**171–594**; σ=3 Gaussian-blurred skin still **2.42–3.33**. Below 1.0 there is
no photographic texture to compare against. The value is the pre-existing
constant, repurposed rather than invented, and the 0.40 / 2.2 band is unchanged.
**No threshold was lowered.**

Verified old-vs-new across the bands (`scratch/_texture_verify.py`): every
measurable verdict is identical; only the unmeasurable cases move — notably a
flat source with a smoothed candidate, which scored `0.6` → PASS before and is
now routed to review.

## Passport framing geometry

Five `test_v12_5_passport_framing` failures share one message:
`actual_head_height 274.0 must match chin_y - crown_y (370)` — a 96 px
disagreement between the framing computation and the measurement it is checked
against. Genuine defect; requires implementation.

## Summary

| Finding | Severity | Active on frozen set | Phase action |
|---|---|---|---|
| Garment lock no-op | High (latent — unreachable) | No | **Fixed** (P0 option 1) |
| Quality-gate fail-open at `:862` | High | Yes | **Fixed** (P1) |
| `max(1.0, src_var)` clamp | Medium | Yes | **Fixed** (P1) |
| Empty-ROI `else 100.0` → ratio 1.0 → PASS | Medium | Yes | **Fixed** (P1) |
| Passport framing head height | Medium | Yes | Reported |
| Pale border-connected accessory loss | Medium | No (latent) | Reported |
| Pre-diffusion provenance gate | — | Verified intact | None needed |

## Implementation note — P0 option 1 (fail loudly)

Authorised and applied. The only production file changed is
`pipelines/qwen_edit_pipeline.py`, within `_lock_uniform_garment_from_rough`:

| Line (pre-edit) | Was | Now |
|---|---|---|
| 8286 | `logger.warning(…"mask unavailable")` + `return generated` | `raise RuntimeError` with measured rough/output pixel counts |
| 8308 | bare `return generated` | `raise RuntimeError("rough garment mask is empty after hull fabric recovery")` |
| 8392 | `logger.warning(…"skipped")` + `return generated` | `logger.error(…)` + `raise RuntimeError("UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED: …") from exc` |

The `UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED` prefix follows the existing
convention in `phase2_planner.py` and `qwen_studio_background.py`
(`UNIFORM_REFERENCE_REVIEW_REQUIRED`, `SCHOOL_ID_REVIEW_REQUIRED`). The chained
cause carries `LICENSE_UNVERIFIED` through, so a log line attributes the failure
to the retired SCHP checkpoint rather than reporting a generic lock failure.

The retired import was deliberately **not** migrated — option 2 was rejected
because `ADMITTED_MATTE_VISUAL_QUALIFICATION.md` measures garment IoU at
0.442–0.719, and pasting template fabric across a ~45 % boundary disagreement
would be the unverified substitution this work was told not to make. No
threshold was changed; the 256-pixel mask floor is the pre-existing value.

**Verification.** Full suite: **106 failed, 922 passed** (was 106 failed, 918
passed). Set-difference of the two JUnit XML runs: **zero new failures, zero
newly passing** — the four extra passes are the new tests. The four
`test_uniform_garment_lock.py` algorithm tests still pass, since they stub the
parse and reach the success path.

New coverage: `GarmentLockUnderRestriction` grew to 5 tests (raise occurs, the
message names the retired dependency, and `_enforce_template_garment_lock`
propagates rather than re-swallowing); `GarmentLockFailureIsLoud` adds 2 tests
for the degenerate-mask paths.

**Caller obligation.** The method now raises where it previously returned. It
currently has no live caller, so nothing needed updating — but any future
caller must handle `UNIFORM_GARMENT_LOCK_REVIEW_REQUIRED` explicitly and decide
whether to deliver an unlocked garment. That decision can no longer be made by
accident.
