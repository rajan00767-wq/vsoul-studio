# P4-F Assessment — Source-Text Assertion Rewrite

**Status: investigated, not executed. P4-F as written is not the right task, and
I am stopping before changing 66 tests to say so.**

Checkpoint: `5f7d0ae…` + P0/P1/P3/P4-G. Baseline 99 failed / 939 passed.
Evidence: `scratch/_f_inventory.txt`, `scratch/_f_triage.txt`,
`scratch/_f_feasible.txt`.

## What P4-F proposed

> **63 class-F failures / 59 source-text assertions**: rewrite against
> observable output. Mechanical, module by module, starting with
> `test_uniform_prompt.py` (43) and `test_uniform_dynamic_only.py` (10).

"Mechanical" is wrong, and so is the premise that these are all the same thing.

## Finding 1 — the rewrite target mostly does not exist

A behavioural assertion needs an observable: something callable without models,
or a parseable artefact. Mapping each failing assertion's literal to the
enclosing production definition:

| Reachability of the asserted symbol | Count |
|---|---|
| Lives **only** inside `qwen_vl_image_edit_uniform_swap` | **12** |
| Not in the pipeline at all (feature removed/renamed) | 17 |
| Ambiguous — identifier appears in the route *and* in helpers | 35 |
| Cleanly reachable in a standalone/static method | **2** |

`qwen_vl_image_edit_uniform_swap` is ~15 000 lines, takes a GPU pipeline, and
runs one Qwen pass. For the 12 route-internal cases there is **no** way to
assert the behaviour without either running inference (forbidden, and the whole
reason these tests grep source) or refactoring the route to expose the logic.

A source-text assertion is the symptom. The cause is a function too large to
test. Rewriting the assertion without extracting the logic just moves the
blindness; extracting the logic is a refactor of the product's centerpiece and
needs its own approval.

## Finding 2 — "class F" hides three different problems

| Kind | Count | What it needs |
|---|---|---|
| **Stale literal**, equivalent symbol still present | 44 | retarget — but see Finding 1 on whether it is observable |
| **Retired requirement** — literal names a deliberately removed feature | 10 | retire or invert the assertion, not "fix" it |
| **Unparseable / inverted** assertions | 7 + 5 | case by case |

The 10 retired-requirement cases must not be "repaired". Examples:
`'Using fused BiRefNet+SCHP alpha'` asserts a fusion that the licensing
remediation deliberately removed; `VSOUL_ENABLE_POST_VL_REVIEW` and
`VSOUL_ENABLE_UNIFORM_IDENTITY_PREPASS` name env flags that no longer exist.
Making those pass would re-assert retired behaviour.

> **RESOLVED (Finding 3).** The product decision is: **`static_test` is retired
> for uniform swap.** CLAUDE.md and `test_frontend_job_polling` were the stale
> parties; `test_uniform_dynamic_only` was correct. Both were updated, then the
> dead wrapper was deleted and `_run_static_job.py` repaired — see "Resolution"
> at the end of this document. Baseline **99 → 97**.

## Finding 3 — a documented contradiction the rewrite would have buried

This is the reason to stop rather than continue.

`tests/test_uniform_dynamic_only.py::test_uniform_generator_exposes_no_static_or_manual_prompt_mode`
asserts the uniform route has **no** static prompt mode:

```python
self.assertNotIn("static_test", self.route_source)
self.assertNotIn("_build_universal_static_uniform_prompt", self.pipeline_source)
```

[CLAUDE.md:89](../../CLAUDE.md#L89) states the opposite as product behaviour:

> `prompt_mode` is `"dynamic"` (default) or `"static_test"` — static reuses a
> cached VL plan plus a fixed HEAD LOCK/HAIR LOCK prompt and a lower CFG for a
> more source-faithful, reproducible result. The UI's selector maps
> "Simple Static Prompt" → `static_test`.

Measured state of the working tree:

| Claim | Reality |
|---|---|
| route accepts `prompt_mode` | **No** — signature is `(self, person_input, uniform_template_path, job_id, background_color, width, height, steps, progress_callback, generation_mode, generation_dimension)` |
| `_build_universal_static_uniform_prompt` exists | **Yes** — [qwen_edit_pipeline.py:9242](../../pipelines/qwen_edit_pipeline.py#L9242) |
| UI has the selector | **No** — `index.html` contains no `enhance-prompt-mode`, no `static_test`, no "Simple Static Prompt"; it hardcodes `fd.append('prompt_mode', 'dynamic')` |
| `prompt_mode` still plumbed | **Yes** — `routes.py` Form field, `main.py:330` passes it, but only to the **enhancement** handler, not the uniform route |

So one test demands static mode be absent from the uniform route (it is), while
`test_frontend_job_polling` demands a UI selector that was removed, and the
documentation describes a user-facing feature the UI no longer offers. These
tests are not merely stale — **they disagree with each other and with the
docs**, and a rewrite cannot settle which is correct. That is a product
question.

## Why I did not proceed

Rewriting 66 assertions would have meant choosing, 66 times, what the intended
behaviour is — with no authority to make those calls, and with one cluster where
the test, the code and CLAUDE.md actively disagree. The likely outcome is a
green suite that encodes my guesses, which is strictly worse than a red suite
that flags a real contradiction: the current failures are at least honest.

This also follows the standing instruction not to relax or rewrite tests to
obtain a passing result.

## What I recommend instead

1. **Resolve the static-prompt contradiction first** (product decision, blocks
   ~11 failures). Either static mode is a supported uniform mode — then the
   route, the UI and the test are wrong — or it is retired, and CLAUDE.md and
   `test_frontend_job_polling` are wrong. One sentence from whoever owns the
   feature settles it.
2. **Retire the 10 retired-requirement assertions** explicitly, each with a
   comment naming the remediation that removed the feature. This is unambiguous
   and needs no product input.
3. **Do not rewrite the 12 route-internal ones.** Record them as untestable
   until `qwen_vl_image_edit_uniform_swap` is decomposed, and raise that
   decomposition as its own proposal with its own risk assessment.
4. **Then** retarget the remainder, module by module, verifying for each that an
   observable actually exists — not assuming it does.

Items 2–4 are mechanical only *after* item 1. Item 1 is a decision, and it is
the next thing needed.

## Resolution of Finding 3 — `static_test` retired for uniform swap

Decision received: **retired**. `test_uniform_dynamic_only` was asserting the
correct requirement; CLAUDE.md and `test_frontend_job_polling` were stale.

### CLAUDE.md

The "Uniform swap pipeline" section now states that uniform swap is dynamic
only, records that `_build_universal_static_uniform_prompt` in
`qwen_edit_pipeline.py` is unreachable leftover scaffolding, and names the two
tests that pin it. A second paragraph keeps the distinction that **matters**:
`prompt_mode` still exists on the separate *enhancement* path
(`/api/qwen/enhance` → `gradio_app.process_single_enhance`), where
`"static_test"` selects `build_static_enhancement_prompt`. Retiring it for
uniform swap does not retire it there.

Also corrected: the Commands block advertised
`_run_static_job.py` as "the only way to exercise the full GPU path". That
script passes `prompt_mode="static_test"` to `qwen_vl_image_edit_uniform_swap`,
which does not accept it and has no `**kwargs` — so it raises `TypeError`
before loading a model. The documented escape hatch for GPU verification is
**already broken**; the note now says so and how to fix it. The script itself was
not edited (outside this scope).

### tests/test_frontend_job_polling.py

Measured each of the twelve assertions individually
(`scratch/_fjp_probe.txt`): exactly **two** were stale, both naming the removed
UI selector (`id="enhance-prompt-mode"`, the "Simple Static Prompt (Test)"
option). The other ten describe live backend plumbing and all passed.

So this was not a wholesale rewrite. The one test became three, each asserting
behaviour rather than source text:

| Test | Asserts |
|---|---|
| `test_frontend_requests_the_dynamic_prompt_mode` | the UI sends `prompt_mode=dynamic`, and no reachable control offers `static_test` / "Simple Static Prompt" / the old selector id |
| `test_enhancement_prompt_mode_is_plumbed_and_defaults_to_dynamic` | via `inspect.signature`: the endpoint and worker both accept `prompt_mode` defaulting to `"dynamic"`, and `build_static_enhancement_prompt` returns real text — the enhancement path is intact |
| `test_uniform_route_rejects_the_retired_prompt_mode` | via `inspect.signature`: the uniform route has no `prompt_mode` parameter **and** no `**kwargs` that could silently absorb one |

The third is the substantive one: it closes the gap where a caller could pass a
retired mode and have it quietly ignored.

**Verification**: `tests/test_frontend_job_polling.py` 5 passed. Full suite
**98 failed / 942 passed / 12 skipped** — 99 → 98, zero new failures, zero lost
passes. After the two follow-ups below: **97 failed / 943 passed**.

### Follow-ups — both since authorised and done (98 → 97)

**1. Dead wrapper deleted** (`pipelines/qwen_edit_pipeline.py`, −14 lines).

Confirmed dead before deleting, not just by grepping the call syntax: no
static reference anywhere outside `backups/`, `scratch/` and `_diag_*`, and no
dynamic access either (`getattr`, string-literal attribute lookup). The two
hits in `run_overnight_stabilization.py` are docstring prose describing the
`uniform_generator` function, not calls.

Boundaries resolved by AST — decorator at 9241, body 9242–9254 — so the
`# ── 1. QWEN EDIT ENHANCER ──` banner at 9239, which belongs to
`qwen_edit_enhancer`, was left in place.

One subtlety: the replacement comment could not name the deleted symbol.
`test_uniform_dynamic_only` asserts the string is absent from the **whole module
source**, so mentioning it in a comment would have kept the test red. The
comment says so explicitly, to stop the next person reintroducing the name while
documenting it.

Verified: module imports, `QwenEditPipeline` no longer has the attribute, the
name is absent from the source, and the **live** `uniform_generator` function
still returns a real prompt (280 positive / 120 negative words) through
`build_prompts`. That function was never touched.

**2. `_run_static_job.py` fixed.**

Dropped `prompt_mode="static_test"` and rewrote the docstring to record why.
Verified with `inspect.Signature.bind` against the real route — **without
invoking it**, so no model loaded and no inference ran: the call now binds
(2 positional + `job_id`, `background_color`, `width`, `height`, `steps`,
`progress_callback`). Before the fix it raised `TypeError` before a model was
ever loaded, so the documented GPU escape hatch was unusable.

The script was not otherwise changed and was **not executed** — running it would
be a real Qwen inference, which remains out of scope.

## Follow-up — "retire the 10 retired-requirement assertions" — **only 2 were real**

Authorised and executed. **This document's own Finding 2 was wrong**, and the
error mattered: it treated 10 assertions as unambiguously safe to retire when 8
of them name features that are **still live under a different name**. Retiring
those 8 would have deleted working coverage and hidden future defects — the
opposite of the intent.

Each of the 10 was checked against the working tree *and* against alternative
spellings of its feature before anything was touched
(`scratch/_f_retire_probe.py`, results in `scratch/_f_retire_probe.json`):

| Test | Literal | Verdict |
|---|---|---|
| `test_edge_instruction_survives_prompt_budget_trimming` | `EDGE LOCK` | **removed — rewritten** |
| `test_portrait_vl_uses_focused_hair_analysis` | `hair_prompt = {self._HAIR_RETRY_PROMPT!r}` | **removed — rewritten** |
| `test_advisory_vl_review_failure_does_not_discard_valid_uniform` | `VSOUL_ENABLE_POST_VL_REVIEW` | literal is **still present** — `pipelines/uniform_swap/__init__.py:39-61`. The classifier read the wrong target file. |
| `test_uniform_boundary_has_a_two_latent_soft_transition` | `else max(20.0, min(h, w) * .025)` | `0.025` still live; the expression was reformatted |
| `test_details_reach_generation` | `TEST DYNAMIC PALETTE LOCK` | renamed → `compact_color_lock` |
| `test_generated_badge_cleanup_is_reference_matched_and_texture_based` | `generated_template_badges_removed` | renamed → `badges_removed` (9 sites) |
| `test_insufficient_source_detail_is_measured_and_reported` | `delivered_face_width_px = 260.0` | `face_width_px` still live (6 sites) |
| `test_uniform_identity_prepass_is_adaptive_for_harsh_low_detail_inputs` | `VSOUL_ENABLE_UNIFORM_IDENTITY_PREPASS` | `identity_prepass` still live (13 sites) |
| `test_uniform_prompt_preserves_prepared_flat_backdrop` | `BACKDROP LOCK` | `flat_backdrop` still live (6 sites) |
| `test_uniform_qwen_canvas_uses_selected_background_directly` | `conditioning_subject_alpha` | `subject_alpha` still live across 3 modules |

So **8 of the 10 are stale literals, not retired requirements** — they belong in
Finding 2's first row (retarget), not its second. The lesson generalises: a
literal's absence from a file proves nothing about whether the feature it names
still exists. "NOT_IN_PIPELINE" in `scratch/_f_feasible.txt` means only that the
exact string is gone.

### The two that were genuinely removed

Both were rewritten to assert behaviour, not deleted and not relaxed.

**`test_edge_instruction_survives_prompt_budget_trimming`.** Asserted
`"EDGE LOCK"` and `"no jagged pixels"` within 1100 chars of the budget call.
Neither string exists anywhere in the pipeline; the edge instruction was folded
into the prompt's `SEAMLESS NECK` keep_tail clause, so the *requirement* survived
under new wording while the assertion did not. Now asserts the live clause plus
the underlying property, against the real `fit_prompt_to_token_budget`
(importable and model-free): an over-budget prompt is trimmed and `keep_tail`
still survives. That property is what the edge instruction depends on, and it
holds for any wording.

**`test_portrait_vl_uses_focused_hair_analysis`.** Six of eight assertions named
a second, hair-only Qwen2.5-VL retry pass. That model is retired, so the pass was
removed deliberately — restoring the assertions would mean restoring a
restricted model. The *geometric* half survived: `make_hair_inspection_crop` is
pure OpenCV, and `hair_observations_raw` is still read by three consumers
(`qwen_edit_pipeline` ×2, `gradio_app`). Now asserts the retired names stay
absent, and exercises the real crop on a synthetic portrait with a guard that it
has not degenerated to a face-tight box — the failure mode that would put tied
hair ends outside the inspected region.

**Verification**: full suite **95 failed / 945 passed / 12 skipped**. Zero new
failures, zero lost passes by JUnit set-difference; the only deltas are these two
tests passing.

## What was not done

No test was deleted, skipped or relaxed. **63 class-F failures stand.** Finding 1
still applies in full: 12 have no observable without decomposing
`qwen_vl_image_edit_uniform_swap`.

Finding 2's second row is now **empty** — the retired-requirement count was 10
by estimate and **2** by measurement. The other 8 moved into the retarget row,
which is where the remaining work is: ~52 stale literals whose features are
live under new names. Each needs its live spelling found and a real observable
verified, as these two did. That is per-assertion investigation, not a
mechanical pass.

No inference was run; `_run_static_job.py` was repaired but not executed.
Release remains HELD; no commits.
