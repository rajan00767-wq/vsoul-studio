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

[CLAUDE.md:89](CLAUDE.md#L89) states the opposite as product behaviour:

> `prompt_mode` is `"dynamic"` (default) or `"static_test"` — static reuses a
> cached VL plan plus a fixed HEAD LOCK/HAIR LOCK prompt and a lower CFG for a
> more source-faithful, reproducible result. The UI's selector maps
> "Simple Static Prompt" → `static_test`.

Measured state of the working tree:

| Claim | Reality |
|---|---|
| route accepts `prompt_mode` | **No** — signature is `(self, person_input, uniform_template_path, job_id, background_color, width, height, steps, progress_callback, generation_mode, generation_dimension)` |
| `_build_universal_static_uniform_prompt` exists | **Yes** — [qwen_edit_pipeline.py:9242](pipelines/qwen_edit_pipeline.py#L9242) |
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

## What was not done

No test was deleted, skipped or relaxed. Beyond the Finding 3 resolution and its
two authorised follow-ups, no class-F assertion was retargeted. The 65 remaining
class-F failures stand, and Findings 1 and 2 still apply to them: 12 have no
observable without decomposing `qwen_vl_image_edit_uniform_swap`, and 10 assert
features the licensing remediation deliberately removed.

No inference was run; `_run_static_job.py` was repaired but not executed.
Release remains HELD; no commits.
