# UniformVLAnalyzer Fallback Review

**Subject:** working-tree `pipelines/uniform_vl_analyzer.py`, where `UniformVLAnalyzer.analyze()` returns `self.fallback(person, template)` instead of invoking the retired Qwen2.5-VL-3B-Instruct.

**Headline correction to the previous report.** My earlier statement that the pipeline runs "functional, degraded… silently" was **wrong**, and the error mattered. The pipeline does **not** silently accept heuristic output. It hard-stops.

---

## The guard that was missed

`pipelines/qwen_edit_pipeline.py:10274–10292`:

```python
admitted_sources = {"qwen2.5-vl", "phase2_admitted"}
if vl_plan.get("source") not in admitted_sources:
    try:
        from pipelines import phase2_planner as _p2
        extracted_uni, uni_info = _p2.extract_uniform_garment_only(...)
        if uni_info.get("extracted"):
            template_pil = Image.fromarray(extracted_uni)
        vl_plan = _p2.build_phase2_uniform_fit_plan(...)
    except Exception:
        pass
if vl_plan.get("source") not in admitted_sources:
    raise RuntimeError(
        "Uniform generation stopped before diffusion because exact portrait/template analysis failed. "
        "A generic fallback is not safe for identity, hair or uniform matching."
    )
```

`fallback()` stamps `"source": "geometry fallback"`, which is **not** in `admitted_sources`. So:

1. The heuristic plan is detected by provenance.
2. A second analyser (`phase2_planner`) is attempted, which stamps `"source": "phase2_admitted"`.
3. If that also fails, **generation is refused before diffusion** with an explicit message.

**The application does not imply semantic analysis succeeded when it used heuristics.** The required property already holds at this call site. Provenance is checked at five further points (`qwen_edit_pipeline.py:11168, 11382, 11434` and two more), each gating on `source == "qwen2.5-vl"` specifically.

I verified `phase2_planner` is live:

```
build_phase2_uniform_fit_plan(...) → OK   source=phase2_admitted   keys=13
```

So the normal post-retirement path is **fallback → rejected → phase2_admitted → generation proceeds**.

---

## Caller and consumer trace

| Call site | Method | Guarded? |
| :--- | :--- | :--- |
| `qwen_edit_pipeline.py:10192` | `analyze(person_pil, template_pil)` → `vl_plan` | **Yes** — `admitted_sources` gate at :10275/:10288 |
| `qwen_edit_pipeline.py:4282` | `inpaint_badge(rgba, badge_bbox)` | n/a — pure CV inpainting, no semantic claim |
| `gradio_app.py:1477` | `analyze_board(...)` | **No gate** — lab UI only, not the shipped HTTP path |
| `gradio_app.py:1525` | `analyze(...)` | **No gate** — lab UI only |
| `gradio_app.py:1690` | `analyze_portrait(image)` | **No gate** — lab UI only |

`uniform_review.py` and `api/school_id_review.py` do not consume `vl_plan`. The private qualification path is unaffected.

---

## The real defect: a 43-key contract replaced by 13 keys

`fallback()` emits **43 keys**. `build_phase2_uniform_fit_plan()` emits **13**:

```
background_color, badge_removal_policy, collar_type, garment_components,
mp_pose, neck_jewelry_policy, pose_decision, pose_instruction,
schema_version, source, source_assessment, source_sha256, uniform_sha256
```

Thirty keys present in the fallback contract are **absent** from the admitted phase2 plan, and downstream code reads them:

| Missing key | `vl_plan[...]` reads in `qwen_edit_pipeline.py` |
| :--- | ---: |
| `hair_accessories` | 10 |
| `hair_style` | 6 |
| `shirt_color_and_pattern` | 3 |
| `badge_bbox` | 3 |
| `shirt_collar` | 2 |
| `sleeve_length` | 2 |
| `measured_sunlight_severity` | 2 |
| `outer_neckline` | 1 |
| `visible_wearables` | 1 |

Every one resolves via `.get(...)` to `None`/`""`, so no exception is raised — the prompt is simply built **without** hair-accessory, collar, pattern, sleeve or sunlight guidance. This is where real quality loss occurs, and it *is* silent.

## Hardcoded content in the fallback contract

Independently concerning, `fallback()` asserts garment facts it cannot know:

```python
"garment_components": ["shirt", "vest"],
"shirt_color_and_pattern": "checkered shirt",
"button_layout": "front placket buttons",
"shirt_collar": "mandarin band collar at neck base",
"outer_neckline": "V-neck vest",
```

If any future change admitted `"geometry fallback"`, a plain white shirt would be described to the generator as a **checkered shirt with a mandarin collar under a V-neck vest**. The `admitted_sources` gate is the only thing preventing that. It is load-bearing and currently undocumented as such.

---

## Answers to the specific questions

| Question | Finding |
| :--- | :--- |
| Which decisions use this output? | Collar geometry, fabric colour/pattern, badge bbox, hair style and accessories, sleeve length, neckline, sunlight severity, step selection, garment-risk clauses |
| Which require semantic understanding? | Collar type, pattern, badge location, hair-accessory identity/count, wearables — all previously literal VL readings |
| Which can safely use CV heuristics? | Pose, torso visibility, shoulder visibility, source dimensions, face-detail score, sunlight measurement from pixels |
| Is the fallback distinguishable from semantic analysis? | **Yes** — via `vl_plan["source"]`, checked at 6 sites |
| Do confidence and provenance reach the final prompt? | **Provenance yes** (gates generation). **Confidence no** — `outer_color_confidence` and `hair_accessory_confidence` exist in the fallback contract but are absent from phase2 and are not surfaced to the operator |
| Are uncertain outputs sent for review? | **No.** Generation is either refused outright or proceeds on a 13-key plan. There is no REVIEW_REQUIRED path between the two |
| Can the fallback cause wrong collar/pattern/garment/accessory interpretation? | **Not via `fallback()`** — the gate blocks it. **Yes via phase2** — through 30 missing keys producing unguided prompts |

---

## Proposal (not implemented)

Restricted Qwen2.5-VL stays retired. No replacement vision model. All of the following are **proposals for a separate change**.

**P1 — Record analysis provenance on the job.** Persist `vl_plan["source"]` as a job field and surface it in `/private/jobs/{id}` and the operator UI. An operator approving a photograph should see whether it was generated from `qwen2.5-vl` or `phase2_admitted`. This is the smallest change with the largest honesty gain.

**P2 — Make the 30 missing keys explicit, not absent.** Have phase2 emit every key in the contract with an explicit `"unknown"` sentinel plus a per-key confidence, rather than omitting them. Absent keys currently read as "no instruction"; `"unknown"` can be detected and counted.

**P3 — Add a REVIEW_REQUIRED tier.** Today the system has two outcomes: refuse, or proceed. Introduce a third — proceed but mark the job `analysis_confidence: low` with the unknown-key list attached — and require the operator checklist to acknowledge it. The machinery already exists in `pipelines/adaptive_lighting.py`, which has a `REVIEW_REQUIRED` state and a `review_required` flag; reuse that vocabulary rather than inventing one.

**P4 — Document the `admitted_sources` gate as load-bearing.** Add a regression test asserting `"geometry fallback" not in admitted_sources` and that `fallback()` output alone cannot reach diffusion. This is the test that should **replace** the retired VL assertions (class B), satisfying the brief's requirement that replacements verify intended restricted/fallback behaviour.

**P5 — Remove or neutralise the hardcoded garment strings** in `fallback()`, replacing `"checkered shirt"` and `"mandarin band collar"` with explicit `"unknown"`. A heuristic path should never assert specific garment facts.

---

## On the facial-smoothing finding

**No evidence links this fallback to facial smoothing, and none is claimed.** The analyzer governs garment, hair and lighting conditioning, not facial rendering.

A separate and better-supported lead emerged during triage: `tests/test_v12_4_quality_validation.py::test_v12_4_smoothed_skin_texture_fails_validation` **fails on the clean committed checkpoint** — the product's own smoothed-skin detector returns PASS where the test requires FAIL. That is a direct, testable lead on the smoothing finding and does not depend on this analyzer at all.
