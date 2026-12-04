# UniformVLAnalyzer Schema Report

**Status: analysed and specified. Not implemented.** The contract repair changes how every uniform job builds its prompt, so it is a production behaviour change requiring approval rather than something to land inside a test-remediation phase. What follows is the exact measured gap and the proposed contract.

---

## Measured gap

| | Keys |
| :--- | ---: |
| `UniformVLAnalyzer.fallback()` | **43** |
| `phase2_planner.build_phase2_uniform_fit_plan()` | **13** |
| Present in fallback, absent from phase2 | **41** |
| Of those, actually read by `qwen_edit_pipeline.py` | **26** |

Phase2 emits: `background_color`, `badge_removal_policy`, `collar_type`, `garment_components`, `mp_pose`, `neck_jewelry_policy`, `pose_decision`, `pose_instruction`, `schema_version`, `source`, `source_assessment`, `source_sha256`, `uniform_sha256`.

### Consumers left reading `None`

| Key | Reads in `qwen_edit_pipeline.py` |
| :--- | ---: |
| `hair_accessories` | 10 |
| `hair_style` | 6 |
| `head_hair_hotspot_present` | 6 |
| `badge_bbox` | 3 |
| `direct_sunlight_present` | 3 |
| `hair_accessory_count` | 3 |
| `hair_color` | 3 |
| `pose` | 3 |
| `shirt_color_and_pattern` | 3 |
| `sunlight_type` | 3 |
| `gender`, `hair_accessory_confidence`, `hair_ends`, `outer_color_under_neutral_light`, `outer_neutral_rgb`, `shirt_collar`, `sleeve_length` | 2 each |
| `apparent_age_band`, `glasses_reflection_present`, `hair_crown_shape`, `outer_color_confidence`, `outer_garment_color_and_shape`, `outer_neckline`, `sunlight_evidence`, `sunlight_regions`, `visible_wearables` | 1 each |

Every one resolves through `.get(...)` to `None` or `""`. **No exception is raised.** The prompt is simply built without hair-accessory, collar, pattern, sleeve or sunlight guidance — and nothing records that the guidance was missing.

---

## What is working already

Worth stating plainly, because my earlier report got this wrong: **the application does not represent heuristic fallback as successful semantic analysis.** `qwen_edit_pipeline.py:10274-10292` gates on `admitted_sources = {"qwen2.5-vl", "phase2_admitted"}`, attempts phase2 when the plan is unadmitted, and otherwise **refuses generation before diffusion**:

> "Uniform generation stopped before diffusion because exact portrait/template analysis failed. A generic fallback is not safe for identity, hair or uniform matching."

This is now covered by four behavioural tests in `tests/test_retired_vl_architecture.py::HeuristicPlanCannotReachDiffusion`, including an assertion that `"geometry fallback"` can never be added to the admitted set.

The real problem is narrower and subtler: the *admitted* path silently drops 26 consumed fields.

---

## Proposed contract

### 1. One schema, three value states

Every key in the 43-field contract is always present, and each carries an explicit state rather than a bare value:

```
KNOWN       value measured from pixels or detector output
UNKNOWN     not establishable by admitted components — never guessed
N/A         structurally absent (e.g. outer_neckline when no outer layer)
```

`None` stops meaning two different things ("not applicable" and "we failed to look").

### 2. Provenance per field, not just per plan

`source` stays at plan level. Each field additionally carries its origin — `yunet_geometric`, `mediapipe_pose`, `pixel_measurement`, `template_evidence`, `unavailable`. An operator reviewing a photograph can then see which garment claims were measured and which were absent.

### 3. Never invent semantics

`fallback()` currently hardcodes:

```python
"garment_components": ["shirt", "vest"],
"shirt_color_and_pattern": "checkered shirt",
"button_layout": "front placket buttons",
"shirt_collar": "mandarin band collar at neck base",
"outer_neckline": "V-neck vest",
```

A plain white shirt would be described to the generator as a checkered shirt with a mandarin collar under a V-neck vest. These become `UNKNOWN`. Only the `admitted_sources` gate prevents this reaching diffusion today — load-bearing, and now tested.

### 4. Preserve evidence where it exists

`extract_template_visual_evidence(template)` already measures real colour from the template and is merged into the fallback result. Those fields are genuinely `KNOWN` and must survive normalization — the contract must not flatten measured evidence into `UNKNOWN` for tidiness.

### 5. Consequential uncertainty routes to REVIEW_REQUIRED

Not all unknowns matter equally. Proposed split:

| Tier | Fields | Behaviour when UNKNOWN |
| :--- | :--- | :--- |
| **Consequential** | `shirt_collar`, `collar_type`, `shirt_color_and_pattern`, `garment_components`, `hair_accessories`, `badge_bbox` | job → `REVIEW_REQUIRED`, unknown list attached |
| **Advisory** | `sleeve_length`, `outer_neckline`, `hair_crown_shape`, `hair_ends` | prompt omits the clause; recorded, no gate |
| **Measured** | `pose`, `source_min_dimension`, `source_face_detail_score`, sunlight fields | always KNOWN from pixels |

Reuse the existing vocabulary in `pipelines/adaptive_lighting.py`, which already defines `REVIEW_REQUIRED` alongside `QWEN_REQUIRED` / `RECAPTURE_REQUIRED` and a `review_required` flag. Do not invent a parallel scheme.

### 6. Surface it

`vl_plan["source"]` and the consequential-unknown list persist on the job record and appear in `/private/jobs/{id}` and the operator UI. Approval of a `REVIEW_REQUIRED` candidate requires explicit acknowledgement — the checklist machinery in `api/school_id_review.py` already supports exactly this shape.

---

## Constraints respected

Qwen2.5-VL-3B-Instruct stays retired. No replacement vision model. No new dependency. The proposal uses only measurements the admitted YuNet/MediaPipe/pixel components already produce — it changes how absence is *represented and routed*, not what is detected.

## Honest limitation

This contract makes missing information visible. It does not recover it. `phase2_planner.parse_body_parts_admitted` emits three rectangles from a face box and self-declares `"approximate": True`; it cannot determine collar type or fabric pattern. Implementing this schema will likely route a substantial share of jobs to `REVIEW_REQUIRED` — and that is the correct, honest outcome, not a regression. The operator cost should be measured on the frozen cases before rollout.
