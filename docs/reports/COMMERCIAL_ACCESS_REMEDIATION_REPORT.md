# Commercial Access Remediation Report

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec` · branch `v13.3-production-stabilization`
**Recovery archive:** verified intact — all 5 files hash-match the sealed values.
**Production code modified in this phase: none.** The restrictions were already implemented in the working tree; what was missing was *behavioural proof*. That is what was added.

---

## Correction to my previous report

`COMMERCIAL_MODEL_PATH_REVIEW.md` left two items open. Both are now closed, and **one of them was my error**:

| Previously reported | Actual |
| :--- | :--- |
| "`orchestrator._get_codeformer` remains; not traced to a conclusion" | **Already fail-closed.** `pipelines/orchestrator.py:83` is a two-line method raising `COMMERCIAL_LICENSE_BLOCKED`. I reported its presence without reading its body. |
| "`photo_restoration.py:130` imports `parse` without `available`; guard unverified" | **All six SCHP call sites are inside `try/except`.** Lines 130, 953, 1168, 1291, 1493, 1662 — every one wrapped. Not a leak. |

---

## HTTP-reachable path audit

`pipelines/orchestrator.py` is instantiated at import of `api/routes.py:36` and serves `/api/analyze` (`:548`), `/api/model-status` (`:558`) and `/api/uniform` shirt replacement (`:647`). It is therefore genuinely HTTP-reachable and was audited as such.

| Model | Status | Entry point | Behaviour |
| :--- | :--- | :--- | :--- |
| **InsightFace** | BLOCKED | `photo_restoration._get_insight_app` | raises `COMMERCIAL_LICENSE_BLOCKED` |
| InsightFace *(indirect)* | BLOCKED | `orchestrator._get_face_analysis` → delegates to the above | raises |
| **CodeFormer** | BLOCKED | `orchestrator._get_codeformer` | raises `COMMERCIAL_LICENSE_BLOCKED` |
| **SCHP** | LICENSE_UNVERIFIED | `schp_service.available()` | returns `False` |
| SCHP | LICENSE_UNVERIFIED | `schp_service.parse()` | raises `LICENSE_UNVERIFIED` |
| SCHP | LICENSE_UNVERIFIED | `SCHPForSemanticSegmentation.from_pretrained` | raises |
| SCHP | LICENSE_UNVERIFIED | `SCHPForSemanticSegmentation.from_schp_checkpoint` | raises |
| **Qwen2.5-VL** | BLOCKED | `uniform_vl_analyzer` | `MODEL_DIR` and the subprocess worker no longer exist |
| **CatVTON** | BLOCKED | — | `catvton_pipeline.py` deleted; no importer |

All guards funnel through one chokepoint each: `integrations/schp/__init__.py::raise_checkpoint_unavailable()` for SCHP, and a direct `raise` for InsightFace/CodeFormer.

### Admitted alternatives are in use

The YuNet/SFace replacements are not aspirational — they are wired in. `pipelines/qwen_edit_pipeline.py` contains **22** `parse_body_parts_admitted` call sites against **1** residual `schp_service` reference (line 8249, inside a `try`). Face detection goes through `phase2_planner.get_admitted_face_app`.

---

## Behavioural tests added

`tests/test_retired_vl_architecture.py` — **14 tests, all passing**. These attempt the actual prohibited operations rather than asserting on source text:

```
RestrictedLoadersFailClosed
  test_schp_service_reports_unavailable
  test_schp_parse_raises_license_error
  test_schp_checkpoint_loaders_raise
  test_insightface_entry_point_is_blocked
  test_insightface_is_blocked_through_the_orchestrator_fallback   ← indirect fallback
  test_codeformer_loader_is_blocked
  test_no_restricted_vision_model_directory_is_required
PermittedFallbackBehaviour
  test_analyze_returns_a_plan_without_loading_a_vision_model
  test_analyze_never_claims_restricted_semantic_provenance
  test_fallback_is_labelled_as_heuristic
HeuristicPlanCannotReachDiffusion
  test_heuristic_fallback_is_not_an_admitted_source
  test_admitted_sources_are_exactly_the_reviewed_two
  test_unadmitted_plan_stops_generation_before_diffusion
  test_admitted_planner_declares_its_own_provenance
```

`test_insightface_is_blocked_through_the_orchestrator_fallback` is the one the brief specifically called for: it proves the legacy endpoint is not an indirect route to a blocked model.

---

## What was *not* done

No import was moved and no endpoint hidden while leaving a callable restricted loader reachable — the loaders themselves raise. No admission status changed. No model downloaded. The public commercial-release hold is unchanged (`VSOUL_PUBLIC_RELEASE_ENABLED` unset).
