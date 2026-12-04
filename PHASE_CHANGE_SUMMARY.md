# Phase Change Summary — Git Checkpoint and Working-Tree Changes

**Git checkpoint (unchanged):** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Branch (unchanged):** `v13.3-production-stabilization`
**Stashes:** 0 · **Commits made:** 0 · **`pipelines/catvton_pipeline.py`:** still deleted
**`runtime_admission.json` SHA-256:** `841868ef6673301a5c180c5932397abaf32fd47696eb63beac7761f8851c5122` — unchanged
**`VSOUL_PUBLIC_RELEASE_ENABLED`:** unset — hold intact

---

## Recovery archive verified before any change

`C:\Users\rajan\vsoul_recovery_5f7d0ae` — all five files hash-match the sealed values:

| File | SHA-256 | Status |
| :--- | :--- | :--- |
| `tracked_changes.binary.patch` | `74ea40f9…c781d5` | OK |
| `untracked_files.zip` | `34d5676a…208b2b` | OK |
| `git_status_porcelain.txt` | `d89b73cb…46564` | OK |
| `untracked_paths.txt` | `fa111a15…5ec532` | OK |
| `HEAD.txt` | `c164e47d…c05d` | OK |

---

## Changes introduced in this phase

**Production code modified: none.** Only test files were changed.

| File | Change | Lines |
| :--- | :--- | ---: |
| `tests/test_uniform_matte.py` | added `_admitted_parser_modules()`; retargeted 31 stale `schp_service` patches | +85/−… |
| `tests/test_uniform_review_gate.py` | widened `_load_measure()` exec namespace (`logger`, `QwenEditPipeline`, `re`); added `import re` | +23 |
| `tests/test_v12_4_quality_validation.py` | retargeted 6 patches to `phase2_planner.get_admitted_face_app` | +12/−… |
| `tests/test_v12_5_passport_framing.py` | retargeted 2 patches | +4/−… |
| `tests/test_retired_vl_architecture.py` | **new file** — 14 behavioural tests | +137 |

`tests/test_commercial_license_enforcement.py` also appears in `git diff` but was **not** touched by this phase — it is part of the pre-existing licensing remediation.

### The 19 modified production files are pre-existing

`COMMERCIAL_MODEL_INVENTORY.json`, `README.md`, `V13_3_42_DEDICATED_ENHANCEMENT_REPORT.md`, `api/uniform_submission.py`, `download_models.py`, `gradio_app.py`, `integrations/schp/__init__.py`, `integrations/schp/modeling_schp.py`, `pipelines/catvton_pipeline.py` (deleted), `pipelines/orchestrator.py`, `pipelines/photo_restoration.py`, `pipelines/schp_service.py`, `pipelines/studio_uniform_pipeline.py`, `pipelines/uniform_review.py`, `pipelines/uniform_vl_analyzer.py`, `pipelines/vton_compositor.py`, `requirements.txt`, `scripts/package_enhancement_zip.py`, `scripts/v13_3_24_matte.py`.

These are the licensing remediation that existed before this phase. **Not reverted, not restored, not modified.**

### Audit-only scripts under `scratch/`

`_classify_failures.py`, `_subcluster.py`, `_split.py`, `_delta.py`, `_depmap.py`, `_manifest.py`, `_regress_check.py`, `_matte_feasibility.py`, `_matte_mock_probe.py`, `_strict_probe.py`, `_texture_probe.py`, `_texture_probe2.py`. These read source, logs and cached images; none writes to application code.

---

## Measured outcome

| | Collected | Failed | Passed | Skipped |
| :--- | ---: | ---: | ---: | ---: |
| Before | 1013 | 133 | 874 | 6 |
| **After** | **1027** | **108** | **913** | **6** |

**−25 failures · +39 passing · 0 regressions introduced.**

Behavioural failures: 74 → **49**. Class-E harness failures: 8 → **3**.

---

## Restrictions honoured

Zero Qwen inferences · no photographic permits · no model downloads · no new models · no paid APIs · no SCHP/InsightFace/CodeFormer reactivation · no restoration of deleted architecture · no runtime admission refresh · no public release · no local hardware optimization · no automatic retries · no parallel development · no worktrees · `C:\AI\vsoul-perf` untouched.

No threshold lowered, no assertion weakened, no test deleted. Six frozen cases, Q01/Q02/Q03/Q05 evidence, four-step aspect-preserving configuration, recovery prompt, dynamic collar handling, adaptive framing, badge removal, shared adaptive lighting, and private browser approval / approved-only delivery all preserved and passing.
