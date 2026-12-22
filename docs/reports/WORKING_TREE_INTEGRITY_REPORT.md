# Working-Tree Integrity Report

**HEAD:** `5f7d0aedc2caab047b0eadcebddcb5e9f599eeec`
**Branch:** `v13.3-production-stabilization`
**Stashes:** 0
**Working tree modified by this task:** **NO**. No stash, reset, revert, clean, checkout or commit was performed. The deleted `pipelines/catvton_pipeline.py` remains deleted. All 36 untracked paths are intact.

State recorded in `RECOVERY_MANIFEST.json` (20 modified tracked files with worktree SHA-256 + HEAD blob id, 36 untracked paths).

---

## Headline finding

**The large deletions are intentional, coherent commercial-licensing remediation — not accidental code loss.**

Every deleted block traces to one of two deliberate programmes:

1. **SCHP + Qwen2.5-VL retirement** — both are non-commercial-licensed and both were being removed from the shipped path.
2. **Non-commercial model purge** — CodeFormer, InsightFace, CatVTON removed from acquisition and runtime.

The evidence is that the deletions are *paired with* replacement guard code, inventory records and new tests. Accidental loss does not add tests that assert the loss.

**However, the work is INCOMPLETE.** Three modules were gutted while live callers still invoke the removed symbols. That is an unfinished refactor, and it is a genuine runtime risk — but it is a *smaller* problem than the audit implied, and it is not the cause of the 133 test failures (see `CLEAN_CHECKPOINT_TEST_REPORT.md`).

---

## Per-file analysis

### `pipelines/uniform_vl_analyzer.py` — 1879 → 975 lines (−904)

| | |
| :--- | :--- |
| **Original functionality** | Live Qwen2.5-VL-3B-Instruct analysis in a throwaway subprocess, with a content-hashed disk cache, bitsandbytes NF4 quantization and a BF16 fallback. |
| **Current functionality** | Pure-local CV analysis. `analyze()` now simply returns `self.fallback(person, template)`. No VL model is loaded. |
| **Removed symbols** | `MODEL_DIR = Path("models/qwen2.5-vl-3b-instruct")`, `VL_CACHE_VERSION`, `_analysis_cache_path()`, `_run_vl_worker()`, `_read_analysis_cache()`, `_write_analysis_cache()`, `_load_unquantized()`, `_BNB_FAILURE_MARKERS` |
| **Retained** | `UniformVLAnalyzer` class with all five public methods (`analyze`, `analyze_portrait`, `analyze_board`, `fallback`, `inpaint_badge`); all twelve module-level helpers (`make_hair_inspection_crop`, `build_portrait_repair_plan`, `normalize_uniform_analysis`, …); the `uniform_vl_analyzer` singleton. |
| **Remaining callers** | `pipelines/qwen_edit_pipeline.py:4281` (`inpaint_badge`), `:10191` (`analyze`); `gradio_app.py:1476,1524,1689`. **All call retained methods — no caller references a removed symbol.** |
| **Effect on Uniform Swap** | **Functional, degraded.** The public API is intact and the pipeline runs. But `vl_plan` is now derived from local CV heuristics instead of VL semantic reading. Collar geometry, fabric colour, badge bbox and hair-accessory findings lose their semantic authority. This is a quality change to the product's centerpiece, not a crash. |
| **Effect on commercial restrictions** | **This is the point of the change.** Qwen2.5-VL-3B-Instruct is `BLOCKED` (Qwen Research License, non-commercial). Removing it removes a commercial blocker. |
| **Verdict** | **Intentional architecture removal, complete at the code level.** |

The audit's emphasis on `VL_CACHE_VERSION` was misdirected. The constant exists only to key a cache for a model that no longer runs. Its removal is correct, and no production code reads it — only `tests/test_uniform_prompt.py:1773,1776,1777,2025`, which assert on the *source text* of the module. Those are stale tests asserting a retired architecture.

### `pipelines/schp_service.py` — 198 → 34 lines (−164)

| | |
| :--- | :--- |
| **Original functionality** | Loaded SCHP LIP-20 human-parsing weights, ran inference, cached results, benchmarked devices. |
| **Current functionality** | A deliberate stub. `available()` returns `False`; `parse()` calls `raise_checkpoint_unavailable()`. |
| **Removed symbols** | `ROOT`, `MODEL_DIR`, `_LOCK`, `_MODEL`, `_PROCESSOR`, `_load()`, `benchmark_devices()` |
| **Retained** | `CLOTHING_LABELS`, `BACKGROUND_LABEL`, `SOLID_LABELS`, `HAIR_LABEL`, `available()`, `parse()`, `fuse_with_birefnet()` — the full import surface. |
| **Remaining callers** | `pipelines/birefnet_service.py:27`, `pipelines/face_masked_retinex.py:36`, `pipelines/photo_restoration.py:130`, `gradio_app.py` ×4. All import names that still exist. |
| **Effect on background removal / finishing** | **Behavioural, by design.** BiRefNet matting no longer gets SCHP fusion; callers must handle `available() == False`. `birefnet_service.py` imports `available` precisely to branch on it, which suggests the call sites were updated to expect this. |
| **Effect on commercial restrictions** | **Strengthens them.** Five SCHP weight files are `LICENSE_UNVERIFIED` with `redistribution_verified: false`. The module docstring reads "Compatibility entry points for the **retired** SCHP checkpoint." |
| **Verdict** | **Intentional architecture removal, complete and well-executed.** Stub preserves the import surface so nothing fails at import time. |

Corroborated by `integrations/schp/modeling_schp.py` (+58/−…), which now raises `RuntimeError` matching `LICENSE_UNVERIFIED`, and by the **new test** `test_schp_loading_is_unavailable` added in `tests/test_commercial_license_enforcement.py` asserting all three load paths raise.

### `pipelines/uniform_review.py` — 244 → 142 lines (−102)

| | |
| :--- | :--- |
| **Removed symbols** | `review_uniform(person, template, candidate, background_rgb)`, `inspect(selected, prompt)` |
| **Retained** | `CHECKS`, `check_uniform_identity()`, `pose_offset()`, `check_source_pose()`, `validate_review()` |
| **Remaining callers** | `pipelines/qwen_edit_pipeline.py:15131` imports `check_uniform_identity` — **retained**. `scripts/test_uniform_composite.py:69` likewise. **No production caller of the removed functions.** |
| **Why removed** | `review_uniform()` and `inspect()` were VL-driven review passes that depended on the now-retired Qwen2.5-VL. Consistent with the VL retirement. |
| **Effect on Uniform Swap** | Identity gating (`check_uniform_identity`) is intact — the gate that matters for `_has_acceptable_portrait_identity`. Semantic VL review of the candidate is gone. |
| **Effect on private qualification** | **None.** The private review path uses `api/school_id_review.py`, a separate module, untouched. |
| **Verdict** | **Intentional, consistent with the VL retirement.** |

### `pipelines/orchestrator.py` — 2437 → 2263 lines (−174)

Legacy SDXL/CodeFormer chain. Removals align with the CodeFormer/InsightFace purge. Per CLAUDE.md this is "a different, older product than the Qwen path". **Intentional; no effect on Uniform Swap or private qualification.**

### `pipelines/studio_uniform_pipeline.py` — 906 → 789 (−117) · `pipelines/vton_compositor.py` — 384 → 339 (−45)

Both reachable only from `gradio_app.py` and lazy fallbacks, not the main HTTP path. Removals track the CatVTON/SCHP retirement. **Intentional; not on the shipped path.**

### `pipelines/catvton_pipeline.py` — DELETED (1023 lines)

CatVTON checkpoints are `BLOCKED` (CC-BY-NC-SA-4.0). **No Python file in the repo imports `catvton_pipeline`** — the grep returns only non-source matches. Deletion is clean and complete. **Intentional removal of a blocked-model pipeline.**

### `download_models.py` — 165 → 97 (−68)

Removes acquisition of `qwen2.5-vl-3b-instruct`, `schp-lip-20/*`, and the InsightFace `buffalo_l` pack. **Exactly the three non-commercial model families.** Decisive evidence of intent: you do not accidentally delete three download blocks that correspond precisely to three blocked licences.

### `COMMERCIAL_MODEL_INVENTORY.json` (+122/−…)

Adds five SCHP entries at `LICENSE_UNVERIFIED` with full path/sha256/source/revision provenance and `redistribution_verified: false`; adds path+sha256+source to RealESRGAN. **Strengthens** commercial admission. Not weakened anywhere.

### `tests/test_commercial_license_enforcement.py` (+18/−3)

Widens one assertion from `== "BLOCKED"` to `in {"BLOCKED", "LICENSE_UNVERIFIED"}` — accommodating the new, *stricter* inventory category — and adds `test_schp_loading_is_unavailable`. Net effect is more enforcement, not less.

### Remaining files

`gradio_app.py` (−194), `photo_restoration.py` (−10), `integrations/schp/*`, `README.md`, `requirements.txt`, `api/uniform_submission.py` (**+2**), `scripts/package_enhancement_zip.py` (+6), `scripts/v13_3_24_matte.py`, `V13_3_42_DEDICATED_ENHANCEMENT_REPORT.md` — all consistent with the same programme.

---

## Classification summary

| File | Classification |
| :--- | :--- |
| `pipelines/catvton_pipeline.py` (deleted) | Intentional removal — complete |
| `pipelines/schp_service.py` | Intentional removal — complete |
| `pipelines/uniform_vl_analyzer.py` | Intentional removal — code complete, **tests not updated** |
| `pipelines/uniform_review.py` | Intentional removal — code complete, **tests not updated** |
| `download_models.py` | Intentional — complete |
| `COMMERCIAL_MODEL_INVENTORY.json` | Intentional — strengthens restrictions |
| `tests/test_commercial_license_enforcement.py` | Intentional — adds enforcement |
| `orchestrator.py`, `studio_uniform_pipeline.py`, `vton_compositor.py`, `gradio_app.py` | Intentional — off the shipped path |
| **Accidental code loss** | **NONE IDENTIFIED** |

---

## Genuine incompleteness

**INCOMPLETE-1 — Stale tests assert the retired VL architecture.** 8 tests fail only in the working tree because they assert on `uniform_vl_analyzer` source text (`VL_CACHE_VERSION`, `_analysis_cache_path(...)`, focused-crop VL wiring). They encode the old design. They need rewriting to the local-CV contract, not reverting.

**INCOMPLETE-2 — Uniform Swap quality is silently degraded.** `analyze()` returning `fallback()` means every uniform swap now runs on heuristic rather than semantic input. No code fails; results get worse. **This is very likely connected to the open facial-smoothing/quality finding and deserves direct investigation.** It is also not announced anywhere in the job logs.

**INCOMPLETE-3 — SCHP callers may not all handle unavailability.** `photo_restoration.py:130` imports `CLOTHING_LABELS, parse` without importing `available`. Whether it guards the `parse()` call was not traced to a conclusion; `parse()` now always raises.

**INCOMPLETE-4 — Nothing is committed.** ~3,100 lines of licensing remediation sit uncommitted and unrecorded on a branch whose HEAD claims to be an audited checkpoint. Any `git checkout` or IDE revert loses it. **This is the most urgent practical risk in the whole report.**

---

## Restrictions honoured

No code restored. No file reverted. No commit. No runtime-admission edit. No licensing change. No model download. No Qwen inference. No new dependency. Zero application-code modifications. The only files written are the six deliverables plus read-only logs under `scratch/`.
