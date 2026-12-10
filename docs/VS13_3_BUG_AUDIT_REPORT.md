# VSoul Studio V13.3 — Bug Audit Report

**Branch:** `v13.3-production-stabilization`  
**Checkpoint:** `ae9151da7cdecc1fda9e8024af1e70f190a10800` (`v13.3-local-stable`)  
**Mode:** Audit-Only (no implementation edits, no config changes, no Qwen diffusion)

## Executive Summary
- **Total Findings:** 10 (8 Confirmed, 1 High-Confidence, 1 Model/Hardware Limitation)
- **Severity Breakdown:** P0: 1 | P1: 5 | P2: 4 | P3: 0
- **Regression Suite:** 6-file lightweight suite (`tests/test_negative_quality_rejection.py`, `tests/test_direct_generation_guardrails.py`, `tests/test_hair_garment_protection.py`, `tests/test_identity_provider_integration.py`, `tests/test_qwen_immutable_streaming_cleanup.py`, `tests/test_private_submit.py`) — **24 passed, 1 warning in 41.04s**.

## Findings by Severity

### P0 — Critical Security
1. **BUG-001 (`main.py:966-967`):** `CORSMiddleware` is configured with `allow_origins=["*"]`, allowing any origin to issue cross-origin requests to the Studio API.

### P1 — High Severity (Integration, Security, Concurrency, Runtime)
2. **BUG-002 (`index.html:2136, 2142, 2352, 2354, 2356`):** Unsanitized `innerHTML` interpolation of `dlName`, `item.resultUrl`, `item.id`, and `item.progress` creates a DOM-based XSS sink.
3. **BUG-003 (`pipelines/qwen_edit_pipeline.py:10747`, `pipelines/uniform_hair_face_compositor.py:1807`):** `extract_clean_identity_layer` calls `parse(immutable_original_rgb, return_probabilities=True, return_all_classes=False)`, raising `TypeError: parse_body_parts_admitted() got an unexpected keyword argument 'return_probabilities'`.
4. **BUG-004 (`pipelines/qwen_edit_pipeline.py`):** `QWEN_ENCODE_WORKER_FALLBACK` — native 4-bit encoder worker exits with Windows access violation `3221225477` (`0xC0000005`) on repeated runs, falling back to BF16 GPU/CPU split (`~50-90s` overhead).
5. **BUG-005 (`pipelines/qwen_edit_pipeline.py:9623-9631, 15172`):** `self._active_fg_alpha` is a mutable instance attribute rather than a job-local context parameter, risking stale foreground alpha state if `qwen_edit_enhancer` is called directly.
6. **BUG-006 (`pipelines/qwen_edit_pipeline.py:15305-15318`):** `VSOUL_DIRECT_EXPORT=1` early return exits before `UNIFORM_CLEANUP`; normal Studio review metadata must be explicitly propagated to Redis job status.

### P2 — Medium Severity (Dead Code, Quality Gate, Benchmarking, Model Limits)
7. **BUG-007 (`index.html:1202`, `main.py:996`):** `#private-review` is only hidden via `style="display:none;"` rather than removed, leaving dead JS handlers in the DOM while `private_review_router` is commented out in `main.py`.
8. **BUG-008 (`pipelines/uniform_review.py:14-69`):** `validate_uniform_candidate_quality` relies on `require_accessory_review=True` rather than automatically detecting missing braids, bows, or earrings.
9. **BUG-009 (`scripts/linux_gpu_benchmark.py`):** `A_encoder` mode only initializes `QwenEditPipeline()` rather than executing 5 consecutive encoding operations.
10. **BUG-010 (`outputs/pilot_5_results.json`):** On 8 GB RTX 5050, per-image latency is `382.16s–581.21s` (vs `<60s` target), and 4-step Qwen Lightning drifts `std ~3.6–5.9` on flat backgrounds without `VSOUL_BG_LATENT_LOCK=1` V3.
