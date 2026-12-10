# VSoul Studio V13.3 — Prioritized Fix Plan

## Phase 1: Security & UI Hygiene (P0 / P1 / P2)
1. **BUG-001 (`main.py:966-967`):** Replace `allow_origins=["*"]` with explicit allowed origins.
2. **BUG-002 (`index.html:2136, 2142, 2352-2356`):** Replace `innerHTML` template literal interpolation with safe DOM `textContent` / element construction.
3. **BUG-007 (`index.html:1202`):** Remove `#private-review` HTML section and obsolete JS handlers.

## Phase 2: Pipeline Integration & Concurrency Safety (P1)
4. **BUG-003 (`pipelines/qwen_edit_pipeline.py:10747`, `pipelines/uniform_hair_face_compositor.py:1807`):** Fix `parse_body_parts_admitted` call arguments in `extract_clean_identity_layer`.
5. **BUG-005 (`pipelines/qwen_edit_pipeline.py:9623-9631, 15172`):** Replace mutable `self._active_fg_alpha` with a job-local context parameter.
6. **BUG-006 (`pipelines/qwen_edit_pipeline.py:15305-15318`):** Verify and enforce Redis job status / review metadata propagation on `VSOUL_DIRECT_EXPORT=1` early return.

## Phase 3: Quality Gate & Linux GPU Qualification (P1 / P2)
7. **BUG-008 (`pipelines/uniform_review.py:14-69`):** Add automated hair/accessory preservation checks to `validate_uniform_candidate_quality`.
8. **BUG-009 (`scripts/linux_gpu_benchmark.py`):** Implement 5 consecutive encoding runs in `A_encoder` mode.
9. **BUG-004 & BUG-010:** Qualify native 4-bit encoder stability, latency (`<60s` target), and `VSOUL_BG_LATENT_LOCK=1` V3 on Linux L40S 48 GB GPU.
