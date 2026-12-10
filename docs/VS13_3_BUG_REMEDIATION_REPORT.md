# VSoul Studio V13.3 — Bug Remediation Report

**Branch:** `v13.3-production-stabilization`  
**Base Checkpoint:** `ae9151da7cdecc1fda9e8024af1e70f190a10800` (`v13.3-local-stable`)

## Summary of Remediation
- **Fixed (7):** `BUG-001`, `BUG-002`, `BUG-003`, `BUG-005`, `BUG-006`, `BUG-007`, `BUG-009`
- **Mitigated (2):** `BUG-004`, `BUG-008`
- **Deferred (1):** `BUG-010` (8 GB RTX 5050 latency & 4-step flat-background drift; pending Linux L40S 48 GB qualification)

## Changed Files
- `main.py` — Restricted `CORSMiddleware` `allow_origins` to localhost/loopback or `VSOUL_ALLOWED_ORIGINS`.
- `index.html` — Replaced unsafe `innerHTML` interpolation with safe DOM construction (`textContent` / `setAttribute`) and removed obsolete `#private-review` HTML/JS.
- `pipelines/uniform_hair_face_compositor.py` — Removed unsupported `return_probabilities` / `return_all_classes` kwargs from `parse_body_parts_admitted` calls.
- `pipelines/qwen_edit_pipeline.py` — Added job-local `fg_alpha` parameter to `qwen_edit_enhancer`, persisted `{job_id}_quality_gate.json` on `VSOUL_DIRECT_EXPORT=1` early return, and added `_NATIVE_4BIT_ENCODER_CONTAINMENT` for `0xC0000005` crashes.
- `scripts/linux_gpu_benchmark.py` — Implemented 5-run uncached `run_a_encoder_benchmark` in `A_encoder` mode.
- `tests/test_phase1_security_and_cleanup.py`, `tests/test_phase2_integration_and_isolation.py`, `tests/test_phase3_reliability_and_benchmark.py` — Added targeted regression coverage.
