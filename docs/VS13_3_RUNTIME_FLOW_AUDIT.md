# VSoul Studio V13.3 — Runtime Flow Audit

## End-to-End Pipeline Trace
1. **API & UI Entry (`main.py`, `index.html`)**
   - `main.py:992-1000`: Registers `api_router` at `/api`. `private_review_router` is commented out (`# app.include_router(private_review_router, prefix="/api")`).
   - `main.py:966-967`: `CORSMiddleware` allows `allow_origins=["*"]` (BUG-001).
   - `index.html:1202`: `#private-review` section is hidden via `style="display:none;"` rather than removed (BUG-007).
   - `index.html:2136, 2142, 2352-2356`: Renders job/download UI via `innerHTML` template literals (BUG-002).

2. **Source Conditioning & Prompt Preparation (`pipelines/qwen_edit_pipeline.py`)**
   - `pipelines/qwen_edit_pipeline.py:13618-13640`: Computes `edit_region = compute_editable_garment_mask(...)` and respects `VSOUL_CONSERVATIVE_SOURCE_PREP`.
   - `pipelines/qwen_edit_pipeline.py:14755-14845`: Builds `generated_prompt` using `resolve_target_badge_instruction`, `resolve_hair_and_accessory_instructions`, and `resolve_lighting_and_texture_instruction`.
   - `pipelines/qwen_edit_pipeline.py:10747`: `extract_clean_identity_layer` calls `parse(..., return_probabilities=True, return_all_classes=False)` which raises `TypeError` (BUG-003).

3. **Encoding & Diffusion (`pipelines/qwen_edit_pipeline.py`, `scripts/qwen_inference_core.py`)**
   - Native 4-bit encoder worker can exit with `0xC0000005` on Windows, falling back to BF16 GPU/CPU split (`~50-90s` overhead) (BUG-004).
   - `scripts/qwen_inference_core.py`: `VSOUL_QWEN_IMMUTABLE_CPU_STREAMING=1` default mounts/restores transformer blocks cleanly.
   - `pipelines/qwen_edit_pipeline.py:9570-9635, 15172`: When `VSOUL_BG_LATENT_LOCK=1`, `_pre_bg_mask_tensor` is built before diffusion using mutable `self._active_fg_alpha` (BUG-005).

4. **Direct Export & Quality Validation (`pipelines/qwen_edit_pipeline.py`, `pipelines/uniform_review.py`)**
   - `pipelines/qwen_edit_pipeline.py:15305-15318`: `VSOUL_DIRECT_EXPORT=1` runs `validate_uniform_candidate_quality` and returns early before `UNIFORM_CLEANUP` (BUG-006).
   - `pipelines/uniform_review.py:14-69`: `validate_uniform_candidate_quality` enforces background uniformity, identity, and facial dark-artifact checks, but relies on `require_accessory_review=True` for missing braids/bows/earrings (BUG-008).
