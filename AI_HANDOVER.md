# VSoul Studio — AI Handover (V13.3.44)

## Validated Functionality
- **Uniform Swap**: `Qwen Image Edit 2511 GGUF` (`512/384`, 4-step Lightning, Euler, seed `42`, true CFG `1.0`), `rgb_identity_restoration="off"`, `latent_identity_lock="off"`, dynamic uniform/source identification, conditional `BORDER_CONSTANT` canvas expansion, strict pre-inference input quality gate (`assess_input_quality_gate()`), and context-aware adaptive validation (`evaluate_adaptive_quality()`).
- **Shared Finishing (`pipelines/v13_3_44_finishing.py`)**: Single-pass premultiplied `INTER_LANCZOS4` resampling, quantized `uint8` alpha shared across transparent and opaque exports (`384 × 480 @ 240 DPI`), `0/9` `white_master.png` fallback, and conditional `DPRNet_512.tflite` (`gain=1.0`, `ls=0.25/0.50`, `Lab chroma_blend=0.15`, `sigma=5.0`).
- **Enhance & Bulk Commercial Enforcement**: `CodeFormer` (`S-Lab License 1.0`) and `InsightFace` (`buffalo_l`, non-commercial) are blocked at runtime by their individual model loaders.

## Commercially Admitted vs Blocked Models
- **Admitted**: `Qwen-Image-Edit-2511-Q4_K_M.gguf` (Apache-2.0), `BiRefNet HR` (MIT), `DPRNet_512.tflite` (BSD-2-Clause, isolated LiteRT CPU runtime), `RealESRGAN_x4plus.pth` (BSD-3-Clause, without GFPGAN fallback).
- **Blocked**: `CodeFormer` (S-Lab License 1.0), `InsightFace buffalo_l / inswapper_128.onnx` (Non-Commercial Research Only).

## Remaining Limitations & Production Readiness
- **Customer license-key enforcement**: `NOT_IMPLEMENTED`.
- **Production GPU server benchmarking**: `< 60 s` per uniform-swap photograph and `3,000` photographs in 4 hours (`750/hr`) remain to be benchmarked on the production GPU server (local laptop is RTX 5050).
- **Production defaults**: Feature flags (`VSOUL_V13_3_44_FINISHING_ENABLED`, `VSOUL_DPRNET_ENHANCEMENT_ENABLED`, `VSOUL_UNIFIED_BG_PROMPT_ENABLED`, `VSOUL_CACHED_TEST_FIXTURES_ENABLED`) remain `"0"` by default until production server sign-off.

## Phase 2F Final Handover Summary (`2026-12-02`)
- **Checkpoints**: Phase 1 (`cabc8b7`), Phase 2B.2 (`eaf62d2`), Phase 2C (`b96fd41`), Phase 2D (`f3fc539`), Phase 2E (`85d17e5`).
- **Feature Flags (all `"0"` by default)**: `VSOUL_PHASE2_PLANNER_ENABLED`, `VSOUL_PHASE2B_LIGHTING_ENABLED`, `VSOUL_PHASE2C_POSE_ENABLED`, `VSOUL_PHASE2D_GAZE_ENABLED`, `VSOUL_PHASE2E_RECONSTRUCTION_ENABLED`.
- **Supported Capabilities**:
  - Commercial-safe YuNet + SFace (`0.75` cosine gate) + MediaPipe Face Landmarker (`478` landmarks, `Apache 2.0`, `APPROVED_CPU_DEV`).
  - Deterministic canvas-expanded roll correction (`<= 2°` residual), facial white-patch protection (`0.00%` defect rate), outer-ear/neck `face_neck_guard`, `extract_uniform_garment_only()`, `build_phase2_uniform_fit_plan()`, `route_shared_phase2_operation()`, and Windows-safe `os.replace()`.
- **Experimental / Deferred**: Severe directional sunlight removal, generative yaw/pitch/gaze correction, and missing-region reconstruction.
- **Unresolved Blocker**: Faint horizontal white collar band on white-shirt-on-white-background Uniform Swap (`phase2c31_78990_navy_tie_qwen_enhanced.png`); operator review remains mandatory.
- **Release Decision**: `CONTROLLED_PILOT_READY` (explicit operator approval & approved-only ZIP delivery enforced; production GPU benchmarking for `< 60s/photo` / `750 photos/hr` remains a separate deployment gate).

## Frozen Halo & Background Separation Configuration (`2026-12-03`)
- **Active Path**: `VSOUL_PHASE2_PLANNER_ENABLED=1` bypasses legacy strict border correction (`c9b9a90`) and routes directly to BiRefNet `_normalize_qwen_raw_background()` with jawline-tightened `face_mask` (`df7b0f4`), eliminating `#6DBEE7` halos, rectangular patches, and braid-to-neck gap residue.
- **Verified Mandarin Collar**: `build_qwen_uniform_prompt("MANDARIN")` (`b542da3`) + `UniformSwapConfig.collar_type` (`f4f9c60`) produced `SFace=0.830`, `white_patch=0.00%`, `0` `#6DBEE7` pixels in `halo_diag_19590`.
- **Remaining Acceptance Items**: Natural facial texture (excessive smoothing) and insufficient headroom remain open for the next refinement cycle.
