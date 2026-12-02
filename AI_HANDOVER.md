# VSoul Studio — AI Handover (V13.3.44)

## Validated Functionality
- **Uniform Swap**: `Qwen Image Edit 2511 GGUF` (`512/384`, 4-step Lightning, Euler, seed `42`, true CFG `1.0`), `rgb_identity_restoration="off"`, `latent_identity_lock="off"`, dynamic uniform/source identification, conditional `BORDER_CONSTANT` canvas expansion, strict pre-inference input quality gate (`assess_input_quality_gate()`), and context-aware adaptive validation (`evaluate_adaptive_quality()`).
- **Shared Finishing (`pipelines/v13_3_44_finishing.py`)**: Single-pass premultiplied `INTER_LANCZOS4` resampling, quantized `uint8` alpha shared across transparent and opaque exports (`384 × 480 @ 240 DPI`), `0/9` `white_master.png` fallback, and conditional `DPRNet_512.tflite` (`gain=1.0`, `ls=0.25/0.50`, `Lab chroma_blend=0.15`, `sigma=5.0`).
- **Enhance & Bulk Commercial Enforcement**: `CodeFormer` (`S-Lab License 1.0`) and `InsightFace` (`buffalo_l`, non-commercial) are blocked at runtime (`COMMERCIAL_LICENSE_BLOCKED` when `VSOUL_COMMERCIAL_STRICT=1`).

## Commercially Admitted vs Blocked Models
- **Admitted**: `Qwen-Image-Edit-2511-Q4_K_M.gguf` (Apache-2.0), `BiRefNet HR` (MIT), `DPRNet_512.tflite` (BSD-2-Clause, isolated LiteRT CPU runtime), `RealESRGAN_x4plus.pth` (BSD-3-Clause, without GFPGAN fallback).
- **Blocked**: `CodeFormer` (S-Lab License 1.0), `InsightFace buffalo_l / inswapper_128.onnx` (Non-Commercial Research Only).

## Remaining Limitations & Production Readiness
- **Customer license-key enforcement**: `NOT_IMPLEMENTED`.
- **Production GPU server benchmarking**: `< 60 s` per uniform-swap photograph and `3,000` photographs in 4 hours (`750/hr`) remain to be benchmarked on the production GPU server (local laptop is RTX 5050).
- **Production defaults**: Feature flags (`VSOUL_V13_3_44_FINISHING_ENABLED`, `VSOUL_DPRNET_ENHANCEMENT_ENABLED`, `VSOUL_UNIFIED_BG_PROMPT_ENABLED`, `VSOUL_CACHED_TEST_FIXTURES_ENABLED`) remain `"0"` by default until production server sign-off.
